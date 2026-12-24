"""T4/4.5: the log records how long the policy took to act before each step, and check_logs accepts K=1.

The simulator stands still while the policy computes, so think_s is the wall time between the previous environment
step (or reset) returning and the next step being called.

What the fakes claim about the real stack, and where it comes from:
  env, policy     `_fake_libero_env` (test_core) and `_make_policy` (test_t0_hooks_policy), with their own labels.
                  The control frequency at `_env.env.control_freq` is UNVERIFIED (CLUSTER CHECK T4/4.5).
  GPU name        torch.cuda.is_available() / get_device_name() are torch's documented calls; the laptop has no CUDA,
                  so the name is made up here. That LeRobot runs the policy on that device is UNVERIFIED.
  clock           the hooks' `time` module is replaced, so every duration below is chosen by hand.
"""
from __future__ import annotations

import contextlib
import json
import runpy
import sys
import types

import numpy as np
import pytest
import torch

from redqueen import lerobot_hooks
from redqueen.recorder import EpisodeRecorder
from test_core import _fake_libero_env, _hooks_on
from test_t0_check_logs import K, load_script, problem_lines, write_episode
from test_t0_search_checks import rows_of
from test_t4_rollout import ROOT, job_dir, submit

RESET_S, STEP_S, WRITE_S, LOG_S = 100.0, 1000.0, 5000.0, 0.125  # binary fractions, so float32 holds them exactly


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


def timed_env(clock):
    """The fake LiberoEnv with a cost on the reset, on the real step and on the state read the hooks log."""
    base = _fake_libero_env(self_reset=False, script=[])

    class Timed(base):
        def __init__(self):
            super().__init__()
            state = self._env.get_sim_state

            def slow_state():
                clock.now += LOG_S
                return state()

            self._env.get_sim_state = slow_state

        def reset(self):
            clock.now += RESET_S
            return super().reset()

        def step(self, action):
            clock.now += STEP_S
            return super().step(action)

    return Timed


def run_episodes(tmp_path, monkeypatch, gaps_per_episode):
    """One episode per list of gaps; a gap is the time the policy and loop take before that step."""
    clock = Clock()
    monkeypatch.setattr(lerobot_hooks, "time", clock, raising=False)
    rec = EpisodeRecorder(tmp_path, {}, hold=3)
    write = rec.finish

    def slow_finish(*args, **kwargs):
        if rec.ep is not None:
            clock.now += WRITE_S
        return write(*args, **kwargs)

    rec.finish = slow_finish
    env_cls = timed_env(clock)
    with _hooks_on(env_cls, rec):
        env = env_cls()
        for gaps in gaps_per_episode:
            env.reset()
            for gap in gaps:
                clock.now += gap
                env.step(np.zeros(7))
        rec.finish()
    return rows_of(tmp_path / "episodes.jsonl")


def think_of(out_dir, row):
    with np.load(out_dir / row["file"]) as z:
        assert "think_s" in z.files
        return z["think_s"]


def test_think_time_is_the_time_between_steps_and_nothing_else(tmp_path, monkeypatch):
    # The second episode's reset writes the first one (WRITE_S), which must not reach its think_s[0]. The state the
    # hooks read after a step (LOG_S) is time between steps; the one they read at reset is not.
    rows = run_episodes(tmp_path, monkeypatch, [[0.25, 0.5, 0.75], [2.0, 4.0]])
    first, second = (think_of(tmp_path, row) for row in rows)
    assert first.dtype == np.float32
    assert first.tolist() == [0.25, 0.5 + LOG_S, 0.75 + LOG_S]
    assert second.tolist() == [2.0, 4.0 + LOG_S]


def test_a_crashed_step_leaves_one_think_time_per_recorded_step(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(lerobot_hooks, "time", clock, raising=False)
    rec = EpisodeRecorder(tmp_path, {}, hold=3)
    env_cls = timed_env(clock)
    with _hooks_on(env_cls, rec):
        env = env_cls()
        env.reset()
        for gap in (0.25, 0.5):
            clock.now += gap
            env.step(np.zeros(7))
        env._env.step = None  # the next real step raises TypeError
        with pytest.raises(TypeError):
            env.step(np.zeros(7))
    (row,) = rows_of(tmp_path / "episodes.jsonl")
    assert row["invalid_reasons"] == ["crashed: TypeError"]
    assert think_of(tmp_path, row).tolist() == [0.25, 0.5 + LOG_S]


# --- control frequency and GPU ------------------------------------------------------------------------------------

def one_episode(tmp_path, env_cls, prepare=lambda env: None):
    rec = EpisodeRecorder(tmp_path, {}, hold=3)
    with _hooks_on(env_cls, rec):
        env = env_cls()
        prepare(env)
        env.reset()
        env.step(np.zeros(7))
        rec.finish()
    return rows_of(tmp_path / "episodes.jsonl")[0]


@pytest.mark.parametrize("cuda,gpu", [(True, "Fake GPU 9000"), (False, "cpu")])
def test_row_records_the_environments_control_frequency_and_the_gpu(tmp_path, monkeypatch, cuda, gpu):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Fake GPU 9000")
    row = one_episode(tmp_path, _fake_libero_env(False, []),
                      lambda env: setattr(env._env, "env", types.SimpleNamespace(control_freq=12.5)))
    assert (row.get("control_freq"), row.get("gpu")) == (12.5, gpu)


@pytest.mark.parametrize("inner", [
    None,                                     # no `env` under LiberoEnv._env
    types.SimpleNamespace(),                  # no `control_freq` on it
    types.SimpleNamespace(control_freq=None),
    types.SimpleNamespace(control_freq=0),
    types.SimpleNamespace(control_freq=float("nan")),
])
def test_a_control_frequency_that_cannot_be_read_stops_the_run(tmp_path, inner):
    def prepare(env):
        if inner is None:
            del env._env.env
        else:
            env._env.env = inner

    with pytest.raises(RuntimeError, match=r"LiberoEnv\._env\.env\.control_freq"):
        one_episode(tmp_path, _fake_libero_env(False, []), prepare)
    assert not (tmp_path / "episodes.jsonl").exists()


def test_the_hooks_make_the_same_calls_on_the_environment_as_before(tmp_path):
    # The expected list is what the hooks called before this step: LiberoEnv's own work plus one predicate check and
    # one state read at reset, and one state read per step. The control frequency is read, nothing is called for it.
    log = []

    class Recorded:
        def __init__(self, name, target):
            self.__dict__.update(name=name, target=target)

        def __getattr__(self, attr):
            value = getattr(self.target, attr)
            log.append(f"{self.name}.{attr}" + ("()" if callable(value) else ""))
            return value

    def prepare(env):
        robosuite = types.SimpleNamespace(control_freq=20, sim=None, reset=lambda: None, step=lambda a: None)
        env._env.env = Recorded("env", robosuite)
        env._env = Recorded("inner", env._env)

    env_cls = _fake_libero_env(False, [])
    one_episode(tmp_path, env_cls, prepare)
    assert [entry for entry in log if entry.startswith("inner.") and entry != "inner.env"] == [
        "inner.reset()", "inner.check_success()", "inner.get_sim_state()",
        "inner.step()", "inner.check_success()", "inner.get_sim_state()"]
    assert [entry for entry in log if entry.startswith("env.")] == ["env.control_freq"]


# --- check_logs.py --------------------------------------------------------------------------------------------------

def logged(out_dir, edit_think=None, experiment="E1", **row_edits):
    """One episode of 5 steps from the real recorder, as an E1 log (experiment None: any older or other log)."""
    meta = {"run_tag": "t", "k_samples": K}
    if experiment:
        meta |= {"experiment": experiment, "eval_seed": 1000, "lerobot_args": "--seed=1000",
                 "control_freq": 20.0, "gpu": "Fake GPU"}
    write_episode(EpisodeRecorder(out_dir, meta, hold=1), task=0, seed=0)
    log = out_dir / "episodes.jsonl"
    (row,) = rows_of(log)
    for key, value in row_edits.items():
        if value is ...:
            del row[key]
        else:
            row[key] = value
    log.write_text(json.dumps(row) + "\n")
    if edit_think:
        with np.load(out_dir / row["file"]) as z:
            arrays = dict(z)
        think = arrays.pop("think_s")
        if edit_think != "drop":
            arrays["think_s"] = edit_think(think)
        np.savez(out_dir / row["file"], **arrays)


def check(path, capsys):
    rc = load_script().main([str(path)])
    return rc, capsys.readouterr().out


def test_check_logs_passes_an_e1_log_with_a_think_time_per_step(tmp_path, capsys):
    logged(tmp_path)
    rc, out = check(tmp_path, capsys)
    assert rc == 0, out
    assert "control_freq in episodes.jsonl: 20.0 1" in out.splitlines()
    assert "gpu in episodes.jsonl: Fake GPU 1" in out.splitlines()


def set_step(index, value):
    def edit(think):
        think[index] = value
        return think
    return edit


@pytest.mark.parametrize("edit,message", [
    ("drop", "no think_s"),
    (lambda think: think[:-1], "4 think_s values for 5 steps"),
    (lambda think: think[:0], "0 think_s values for 5 steps"),
    (lambda think: think[:, None], "think_s has shape (5, 1)"),
    (set_step(4, np.nan), "think_s is negative or not finite"),
    (set_step(0, np.inf), "think_s is negative or not finite"),
    (set_step(2, -0.5), "think_s is negative or not finite"),
])
def test_check_logs_fails_an_e1_log_without_a_usable_think_time_for_every_step(tmp_path, capsys, edit, message):
    logged(tmp_path, edit_think=edit)
    rc, out = check(tmp_path, capsys)
    assert rc == 1 and any(message in p for p in problem_lines(out)), out


@pytest.mark.parametrize("edits,message", [
    ({"control_freq": ...}, "control_freq None"),
    ({"control_freq": 0.0}, "control_freq 0.0"),
    ({"control_freq": "20"}, "control_freq '20'"),
    ({"gpu": ...}, "gpu None"),
    ({"gpu": ""}, "gpu ''"),
])
def test_check_logs_fails_an_e1_row_without_a_control_frequency_or_gpu(tmp_path, capsys, edits, message):
    logged(tmp_path, **edits)
    rc, out = check(tmp_path, capsys)
    assert rc == 1 and any(message in p for p in problem_lines(out)), out


def test_steps_nobody_timed_are_not_recorded_as_zero_think_time(tmp_path, capsys):
    # What hooks that stopped passing think_s would write (P1): no values, which fails an E1 log, not zeros.
    rec = EpisodeRecorder(tmp_path, {"experiment": "E1", "k_samples": K}, hold=1)
    rec.start({"suite": "libero_10", "task_index": 0}, success_at_reset=False, state0=np.zeros(4))
    rec.add_step(np.zeros(7), np.zeros(4), False)
    rec.add_step(np.zeros(7), np.zeros(4), False)
    rec.finish()
    _, out = check(tmp_path, capsys)
    assert any("0 think_s values for 2 steps" in p for p in problem_lines(out)), out


def test_check_logs_does_not_ask_other_logs_for_think_times(tmp_path, capsys):
    logged(tmp_path, edit_think="drop", experiment=None)  # as written before this step
    rc, out = check(tmp_path, capsys)
    assert rc == 0, out


# --- K=1 ------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def analyze_argv(path):
    saved, sys.argv = sys.argv, ["analyze_monitor.py", str(path)]
    try:
        yield
    finally:
        sys.argv = saved


def test_the_job_at_k1_passes_its_log_check_and_the_log_is_refused_for_the_monitor(tmp_path):
    work, env = job_dir(tmp_path)
    done = submit(work, env, NSHARDS="1", N="2", K="1", TAG="prove_k1")
    assert done.returncode == 0, done.stdout + done.stderr
    shard = tmp_path / "out" / "rollouts" / "prove_k1" / "shard0"
    rows = rows_of(shard / "episodes.jsonl")
    assert len(rows) == 2 and "K: 1" in done.stdout.splitlines()
    for row in rows:
        with np.load(shard / row["file"]) as z:
            assert z["chunks"].shape[:2] == (row["n_calls"], 1) and z["features"].size == 0
            assert z["think_s"].shape == (row["steps"],)
        assert (row["experiment"], row["k_samples"], row["control_freq"]) == ("E1", 1, 20)
    assert "checked 2 of 2 episodes in 1 episodes.jsonl" in done.stdout
    assert "OK: logs are complete, but 2 of 2 episodes are K=1 and unusable for the monitor" in done.stdout
    assert "OK: logs carry chunks, features and state" not in done.stdout
    with analyze_argv(shard), pytest.raises(SystemExit, match="K >= 2"):
        runpy.run_path(str(ROOT / "scripts" / "analyze_monitor.py"), run_name="__main__")


@pytest.mark.parametrize("recorded", [{"k_samples": 4}, {}])
def test_check_logs_still_fails_one_chunk_per_call_when_the_run_did_not_ask_for_it(tmp_path, capsys, recorded):
    rec = EpisodeRecorder(tmp_path, recorded, hold=1)
    rec.start({"suite": "libero_10", "task_index": 0}, success_at_reset=False, state0=np.zeros(4))
    rec.add_chunk(np.zeros((1, 10, 7)), np.ones(6))
    rec.add_step(np.zeros(7), np.zeros(4), False)
    rec.finish()
    rc, out = check(tmp_path, capsys)
    assert rc == 1 and any("only 1 chunk per call" in p for p in problem_lines(out)), out
