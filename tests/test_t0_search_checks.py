"""T0 step 0.4: search.py refuses an --out that holds an old run, and checks each round's rows against its batch.

The unit tests call redqueen.search_checks directly. The loop tests run the real scripts/hpc/search.py in a subprocess
with a stand-in for `lerobot-eval` (RUNNER below), so the wiring of both checks into the loop is exercised too.

Index convention: a scenario's task id is 1-based (task_classification.json), LeRobot's --env.task_ids and the logged
`task_index` are 0-based registry indices, `Scenario.registry_index` = task_id - 1.
Tests use ids whose two numbers differ.
UNVERIFIED (PROGRESS "Unverified assumptions"): that the real hook logs `task_index` equal to the --env.task_ids value.
The stand-in below assumes it; CLUSTER CHECK 0.4 in dev/t0-audit/BUILD_LOG.md covers it.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_core import make_scenarios

from redqueen.scenarios import Scenario
from redqueen.search_checks import match_round_rows, refuse_existing_runs

ROOT = Path(__file__).resolve().parent.parent
SEARCH = ROOT / "scripts" / "hpc" / "search.py"


def row(suite, task_index, **kw):
    return {"suite": suite, "task_index": task_index, "valid": True, "success": False, **kw}


def batch_of(*task_ids, suite="libero_10"):
    return [Scenario(suite, i, f"t{i}", "Camera Viewpoints", 1) for i in task_ids]


# --- match_round_rows -------------------------------------------------------------------------------------------


def test_exact_match_passes_and_returns_the_scenario_of_each_row_in_row_order():
    batch = batch_of(1103, 1106, 1109)
    # Rows come back in a different order than the batch: attribution is by key, never by position.
    rows = [row("libero_10", 1108), row("libero_10", 1102), row("libero_10", 1105)]
    got = match_round_rows(batch, rows, "round 0 adversary")
    assert [s.task_id for s in got] == [1109, 1103, 1106]


def test_empty_batch_with_no_rows_is_a_match():
    assert match_round_rows([], [], "round 0 adversary") == []


def test_missing_row_raises_and_names_it():
    with pytest.raises(ValueError) as e:
        match_round_rows(batch_of(1103, 1106), [row("libero_10", 1102)], "round 4 uniform")
    msg = str(e.value)
    assert "round 4 uniform" in msg and "missing" in msg and "libero_10 1105" in msg
    assert "unexpected" not in msg


def test_extra_row_raises_and_names_it():
    # 1103 is a valid scenario id but not in this batch; as an index it would be 1102 (the first batch member).
    rows = [row("libero_10", 1102), row("libero_10", 1105), row("libero_10", 1103)]
    with pytest.raises(ValueError) as e:
        match_round_rows(batch_of(1103, 1106), rows, "round 0 adversary")
    msg = str(e.value)
    assert "unexpected" in msg and "libero_10 1103" in msg and "missing" not in msg


def test_row_from_another_suite_raises_and_names_it():
    rows = [row("libero_goal", 1102), row("libero_10", 1105)]
    with pytest.raises(ValueError) as e:
        match_round_rows(batch_of(1103, 1106), rows, "round 0 adversary")
    msg = str(e.value)
    assert "missing" in msg and "libero_10 1102" in msg
    assert "unexpected" in msg and "libero_goal 1102" in msg


def test_a_duplicated_row_is_extra_even_though_the_set_of_rows_matches():
    rows = [row("libero_10", 1102), row("libero_10", 1105), row("libero_10", 1102)]
    with pytest.raises(ValueError) as e:
        match_round_rows(batch_of(1103, 1106), rows, "round 0 adversary")
    assert "unexpected" in str(e.value) and "libero_10 1102" in str(e.value)


def test_same_index_in_two_suites_are_different_scenarios():
    batch = batch_of(7) + batch_of(7, suite="libero_goal")
    got = match_round_rows(batch, [row("libero_goal", 6), row("libero_10", 6)], "round 0 adversary")
    assert [s.suite for s in got] == ["libero_goal", "libero_10"]


def test_row_without_task_index_raises_a_named_error():
    with pytest.raises(ValueError, match="task_index"):
        match_round_rows(batch_of(1103), [{"suite": "libero_10", "valid": True}], "round 2 uniform")


def test_every_scenario_of_the_shared_fixture_round_trips():
    batch = make_scenarios(per_cell=2)[:25]
    rows = [row(s.suite, s.task_id - 1) for s in reversed(batch)]  # 0-based logged index = task id - 1
    assert match_round_rows(batch, rows, "r") == list(reversed(batch))


# --- refuse_existing_runs ---------------------------------------------------------------------------------------


def test_existing_episodes_jsonl_in_an_arm_dir_is_refused_and_named(tmp_path):
    (tmp_path / "uniform").mkdir()
    (tmp_path / "uniform" / "episodes.jsonl").write_text("")  # even empty: the recorder would append to it
    with pytest.raises(FileExistsError) as e:
        refuse_existing_runs(tmp_path, ["adversary", "uniform"])
    assert str(tmp_path / "uniform" / "episodes.jsonl") in str(e.value)


def test_fresh_out_dir_is_accepted_including_the_one_sbatch_prepares(tmp_path):
    refuse_existing_runs(tmp_path / "does_not_exist_yet", ["adversary", "uniform"])
    (tmp_path / "search.log").write_text("")  # search.sbatch makes DIR and redirects the log into it first
    refuse_existing_runs(tmp_path, ["adversary", "uniform"])


def test_only_the_arms_being_run_are_checked(tmp_path):
    (tmp_path / "adversary").mkdir()
    (tmp_path / "adversary" / "episodes.jsonl").write_text("{}\n")
    refuse_existing_runs(tmp_path, ["uniform"])


# --- the real search.py loop, with a stand-in for lerobot-eval --------------------------------------------------

# Stand-in for the LeRobot side. Behaviour it claims (UNVERIFIED against LeRobot, see module docstring): one call per
# round, task ids read from the --env.task_ids argument, one episode per id, logged `task_index` equal to that id,
# the last episode flushed by the next start() or by search.py's rec.finish().
# FAKE_MODE misbehaves only on the FAKE_BAD_CALL-th call (0-based over rounds and arms).
# If ARGV_LOG is set, each call appends the argv it was given. That lerobot-eval takes --seed comes from the T1 and T2
# cluster runs, which passed it (LeRobot e581c1d, RESULTS 2026-12-23); the stand-in does nothing with it.
RUNNER = '''
import importlib.metadata, json, os, re, runpy, sys, types
import numpy as np
from redqueen.splits import load_split

state = {"calls": 0}
hooks = types.ModuleType("redqueen.lerobot_hooks")
hooks.install = lambda rec, k_samples: None
hooks.set_recorder = lambda rec: state.__setitem__("rec", rec)
sys.modules["redqueen.lerobot_hooks"] = hooks

def fake_eval():
    if log := os.environ.get("ARGV_LOG"):
        with open(log, "a") as f:
            f.write(json.dumps(sys.argv) + "\\n")
    ids = [int(x) for x in re.search(r"task_ids=\\[(.*?)\\]", " ".join(sys.argv)).group(1).split(",")]
    mode, bad = os.environ["FAKE_MODE"], int(os.environ["FAKE_BAD_CALL"])
    emit = [("libero_10", i) for i in ids]
    if state["calls"] == bad:
        if mode == "drop":
            emit = emit[:1] + emit[2:]
        elif mode == "extra_in_pool":
            other = next(s.registry_index for s in load_split("loop_pool") if s.registry_index not in ids)
            emit = emit + [("libero_10", other)]
        elif mode == "other_suite":
            emit[1] = ("libero_goal", emit[1][1])
        elif mode == "duplicate":
            emit = emit + [emit[0]]
    state["calls"] += 1
    rec = state["rec"]
    for suite, i in emit:
        rec.start({"suite": suite, "task_index": i}, success_at_reset=False, state0=np.zeros(2))
        rec.add_step(np.zeros(7), np.zeros(2), raw_success=(i % 2 == 0))

class EP:
    name = "lerobot-eval"
    load = staticmethod(lambda: fake_eval)

importlib.metadata.entry_points = lambda **kw: [EP]
sys.argv = ["search.py"] + sys.argv[1:]
runpy.run_path("SEARCH_PATH", run_name="__main__")
'''.replace("SEARCH_PATH", str(SEARCH))


def run_search(tmp_path, out, mode="ok", bad_call=0, arms=("adversary", "uniform"), flags=(), env=()):
    runner = tmp_path / "runner.py"
    runner.write_text(RUNNER)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "FAKE_MODE": mode, "FAKE_BAD_CALL": str(bad_call), **dict(env)}
    cmd = [sys.executable, str(runner), "--out", str(out), "--rounds", "2", "--batch", "3", "--raw-language",
           "--stable-steps", "1", "--arms", *arms, *flags]  # a flag given twice takes its last value
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)


def rows_of(path):
    return [json.loads(x) for x in open(path)]


def test_a_clean_run_still_finishes_and_feeds_every_row_to_the_adversary(tmp_path):
    out = tmp_path / "run"
    p = run_search(tmp_path, out)
    assert p.returncode == 0, p.stderr[-1500:]
    for arm in ("adversary", "uniform"):
        assert len(rows_of(out / arm / "episodes.jsonl")) == 6  # 2 rounds x 3
    rows = rows_of(out / "adversary" / "episodes.jsonl")
    stats = json.loads((out / "adversary" / "sampler_stats.json").read_text()).values()
    # The stand-in succeeds on even indices: the sampler must have seen each row once, with its own outcome.
    assert sum(s["failures"] for s in stats) == sum(r["task_index"] % 2 == 1 for r in rows)
    assert sum(s["successes"] for s in stats) == sum(r["task_index"] % 2 == 0 for r in rows)
    assert len({r["task_index"] for r in rows}) == 6


@pytest.mark.parametrize("mode", ["drop", "extra_in_pool", "other_suite", "duplicate"])
@pytest.mark.parametrize("bad_call", [0, 3])  # round 0 adversary; round 1 uniform (the last call)
def test_a_round_whose_rows_do_not_match_its_batch_stops_the_run(tmp_path, mode, bad_call):
    out = tmp_path / "run"
    p = run_search(tmp_path, out, mode=mode, bad_call=bad_call)
    assert p.returncode != 0
    assert "round" in p.stderr and ("missing" in p.stderr or "unexpected" in p.stderr), p.stderr[-1500:]
    if bad_call == 0:  # nothing ran after the bad round
        assert not (out / "uniform" / "episodes.jsonl").exists()


def test_search_refuses_an_out_dir_that_already_holds_an_arm_log(tmp_path):
    out = tmp_path / "run"
    (out / "uniform").mkdir(parents=True)
    old = out / "uniform" / "episodes.jsonl"
    old.write_text(json.dumps(row("libero_10", 1102)) + "\n")
    p = run_search(tmp_path, out)
    assert p.returncode != 0 and str(old) in p.stderr
    assert old.read_text() == json.dumps(row("libero_10", 1102)) + "\n"
    assert not (out / "adversary").exists() and not (out / "meta.json").exists()  # refused before anything was created
