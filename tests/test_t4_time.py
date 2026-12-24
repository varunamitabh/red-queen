"""PLAN T4/4.6: analyze_time.py reports failure type, warning time before overdue, and real elapsed time.

Episodes are written by the real EpisodeRecorder on real LIBERO-10 loop-pool scenarios, with actions, scores,
think times and lengths chosen by hand. A call of level v holds 2 chunks, all 0 and all 2v, so its disagreement
is v*v; inconsistency and feature drift are 0 everywhere. A success holds the predicate over its last 10 steps,
so an episode of n steps is stable at step n - 1 and first true at step n - 10. That the first three of the
seven action values are the arm's translation command is LIBERO's controller layout, UNVERIFIED here (BUILD_LOG
CLUSTER CHECK T4/4.6).
"""
import contextlib
import io
import json
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from redqueen.recorder import EpisodeRecorder
from redqueen.stats import wilson_interval
from test_t4_alarm import LAYOUT, LIGHT, ROBOT, ROOT, A, B, C, picker

SCRIPT = ROOT / "scripts" / "analyze_time.py"
MOVE, STILL = [0.5, 0, 0, 0, 0, 0, -1], [0, 0, 0, 0, 0, 0, -1]


def run(path):
    out, err, code = io.StringIO(), "", 0
    argv, sys.argv = sys.argv, [str(SCRIPT), str(path)]
    sys.path.insert(0, str(SCRIPT.parent))  # what `python scripts/analyze_time.py` does by itself
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(SCRIPT), run_name="__main__")
    except SystemExit as e:
        code, err = 1, str(e.code)
    finally:
        sys.argv = argv
        sys.path.remove(str(SCRIPT.parent))
    return SimpleNamespace(returncode=code, stdout=out.getvalue(), stderr=err)


def episode(rec, scen, n=100, success=False, calls=None, actions=None, think=None, meta=None,
            solved_at_reset=False):
    """`calls` maps a step to the level of the policy call made before it; `actions` maps a range of steps to
    an action; `think` gives think_s per step, None for a log that timed nothing."""
    calls = {0: 1} if calls is None else calls
    rec.start({"suite": scen.suite, "task_index": scen.registry_index, "task_name": scen.name, **(meta or {})},
              success_at_reset=solved_at_reset, state0=np.zeros(4))
    for t in range(n):
        if t in calls:
            chunks = np.zeros((2, 400, 7))  # longer than any gap between calls, as real chunks are
            chunks[1] = 2 * calls[t]
            rec.add_chunk(chunks, np.ones(6))
        action = next((a for steps, a in (actions or {}).items() if t in steps), MOVE)
        rec.add_step(np.array(action, float), np.zeros(4), success and t >= n - 10,
                     None if think is None else think[t])
    return rec.finish()


def recorder(path, k=4):
    return EpisodeRecorder(path, {"run_tag": "t", "k_samples": k}, hold=10)


def cell(k, n):
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} {100 * k / n:.0f}% ({100 * lo:.0f}..{100 * hi:.0f}%)"


def lines(stdout, title, count):
    """`count` stripped lines under the line that starts with `title`."""
    out = stdout.splitlines()
    i = next((i for i, ln in enumerate(out) if ln.strip().startswith(title)), None)
    assert i is not None, f"no line starts with {title!r} in:\n{stdout}"
    return [ln.strip() for ln in out[i + 1:i + 1 + count]]


def line(stdout, start):
    [found] = [ln.strip() for ln in stdout.splitlines() if ln.strip().startswith(start)]
    return found


# stalled ----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def stalled(tmp_path_factory):
    d = tmp_path_factory.mktemp("stalled")
    rec, pick = recorder(d), picker()
    spin = [0, 0.1, 0, 1, 1, 1, 1]  # translation exactly at the limit; rotation and gripper do not count
    for actions in ({range(50, 100): STILL},                             # 50 in a row, to the end: stalled
                    {range(10, 59): STILL},                              # 49 in a row: active
                    {range(0, 30): STILL, range(31, 61): STILL},         # 60 in all, 30 in a row: active
                    {range(20, 70): spin},                               # norm 0.1: stalled
                    {range(0, 60): [0.07, 0.07, 0.07, 0, 0, 0, 0]}):     # norm 0.12 > 0.1: active
        episode(rec, pick(A, LAYOUT), actions=actions)
    episode(rec, pick(A, LAYOUT), success=True, actions={range(0, 56): STILL})
    episode(rec, pick(A, LAYOUT), success=True)
    episode(rec, pick(A, LAYOUT), actions={range(0, 100): STILL}, solved_at_reset=True)  # invalid
    r = run(d)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_stalled_needs_fifty_commanded_still_steps_in_a_row(stalled):
    assert line(stalled, "stalled failures:") == f"stalled failures: {cell(2, 5)}"
    assert line(stalled, "active failures:") == f"active failures: {cell(3, 5)}"
    assert line(stalled, "successes with such a stretch:") == f"successes with such a stretch: {cell(1, 2)}"


def test_the_share_of_still_steps_is_shown_for_both_outcomes(stalled):
    # Per episode: failures 50, 49, 60, 50, 0 %; successes 56, 0 %.
    assert line(stalled, "still steps per failure:") == "still steps per failure: median 50% (0..60%)"
    assert line(stalled, "still steps per success:") == "still steps per success: median 28% (0..56%)"


def test_the_label_says_it_is_the_commanded_motion(stalled):
    assert "commanded" in line(stalled, "Stalled")
    assert "not whether the arm moved" in stalled
    assert "lead time" in stalled and "None of this is a lead time" in stalled


def test_invalid_rows_are_left_out_and_counted(stalled):
    assert "7 valid episodes: 5 failed, 2 succeeded" in stalled
    assert "invalid episodes, excluded: 1 (1 x solved before the policy acted)" in stalled


# overdue and warning time -----------------------------------------------------------------------------

def overdue_run(d):
    """A: 9 in-time successes and 1 failure. B: 8 successes (3 overdue, 2 with a false alarm) and 5 failures.
    C: 1 failure. Unseen task: B is judged by A's 9 successes, C by all 17, A by B's 8, too few."""
    rec, pick = recorder(d), picker()
    for n in [100] * 8 + [200]:
        episode(rec, pick(A, LAYOUT), n, success=True, calls={0: 2})
    for n, calls in ((100, {0: 2}), (100, {0: 2}), (100, {0: 2}), (100, {0: 2, 20: 6}),
                     (350, {0: 2}), (351, {0: 2}), (352, {0: 2}), (380, {0: 2, 360: 6})):
        episode(rec, pick(B, ROBOT), n, success=True, calls=calls)
    for alarm in (100, 349, 350, 351, None):
        episode(rec, pick(B, LAYOUT), 400, calls={0: 1} if alarm is None else {0: 1, alarm: 7})
    episode(rec, pick(C, ROBOT), 400, calls={0: 1, 300: 7})
    episode(rec, pick(A, LIGHT), 400, calls={0: 1, 50: 7})


@pytest.fixture(scope="module")
def overdue(tmp_path_factory):
    d = tmp_path_factory.mktemp("overdue")
    overdue_run(d)
    r = run(d)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_successes_not_stable_by_step_349_are_counted_as_later(overdue):
    # Stable at 349, 350, 351 and 379; the one stable at 350 had its predicate first true at 341.
    assert line(overdue, "successes that came later") == (
        f"successes that came later (not stable by step 349): {cell(3, 17)}")
    assert "the first overdue step is 350" in overdue


def test_a_warning_is_a_first_alarm_on_a_failure_at_step_349_or_earlier(overdue):
    # Alarms at 100, 349, 300 warn (250, 1 and 50 steps left); 350 and 351 are late; one never alarms.
    warned, late, false = lines(overdue, "disagreement, unseen task", 3)
    assert warned == f"warned {cell(3, 6)} of judged failures; steps left: median 50 (1..250)"
    assert late == ("not warned: 2 first alarm at step 350 or later, 1 no alarm; "
                    "not judged (no threshold): 1 failures, 9 successes")
    assert false == f"false alarms before step 350: {cell(1, 8)}"  # the alarm at step 360 is not before it


def test_the_seen_task_row_is_reported_too(overdue):
    # 17 successes over 10 folds: every threshold is the calibration maximum, 36 (the two spikes are in
    # different folds of task B), and the failures' 49 is above it. A's failure is judged here: 300 left.
    warned, late, false = lines(overdue, "disagreement, seen task", 3)
    assert warned == f"warned {cell(4, 7)} of judged failures; steps left: median 150 (1..300)"
    assert late.startswith("not warned: 2 first alarm at step 350 or later, 1 no alarm; ")
    assert late.endswith("0 failures, 0 successes")
    assert false == f"false alarms before step 350: {cell(0, 17)}"


def test_the_timestep_baseline_is_reported_the_same_way(overdue):
    # Unseen: B's threshold is A's longest success, 200 steps, so B alarms at step 200; C's is 352 steps.
    warned, late, false = lines(overdue, "timestep, unseen task", 3)
    assert warned == f"warned {cell(5, 6)} of judged failures; steps left: median 150 (150..150)"
    assert late.startswith("not warned: 1 first alarm at step 350 or later, 0 no alarm; ")
    assert false == f"false alarms before step 350: {cell(4, 8)}"
    assert lines(overdue, "timestep, seen task", 1) == [
        f"warned {cell(0, 7)} of judged failures; steps left: none"]


def test_a_score_that_never_alarms_warns_of_nothing(overdue):
    for name in ("inconsistency", "feature_drift"):
        warned, late = lines(overdue, f"{name}, unseen task", 2)
        assert warned == f"warned {cell(0, 6)} of judged failures; steps left: none"
        assert late.startswith("not warned: 0 first alarm at step 350 or later, 6 no alarm; ")


def test_a_log_without_think_s_keeps_the_other_tables(overdue):
    assert line(overdue, "Elapsed time: REFUSED") == (
        "Elapsed time: REFUSED. 24 of 24 valid episodes lack think_s, control_freq or gpu (logs written "
        "before these were recorded lack them), so no time is reported.")
    assert "success within" not in overdue and "time to success" not in overdue
    assert "stalled failures:" in overdue


def test_no_successes_leaves_nothing_to_judge(tmp_path):
    rec, pick = recorder(tmp_path), picker()
    episode(rec, pick(A, LAYOUT), 400)
    episode(rec, pick(B, LAYOUT), 400)
    r = run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert line(r.stdout, "successes that came later") .endswith("no estimate (n=0)")
    warned, late, false = lines(r.stdout, "disagreement, unseen task", 3)
    assert warned == "warned no estimate (n=0) of judged failures; steps left: none"
    assert late.endswith("not judged (no threshold): 2 failures, 0 successes")
    assert false == "false alarms before step 350: no estimate (n=0)"
    assert line(r.stdout, "still steps per success:") == "still steps per success: no estimate (n=0)"


def test_another_suite_has_no_warning_table_and_says_why(tmp_path):
    rec = recorder(tmp_path)
    scen = SimpleNamespace(suite="libero_goal", registry_index=3, name="open_the_drawer")
    episode(rec, scen, 100, success=True)
    r = run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "No warning time: D-10 is defined over LIBERO-10's base tasks" in r.stdout
    assert "libero_goal" in r.stdout and "warned" not in r.stdout.split("No warning time")[1]


# elapsed time -----------------------------------------------------------------------------------------

def timed(rec, scen, n, call_think, between=0.125, success=True, gpu="GPU-A", hz=20.0, **kw):
    """`call_think` maps each policy-call step to its think_s; every other step gets `between`."""
    think = [call_think.get(t, between) for t in range(n)]
    return episode(rec, scen, n, success=success, calls=dict.fromkeys(call_think, 1), think=think,
                   meta={"control_freq": hz, "gpu": gpu}, **kw)


@pytest.fixture(scope="module")
def times(tmp_path_factory):
    d = tmp_path_factory.mktemp("times")
    rec, pick = recorder(d / "k4"), picker()
    # stable at step 100, itself a policy call: 101 / 20 = 5.05 s simulated + 2 s policy = 7.05 s
    timed(rec, pick(A, LAYOUT), 101, {0: 0.5, 100: 1.5})
    timed(rec, pick(A, LAYOUT), 300, {0: 2.0, 100: 3.0})           # 15 + 5 = 20 s: meets 20 s exactly
    timed(rec, pick(A, LAYOUT), 300, {0: 2.0, 100: 3.25})          # 15 + 5.25 = 20.25 s
    timed(rec, pick(A, LAYOUT), 400, {0: 2.0, 200: 3.0}, success=False)      # 20 + 5 = 25 s, failed
    timed(rec, pick(A, LAYOUT), 100, {0: 100.0}, solved_at_reset=True)       # invalid
    timed(recorder(d / "k1", k=1), pick(B, LAYOUT), 40, {0: 1.0}, between=0.25, gpu="GPU-B")   # 2 + 1 = 3 s
    r = run(d)
    assert r.returncode == 0, r.stderr
    return r.stdout


def group(stdout, title, count=12):
    return "\n".join(lines(stdout, title, count))


def test_elapsed_time_is_simulated_time_plus_the_policy_calls(times):
    g = lines(times, "GPU-A, K=4, 20 Hz: 4 valid episodes, 3 succeeded", 2)
    assert g[0] == "time to success, successes only: median 20 s (7.05..20.25)"
    assert g[1] == "of which simulated: median 15 s; on policy calls: median 5 s"
    # policy 17.25 s of 72.3 s over all four valid episodes
    assert "share of elapsed time on policy calls, all valid episodes: 24%" in group(times, "GPU-A, K=4")


def test_success_within_a_deadline_is_over_all_valid_episodes(times):
    g = group(times, "GPU-A, K=4")
    for deadline, k in ((20, 2), (30, 3), (40, 3), (60, 3)):
        assert f"success within {deadline} s: {cell(k, 4)}" in g
    assert f"success at any time: {cell(3, 4)}" in g


def test_think_time_between_calls_is_harness_overhead_apart(times):
    # 99 + 298 + 298 + 398 steps without a call, 0.125 s each
    assert ("harness overhead, not in the times above: median 0.125 s per step between calls; 136.6 s over "
            "these episodes") in group(times, "GPU-A, K=4")
    assert "median 0.25 s per step between calls; 9.75 s" in group(times, "GPU-B, K=1")


def test_gpus_and_k_are_reported_apart(times):
    g = lines(times, "GPU-B, K=1, 20 Hz: 1 valid episodes, 1 succeeded", 2)
    assert g[0] == "time to success, successes only: median 3 s (3..3)"
    assert f"success within 20 s: {cell(1, 1)}" in group(times, "GPU-B, K=1")


def test_the_time_table_states_its_assumptions(times):
    header = times.split("Real elapsed time")[1].split("GPU-A, K=4")[0]
    for phrase in ("scene is assumed to stay put while the policy computes", "monitor's extra samples",
                   "successes only", "says nothing about failures", "all valid episodes",
                   "became stable", "not the policy"):
        assert phrase in header, phrase
    assert "No warning time: 1 of 5 valid episodes have K=1" in times


def test_a_k1_log_alone_gets_its_time_table(tmp_path):
    rec, pick = recorder(tmp_path, k=1), picker()
    timed(rec, pick(A, LAYOUT), 100, {0: 1.0, 50: 1.5})
    timed(rec, pick(B, LAYOUT), 100, {0: 1.0}, hz=10.0)                        # 100 / 10 + 1 = 11 s
    timed(rec, pick(B, LAYOUT), 400, {0: 1.0}, success=False, gpu="GPU-C")
    r = run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "No warning time: 3 of 3 valid episodes have K=1" in r.stdout and "stalled failures:" in r.stdout
    assert lines(r.stdout, "GPU-A, K=1, 20 Hz", 1) == ["time to success, successes only: median 7.5 s (7.5..7.5)"]
    assert lines(r.stdout, "GPU-A, K=1, 10 Hz", 1) == ["time to success, successes only: median 11 s (11..11)"]
    assert lines(r.stdout, "GPU-C, K=1, 20 Hz", 1) == ["time to success, successes only: none"]


@pytest.mark.parametrize("lack", ["think_s", "control_freq", "gpu", "array"])
def test_one_episode_without_timing_refuses_the_whole_time_table(tmp_path, lack):
    rec, pick = recorder(tmp_path), picker()
    timed(rec, pick(A, LAYOUT), 100, {0: 1.0})
    row = timed(rec, pick(A, LAYOUT), 100, {0: 1.0})
    if lack in ("think_s", "array"):
        path = tmp_path / row["file"]
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files if k != "think_s"}
        if lack == "think_s":
            arrays["think_s"] = np.zeros(0, np.float32)  # what the recorder writes when nothing was timed
        np.savez(path, **arrays)
    else:
        log = tmp_path / "episodes.jsonl"
        rows = [json.loads(ln) for ln in log.read_text().splitlines()]
        del rows[1][lack]
        log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    r = run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "Elapsed time: REFUSED. 1 of 2 valid episodes lack" in r.stdout
    assert "success within" not in r.stdout and "stalled failures:" in r.stdout


@pytest.mark.parametrize("break_it, message", [
    (lambda a: a.update(think_s=a["think_s"][:-1]), "think_s"),
    (lambda a: a.update(think_s=a["think_s"] - 1), "think_s"),
    (lambda a: a.update(think_s=a["think_s"] * np.nan), "think_s"),
    (lambda a: a.update(actions=a["actions"] * np.nan), "actions"),
    (lambda a: a.update(chunk_step=a["chunk_step"][:0]), "no policy call"),
], ids=["short", "negative", "nan think", "nan actions", "no call"])
def test_a_broken_episode_stops_the_analysis_before_any_table(tmp_path, break_it, message):
    row = timed(recorder(tmp_path), picker()(A, LAYOUT), 100, {0: 1.0})
    path = tmp_path / row["file"]
    with np.load(path) as z:
        arrays = dict(z)
    break_it(arrays)
    np.savez(path, **arrays)
    r = run(tmp_path)
    assert r.returncode != 0 and message in r.stderr and row["file"] in r.stderr
    assert r.stdout == ""


def test_a_missing_episode_file_or_an_empty_directory_stops(tmp_path):
    r = run(tmp_path)
    assert r.returncode != 0 and "no episodes" in r.stderr
    row = timed(recorder(tmp_path), picker()(A, LAYOUT), 100, {0: 1.0})
    (tmp_path / row["file"]).unlink()
    r = run(tmp_path)
    assert r.returncode != 0 and "have no .npz file" in r.stderr and row["file"] in r.stderr
    assert r.stdout == ""
