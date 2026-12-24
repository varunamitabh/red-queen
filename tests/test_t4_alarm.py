"""PLAN T4/4.2, D-10: analyze_monitor.py judges the alarm only on episodes its threshold never saw.

Episodes are written by the real EpisodeRecorder, on real LIBERO-10 loop-pool scenarios (name and registry
index from the classification file), with scores chosen by hand: a call of level v holds K=2 chunks, all 0
and all 2v, so its disagreement is v*v; inconsistency (sample 0 is always 0) and feature drift (constant
features) are 0 everywhere. A call covers 2 steps, so call i starts at step 2i. The script is run in this
process (runpy), which keeps the suite fast; the subprocess tests are in test_t0_analyze_monitor.py.
"""
import contextlib
import io
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from redqueen.recorder import EpisodeRecorder
from redqueen.splits import load_split
from redqueen.stats import wilson_interval

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "analyze_monitor.py"
POOL = [s for s in load_split("loop_pool", ROOT / "configs" / "exam_manifest.json",
                              ROOT / "configs" / "task_classification.json") if s.suite == "libero_10"]

# A part of the file name that names the base task, and that task's instruction written out by hand.
A, TASK_A = "turn_on_the_stove_and_put_the_moka_pot_on_it", "turn on the stove and put the moka pot on it"
B, TASK_B = "put_both_moka_pots_on_the_stove", "put both moka pots on the stove"
C, TASK_C = ("put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
             "put the yellow and white mug in the microwave and close it")
D, TASK_D = ("put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
             "put both the cream cheese box and the butter in the basket")
LAYOUT, ROBOT, LANGUAGE, LIGHT = ("Objects Layout", "Robot Initial States", "Language Instructions",
                                  "Light Conditions")


def picker():
    """Hands out each real scenario once: pick(base-task part, family)."""
    used = set()

    def pick(part, family):
        s = next(s for s in POOL if part in s.name and s.family == family and s not in used)
        used.add(s)
        return s

    return pick


def episode(rec, scen, levels, success, k=2, features="all", chunk_shape=None, index=None):
    rec.start({"suite": scen.suite, "task_index": scen.registry_index if index is None else index,
               "task_name": scen.name}, success_at_reset=False, state0=np.zeros(4))
    for c, v in enumerate(levels):
        chunks = np.zeros(chunk_shape or (k, 4, 7))
        chunks[1:] = 2 * v
        keep = features == "all" or (features == "first" and c == 0)
        rec.add_chunk(chunks, np.ones(6) if keep else None)
        for t in range(2):
            rec.add_step(np.zeros(7), np.zeros(4), success and c == len(levels) - 1 and t == 1)
    return rec.finish()


def plan(c_success=5):
    """4 base tasks, 27 successes and 8 failures: (part, family, call levels, success)."""
    out = [(A, LAYOUT, [2], True)] * 9 + [(B, ROBOT, [3], True)] * 9 + [(C, LANGUAGE, [1, c_success], True)] * 9
    out += [(A, LIGHT, [4, 1, 1], False)] * 2
    out += [(B, LANGUAGE, [1, 3], False)]  # peak 9
    out += [(C, ROBOT, [1, 6], False), (C, ROBOT, [1, 1, 6], False),  # first above 25 at steps 2 and 4
            (C, LAYOUT, [1, 1, 1, 4], False),  # 16: above 9 at step 6, below 25
            (C, LAYOUT, [1, 3], False)]  # peak 9: equal to C's held-out threshold, so no alarm
    out += [(D, ROBOT, [1, 7], False)]  # D has no success at all
    return out


def write(out_dir, episodes):
    rec = EpisodeRecorder(out_dir, {"run_tag": "t"}, hold=1)
    pick = picker()
    for part, family, levels, success in episodes:
        episode(rec, pick(part, family), levels, success)


def run_script(path, *extra):
    out, err, code = io.StringIO(), "", 0
    argv, sys.argv = sys.argv, [str(SCRIPT), str(path), "--at", "2", "4", *extra]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(SCRIPT), run_name="__main__")
    except SystemExit as e:
        code, err = 1, str(e.code)
    except ValueError as e:
        code, err = 1, f"ValueError: {e}"
    finally:
        sys.argv = argv
    return SimpleNamespace(returncode=code, stdout=out.getvalue(), stderr=err)


def block(stdout, section, title):
    """The indented lines under `title` in the alarm section `section`."""
    lines = stdout.splitlines()
    start = lines.index(section)
    i = next(i for i in range(start + 1, len(lines)) if lines[i].startswith(f"  {title}"))
    j = next((j for j in range(i + 1, len(lines)) if not lines[j].startswith("    ")), len(lines))
    return [lines[i], *(ln.strip() for ln in lines[i + 1:j])]


def cell(stdout, section, title, label):
    """The one line of a per-task or per-family block that ends in `label`, as its " | " fields."""
    [line] = [ln for ln in block(stdout, section, title)[1:] if ln.endswith(f"| {label}")]
    return [field.strip() for field in line.split(" | ")[:-1]]


@pytest.fixture(scope="module")
def hand(tmp_path_factory):
    d = tmp_path_factory.mktemp("hand")
    write(d, plan())
    r = run_script(d)
    assert r.returncode == 0, r.stderr
    return r.stdout


def pct(k, n):
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} {100 * k / n:.0f}% (Wilson {100 * lo:.0f}..{100 * hi:.0f}%"


def test_unseen_task_row_matches_the_hand_count(hand):
    # A, B judged at 25 (from C's and each other's successes); C at 9; D, without successes, at 25.
    # Caught: C [1,6] step 2, [1,1,6] step 4, [1,1,1,4] step 6, D step 2. In-sample would give 3/8, 0/27.
    title, caught, false = block(hand, "Pooled", "disagreement, unseen task")
    assert title.endswith("threshold 9..25 from 18..27 successes")
    assert caught.startswith(f"caught {pct(4, 8)}") and caught.endswith("first alarm step: median 3 (2..6)")
    assert false.startswith(f"false alarms {pct(9, 27)}") and false.endswith("first alarm step: median 2 (2..2)")


def test_seen_task_row_holds_out_episodes_within_the_tasks(hand):
    # 9 successes of each of A, B, C in 10 balanced folds: every fold's threshold is 25 from 24 or 25.
    title, caught, false = block(hand, "Pooled", "disagreement, seen task")
    assert title.endswith("threshold 25..25 from 24..25 successes")
    assert caught.startswith(f"caught {pct(3, 8)}") and caught.endswith("median 2 (2..4)")
    assert false.startswith(f"false alarms {pct(0, 27)}") and false.endswith("first alarm step: none")


def test_the_timestep_baseline_is_judged_the_same_way(hand):
    # Steps: successes A 2, B 2, C 4. Unseen: C's threshold is 2/520 (all of C's successes alarm at step 2),
    # the others 4/520. Seen: every fold 4/520, so only the 6- and 8-step failures alarm, at step 4.
    _, caught, false = block(hand, "Pooled", "timestep, unseen task")
    assert caught.startswith(f"caught {pct(6, 8)}") and caught.endswith("median 2 (2..4)")
    assert false.startswith(f"false alarms {pct(9, 27)}")
    _, caught, false = block(hand, "Pooled", "timestep, seen task")
    assert caught.startswith(f"caught {pct(4, 8)}") and caught.endswith("median 4 (4..4)")
    assert false.startswith(f"false alarms {pct(0, 27)}")


def test_a_score_tied_with_the_threshold_raises_no_alarm(hand):
    for name in ("inconsistency", "feature_drift"):  # 0 everywhere, so every threshold is 0
        for row in ("unseen", "seen"):
            _, caught, false = block(hand, "Pooled", f"{name}, {row} task")
            assert caught.startswith(f"caught {pct(0, 8)}") and false.startswith(f"false alarms {pct(0, 27)}")


def test_per_task_counts_thresholds_and_no_estimate(hand):
    def row(task):
        caught, false, first, thr = cell(hand, "By base task", "disagreement, unseen task", task)
        return caught.split()[1], false.split(maxsplit=2)[2], first, thr

    assert row(TASK_A)[0] == "0/2" and row(TASK_A)[1].startswith("0/9 ")
    assert row(TASK_A)[2:] == ("first alarm step -", "threshold 25 from 18")
    assert row(TASK_B)[0] == "0/1" and row(TASK_B)[3] == "threshold 25 from 18"
    assert row(TASK_C)[0] == "3/4" and row(TASK_C)[1].startswith("9/9 ")
    assert row(TASK_C)[2:] == ("first alarm step 4", "threshold 9 from 18")
    assert row(TASK_D)[0] == "1/1" and row(TASK_D)[1] == "no estimate (n=0)"
    assert row(TASK_D)[3] == "threshold 25 from 27"


def test_per_family_counts(hand):
    def row(family):
        caught, false, _ = cell(hand, "By family", "disagreement, unseen task", family)
        return caught.split(maxsplit=1)[1], false.split(maxsplit=2)[2]

    assert row(LAYOUT)[0].startswith("1/2 ") and row(LAYOUT)[1].startswith("0/9 ")
    assert row(ROBOT)[0].startswith("3/3 ") and row(ROBOT)[1].startswith("0/9 ")
    assert row(LANGUAGE)[0].startswith("0/1 ") and row(LANGUAGE)[1].startswith("9/9 ")
    assert row(LIGHT)[0].startswith("0/2 ") and row(LIGHT)[1] == "no estimate (n=0)"


def test_pooled_rates_carry_the_task_interval_and_count_empty_draws(hand):
    _, caught, false = block(hand, "Pooled", "disagreement, unseen task")
    # False alarms by task: 0/9, 0/9, 9/9, no success. A draw of 4 tasks is all D with probability 1/256.
    assert "tasks 0..100%, " in false
    assert 15 < int(false.split("tasks 0..100%, ")[1].split()[0]) < 70
    assert "0 empty draws)" in caught  # every task has a failure


def test_a_held_out_tasks_scores_never_move_its_own_threshold(tmp_path, hand):
    write(tmp_path, plan(c_success=8))  # only C's successes change: 25 -> 64
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    thresholds = {t: cell(r.stdout, "By base task", "disagreement, unseen task", t)[3]
                  for t in (TASK_A, TASK_B, TASK_C)}
    assert thresholds == {TASK_A: "threshold 64 from 18", TASK_B: "threshold 64 from 18",
                          TASK_C: "threshold 9 from 18"}


def test_the_header_says_what_the_first_alarm_step_is_for_every_row(hand):
    # The timestep baseline alarms at any step, a monitor score only where a policy call changes it.
    assert "First alarm: the first 0-based step at which the score is above the threshold" in hand
    assert "step of the policy call that raised it" not in hand


def test_the_in_sample_alarm_is_gone(hand):
    assert "Conformal alarm at alpha" not in hand and "Held-out conformal alarm at alpha=0.1" in hand


def test_the_seen_task_row_never_uses_the_judged_episode(tmp_path):
    # One task, ten successes with distinct scores 1..100: whatever the shuffle, the fold of the largest is
    # calibrated on the other nine (threshold 81) and alarms. In-sample the threshold is 100: no alarm.
    write(tmp_path, [(C, LAYOUT, [v], True) for v in range(1, 11)] + [(C, ROBOT, [11], False)])
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    _, caught, false = block(r.stdout, "Pooled", "disagreement, seen task")
    assert caught.startswith("caught 1/1 ") and false.startswith("false alarms 1/10 ")
    assert "tasks no estimate" in false  # one task only: nothing to resample
    title, caught, false, missed = block(r.stdout, "Pooled", "disagreement, unseen task")
    assert title.endswith("threshold none from 0..0 successes")
    assert caught == "caught no estimate (n=0)" and false == "false alarms no estimate (n=0)"
    assert missed == "not judged (no threshold): 1 failures, 10 successes"


def test_fewer_than_nine_calibration_successes_give_no_threshold(tmp_path):
    # 9 successes, exactly the fewest that give a threshold at alpha 0.1. Unseen: A and B calibrate on 4 or 5
    # (none), C, which has no success, on all 9. Seen: only the one fold without a success keeps all 9, and it
    # holds just the failure that was dealt to it.
    write(tmp_path, [(A, LAYOUT, [2], True)] * 5 + [(B, ROBOT, [3], True)] * 4 + [(C, LAYOUT, [9], False)] * 10)
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    title, caught, false, missed = block(r.stdout, "Pooled", "disagreement, unseen task")
    assert title.endswith("threshold 9..9 from 4..9 successes")
    assert caught.startswith("caught 10/10 ") and false == "false alarms no estimate (n=0)"
    assert missed == "not judged (no threshold): 0 failures, 9 successes"
    _, caught, false, missed = block(r.stdout, "Pooled", "disagreement, seen task")
    assert caught.startswith("caught 1/1 ") and false == "false alarms no estimate (n=0)"
    assert missed == "not judged (no threshold): 9 failures, 9 successes"

    # The same counts by task and family, in both rows; a group with everything judged says nothing.
    def skipped(section, row, label):
        fields = cell(r.stdout, section, f"disagreement, {row} task", label)
        return [f for f in fields if f.startswith("not judged")]

    assert skipped("By base task", "seen", TASK_A) == ["not judged 0 failures, 5 successes"]
    assert skipped("By base task", "seen", TASK_B) == ["not judged 0 failures, 4 successes"]
    assert skipped("By base task", "seen", TASK_C) == ["not judged 9 failures, 0 successes"]
    assert skipped("By family", "seen", LAYOUT) == ["not judged 9 failures, 5 successes"]
    assert skipped("By family", "seen", ROBOT) == ["not judged 0 failures, 4 successes"]
    assert skipped("By base task", "unseen", TASK_A) == ["not judged 0 failures, 5 successes"]
    assert skipped("By base task", "unseen", TASK_C) == []
    assert skipped("By family", "unseen", LAYOUT) == ["not judged 0 failures, 5 successes"]


def test_seeded_folds_are_balanced_over_tasks_and_outcomes():
    seeded_folds = runpy.run_path(str(SCRIPT), run_name="not_main")["seeded_folds"]
    tasks = np.array([t for t, n in (("x", 27), ("y", 3), ("z", 44)) for _ in range(n)])
    failed = np.arange(len(tasks)) % 3 == 0
    folds = seeded_folds(tasks, failed, seed=0)
    assert set(folds) == set(range(10))
    for outcome in (True, False):
        total = np.bincount(folds[failed == outcome], minlength=10)
        assert total.max() - total.min() <= 1
        for t in "xyz":
            per = np.bincount(folds[(failed == outcome) & (tasks == t)], minlength=10)
            assert per.max() - per.min() <= 1
    assert (folds == seeded_folds(tasks, failed, seed=0)).all()
    assert (folds != seeded_folds(tasks, failed, seed=1)).any()


def folds_by_scenario(path):
    """{task index: fold} that the script's own functions deal to the run under `path`."""
    script = runpy.run_path(str(SCRIPT), run_name="not_main")
    episodes, _, _ = script["load_run"](path)
    tasks, _ = script["tasks_and_families"](episodes)
    failed = np.array([not e["row"]["success"] for e in episodes])
    folds = script["seeded_folds"](tasks, failed, script["FOLD_SEED"])
    return {e["row"]["task_index"]: int(f) for e, f in zip(episodes, folds, strict=True)}


def test_folds_and_output_do_not_depend_on_how_the_run_was_sharded(tmp_path, hand):
    write(tmp_path / "one", plan())
    pick = picker()
    scens = [pick(part, family) for part, family, _, _ in plan()]
    shards = [EpisodeRecorder(tmp_path / "two" / f"shard{i}", {"run_tag": "t"}, hold=1) for i in (0, 1)]
    for i, (s, (_, _, levels, success)) in enumerate(reversed(list(zip(scens, plan(), strict=True)))):
        episode(shards[i % 2], s, levels, success)
    # The same 35 scenarios, read in another order. The hand-made scores give the same counts under many fold
    # assignments, so the folds are compared scenario by scenario.
    folds = folds_by_scenario(tmp_path / "two")
    assert len(folds) == 35 and folds == folds_by_scenario(tmp_path / "one")
    r = run_script(tmp_path / "two")
    assert r.returncode == 0, r.stderr
    assert r.stdout == hand


def test_invalid_rows_are_counted_with_their_reasons_and_need_no_features(tmp_path):
    write(tmp_path, plan())
    rec = EpisodeRecorder(tmp_path / "bad", {}, hold=1)
    extra = [s for s in POOL if A in s.name and s.family == ROBOT][:2]
    episode(rec, extra[0], [50], True, features="none")
    episode(rec, extra[1], [50], False)
    jl = tmp_path / "bad" / "episodes.jsonl"
    rows = [json.loads(ln) for ln in jl.read_text().splitlines()]
    rows[0].update(valid=False, invalid_reasons=["crashed: RuntimeError", "solved before the policy acted"])
    rows[1].update(valid=False, invalid_reasons=["crashed: RuntimeError"])
    jl.write_text("".join(json.dumps(row) + "\n" for row in rows))
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "35 valid episodes: 8 failed, 27 succeeded" in r.stdout
    assert ("invalid episodes, excluded: 2 (2 x crashed: RuntimeError; 1 x solved before the policy acted)"
            in r.stdout)


def one(out_dir, **kwargs):
    rec = EpisodeRecorder(out_dir, {}, hold=1)
    scen = next(s for s in POOL if A in s.name and s.family == LAYOUT)
    episode(rec, scen, kwargs.pop("levels", [1, 2]), False, **kwargs)
    return scen


def test_a_scenario_that_appears_twice_stops_the_analysis(tmp_path):
    scen = one(tmp_path / "a")
    one(tmp_path / "b")
    jl = tmp_path / "b" / "episodes.jsonl"  # an invalid second copy still means two runs were pooled
    jl.write_text(json.dumps({**json.loads(jl.read_text()), "valid": False}) + "\n")
    r = run_script(tmp_path)
    assert r.returncode != 0 and "appears twice" in r.stderr
    assert f"libero_10 task_index {scen.registry_index}" in r.stderr and r.stdout == ""


@pytest.mark.parametrize("kwargs, message", [
    ({"features": "none"}, "features"),
    ({"features": "first"}, "features"),
    ({"k": 1}, "chunks"),
    ({"chunk_shape": (4, 7)}, "chunks"),
    ({"levels": []}, "chunks"),
    ({"levels": [1, np.inf]}, "not finite"),
])
def test_empty_or_malformed_policy_outputs_stop_the_analysis(tmp_path, kwargs, message):
    if kwargs.get("levels") == []:  # an episode with steps and no policy call
        rec = EpisodeRecorder(tmp_path, {}, hold=1)
        rec.start({"suite": "libero_10", "task_index": POOL[0].registry_index, "task_name": POOL[0].name},
                  False, np.zeros(4))
        rec.add_step(np.zeros(7), np.zeros(4), False)
        rec.finish()
    else:
        one(tmp_path, **kwargs)
    r = run_script(tmp_path)
    assert r.returncode != 0 and message in r.stderr and ".npz" in r.stderr
    assert "valid episodes" not in r.stdout


def test_a_row_that_does_not_match_the_registry_stops_the_analysis(tmp_path):
    # I5: the logged index must name a scenario of the same base task as the logged name. POOL[0] is not A.
    assert A not in POOL[0].name
    for name, index in (("unknown", 999999), ("other", POOL[0].registry_index)):
        one(tmp_path / name, index=index)
        r = run_script(tmp_path / name)
        assert r.returncode != 0 and f"task_index {index}" in r.stderr
        assert "Pooled" not in r.stdout


def test_a_row_is_matched_at_its_own_registry_index_at_a_task_boundary(tmp_path):
    # I5, P7: registry index 364 is a variant of D and the next index, 365, one of A, so a lookup that is one
    # off finds another base task. Neither threshold exists, so each row shows up as not judged under its task.
    last, first = (next(s for s in POOL if s.registry_index == i) for i in (364, 365))
    assert D in last.name and A in first.name
    rec = EpisodeRecorder(tmp_path, {}, hold=1)
    episode(rec, last, [2], True)
    episode(rec, first, [3], False)
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    for task, counts in ((TASK_D, "0 failures, 1 successes"), (TASK_A, "1 failures, 0 successes")):
        assert f"not judged {counts}" in cell(r.stdout, "By base task", "disagreement, unseen task", task)


def test_a_log_of_another_suite_gets_no_alarm_and_says_so(tmp_path):
    rec = EpisodeRecorder(tmp_path, {}, hold=1)
    for i in range(2):
        rec.start({"suite": "libero_goal", "task_index": i, "task_name": "open_the_drawer"}, False, np.zeros(4))
        rec.add_chunk(np.zeros((2, 4, 7)), np.ones(6))
        rec.add_step(np.zeros(7), np.zeros(4), i == 0)
        rec.finish()
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "No held-out alarm: D-10 is defined over LIBERO-10's base tasks" in r.stdout
    assert "libero_goal" in r.stdout and "Pooled" not in r.stdout


# --- redqueen/language.py and redqueen/stats.py --------------------------------------------------------

def test_base_task_gives_exactly_ten_tasks_over_the_loop_pool():
    from redqueen.language import base_task

    tasks = [base_task(s.name) for s in POOL]
    assert len(POOL) == 665 and len(set(tasks)) == 10
    for part, task in ((A, TASK_A), (B, TASK_B), (C, TASK_C), (D, TASK_D)):
        assert {base_task(s.name) for s in POOL if part in s.name} == {task}
    assert {base_task(s.name) for s in POOL if s.family == LANGUAGE and A in s.name} == {TASK_A}


@pytest.mark.parametrize("name", ["", "Put The Mug_table_1", "put_the_mug_view_0_0", "put_the_mug 2",
                                  "Put_the_mug_language_1"])
def test_base_task_raises_on_a_name_it_cannot_convert(name):
    from redqueen.language import base_task

    with pytest.raises(ValueError, match="base"):
        base_task(name)


def test_task_bootstrap_resamples_whole_tasks():
    from redqueen.stats import task_bootstrap_ci

    # One task always alarms, the other never: whole-task draws reach 0 and 1; episode draws would not.
    assert task_bootstrap_ci(np.array([10, 0]), np.array([10, 10])) == (0.0, 1.0, 0)
    assert task_bootstrap_ci(np.array([1, 1, 1]), np.array([2, 2, 2])) == (0.5, 0.5, 0)


def test_task_bootstrap_counts_draws_without_the_class():
    from redqueen.stats import task_bootstrap_ci

    # Tasks 1/2, 0/2 and one without the class. Given a non-empty draw the rate is 0.5 with probability 7/26.
    lo, hi, empty = task_bootstrap_ci(np.array([1, 0, 0]), np.array([2, 2, 0]))
    assert (lo, hi) == (0.0, 0.5)
    assert 300 < empty < 450  # 10000 / 27 = 370
    assert (lo, hi, empty) == task_bootstrap_ci(np.array([1, 0, 0]), np.array([2, 2, 0]))
    # Every defined draw gives 0.5. Read as a rate of 0, the 3.7% of empty draws would pull the low end to 0.
    assert task_bootstrap_ci(np.array([1, 1, 0]), np.array([2, 2, 0]))[:2] == (0.5, 0.5)


def test_task_bootstrap_needs_two_tasks_with_the_class():
    from redqueen.stats import task_bootstrap_ci

    lo, hi, empty = task_bootstrap_ci(np.array([3, 0]), np.array([4, 0]))
    assert np.isnan(lo) and np.isnan(hi) and 2300 < empty < 2700  # 10000 / 4
    lo, hi, empty = task_bootstrap_ci(np.array([0]), np.array([0]))
    assert np.isnan(lo) and empty == 10000
