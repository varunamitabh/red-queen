"""T6/6.3: scripts/analyze_e0.py judges E0 by the rules fixed before the run (PLAN T6, D-13).

The logs here are hand-made rows with the fields EpisodeRecorder writes; one test builds them by running
run_eval.py itself with e0.sbatch's arguments, so the script and the job cannot drift apart. Nothing here claims
anything about LeRobot or LIBERO beyond what test_t6_originals states.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
import os
import runpy
import subprocess
import sys
import types
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from redqueen import lerobot_hooks
from redqueen.recorder import EpisodeRecorder
from redqueen.stats import suite_mean_task_ci
from test_t6_originals import EXPECTED, RUN_EVAL, registry, submit  # noqa: F401 - registry is a fixture

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "analyze_e0.py"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
# By hand from PLAN T6 and e0.sbatch: (replanning interval, start states per task), and the step limits of 6.1.
ARMS = {"P": (1, 10), "R": (10, 30)}
LIMIT = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
# B200 is the name E1's rows recorded (RESULTS, T4); the second is any other string.
B200, RTX = "NVIDIA B200", "NVIDIA RTX PRO 6000"
# oracle.check_validity's reasons other than a crash
SOLVED, NON_FINITE, OUT_OF_RANGE = ("solved before the policy acted", "non-finite simulator state",
                                    "simulator state out of range")


def load():
    spec = importlib.util.spec_from_file_location("analyze_e0_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SCRIPT.parent))  # what `python scripts/analyze_e0.py` does by itself
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(SCRIPT.parent))
    return mod


E0 = load()


def make_row(arm, suite, i, k, first=None, stable=None, reasons=(), episodes=None):
    """One row as run_eval and EpisodeRecorder write it. first/stable are step numbers or None."""
    every, n = ARMS[arm]
    name, instruction = EXPECTED[suite][i]
    steps = LIMIT[suite] if stable is None else stable + 1
    args = ("--policy.path=HuggingFaceVLA/smolvla_libero "
            f"--policy.n_action_steps={every} --env.type=libero_plus --env.task={suite} "
            f"--env.task_ids=[0,1,2,3,4,5,6,7,8,9] --eval.n_episodes={episodes or n} --seed=1000 "
            "--eval.use_async_envs=false --eval.batch_size=1")
    return {"run_tag": "e0", "k_samples": 4, "stable_steps": 10, "clean_language": True,
            "original_language": False, "original_tasks": True, "lerobot_args": args, "experiment": "E0",
            "eval_seed": 1000, "n_action_steps": every, "suite": suite, "task_index": i, "task_name": name,
            "instruction": instruction, "init_state_id": k, "file": f"episodes/{suite}_{i}_{k:05d}.npz",
            "steps": steps, "n_calls": math.ceil(steps / every), "success": stable is not None,
            "first_success_step": first, "stable_step": stable, "valid": not reasons,
            "invalid_reasons": list(reasons), "wall_s": 1.0, "gpu": B200}


def fails(arm, suite, i, k):
    return {}


def hits(per_suite):
    """An outcome: the first per_suite[s] episodes of suite s, spread evenly over its 10 tasks, touch success
    (never stably) in arm P and arm R alike. The first of them does so at step 0.
    """
    def outcome(arm, suite, i, k):
        want = per_suite[SUITES.index(suite)]
        return {"first": k} if k * 10 + i < want else {}
    return outcome


def make_run(root, outcome=fails, edit=None, episodes=None, skip=()):
    """$RQ_OUT/e0/<tag>/<arm>/<suite>/episodes.jsonl for both arms. edit(arm, suite, rows) changes a log."""
    for arm, (_, n) in ARMS.items():
        for suite in SUITES:
            if (arm, suite) in skip:
                continue
            rows = [make_row(arm, suite, i, k, episodes=episodes, **outcome(arm, suite, i, k))
                    for i in range(10) for k in range(episodes or n)]
            if edit:
                rows = edit(arm, suite, rows)
            folder = root / arm / suite
            folder.mkdir(parents=True)
            (folder / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def analyze(root, capsys):
    code = E0.main([str(root)])
    return code, capsys.readouterr().out


def lines_with(out, *parts):
    return [line for line in out.splitlines() if all(p in line for p in parts)]


# --- the verdict -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mean,rule", [
    (Fraction(773, 1000), 2), (Fraction(773, 1000) + Fraction(1, 10**20), 2),
    (Fraction(773, 1000) - Fraction(1, 10**20), 3), (Fraction(625, 1000), 3),
    (Fraction(625, 1000) + Fraction(1, 10**20), 3), (Fraction(625, 1000) - Fraction(1, 10**20), 4),
    (Fraction(1), 2), (Fraction(0), 4)])
def test_the_lines_are_inclusive_and_exact(mean, rule):
    assert E0.verdict_rule(mean) == rule


def test_a_mean_of_exactly_773_is_judged_exactly_although_floats_put_it_below():
    counts = [(817, 1000), (856, 1000), (821, 1000), (598, 1000)]
    assert sum(k / n for k, n in counts) / 4 < 0.773  # what a float implementation would compare
    assert E0.equal_weight_mean(counts) == Fraction(773, 1000)
    assert E0.verdict_rule(E0.equal_weight_mean(counts)) == 2


def test_the_mean_weighs_suites_equally_whatever_their_sizes():
    assert E0.equal_weight_mean([(1, 1), (0, 9), (0, 9), (0, 81)]) == Fraction(1, 4)
    assert E0.equal_weight_mean([(1, 1), (0, 0), (0, 9), (0, 81)]) is None  # a suite without an episode


RULE_TEXT = {2: "in line with the paper", 3: "no evidence of a fault", 4: "our setup is suspect"}


@pytest.mark.parametrize("per_suite,mean,rule", [
    ((78, 78, 77, 77), "77.50", 2), ((78, 77, 77, 77), "77.25", 3), ((63, 63, 62, 62), "62.50", 3),
    ((63, 63, 63, 62), "62.75", 3), ((63, 62, 62, 62), "62.25", 4)])
def test_the_verdict_from_the_logs_at_and_around_each_line(tmp_path, capsys, per_suite, mean, rule):
    code, out = analyze(make_run(tmp_path, hits(per_suite)), capsys)
    assert code == 0, out
    assert lines_with(out, "VERDICT", f"rule {rule}", f"{mean}%"), out
    for other, text in RULE_TEXT.items():
        assert (text in out) == (other == rule), (other, out)
    assert ("does not prove there is none" in out) == (rule == 3)


def test_only_first_frame_success_is_judged_and_stable_success_is_reported_apart(tmp_path, capsys):
    """Arm P: 310 touch success (step 0 for some, which is falsy), only 120 hold it. Judged on stable success this
    run would be suspect.
    """
    def outcome(arm, suite, i, k):
        if k * 10 + i >= (78 if SUITES.index(suite) < 2 else 77):
            return {}
        return {"first": k, "stable": k + 9} if k < 3 else {"first": k}

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0, out
    assert lines_with(out, "VERDICT", "rule 2", "77.50%"), out
    assert lines_with(out, "arm P", "libero_spatial", "first-frame: 78/100 = 78.0%", "stable: 30/100 = 30.0%")
    assert lines_with(out, "arm P first-frame", "77.50%")
    assert lines_with(out, "arm P stable", "30.00%")
    # arm R has the same outcomes over 30 starts: 78 of 300 touch success
    assert lines_with(out, "arm R", "libero_spatial", "first-frame: 78/300 = 26.0%", "stable: 30/300 = 10.0%")


def test_arm_r_does_not_move_the_verdict(tmp_path, capsys):
    def outcome(arm, suite, i, k):
        return {"first": 3} if arm == "R" else {}

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0 and lines_with(out, "VERDICT", "rule 4", "0.00%"), out


def test_invalid_episodes_are_judged_as_logged_and_the_mean_without_them_is_printed(tmp_path, capsys):
    """255 of 400 = 63.75% with everything (rule 3). 20 of Spatial's successes are invalid; without them
    (50/80, 65/100, 60/100, 60/100) the mean is 61.875%, which would be rule 4.
    """
    base = hits((70, 65, 60, 60))

    def outcome(arm, suite, i, k):
        got = base(arm, suite, i, k)
        if arm == "P" and suite == "libero_spatial" and k < 2:
            return {**got, "reasons": ["solved before the policy acted"]}
        return got

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0, out
    assert lines_with(out, "VERDICT", "rule 3", "63.75%"), out
    assert lines_with(out, "arm P", "20 of 400", "solved before the policy acted 20")
    assert lines_with(out, "arm R", "0 of 1200")
    assert lines_with(out, "arm P first-frame", "without invalid", "61.88%"), out
    assert lines_with(out, "arm P", "libero_spatial", "without invalid", "first-frame: 50/80 = 62.5%")
    assert not lines_with(out, "libero_object", "without invalid")  # no invalid episode there
    task = out.split("Per task")[1].split(f"libero_spatial 0  {EXPECTED['libero_spatial'][0][0]}\n")[1]
    assert "arm P without invalid, first-frame: 5/8 = 62.5%" in task.splitlines()[1], task[:400]  # k 2 to 6


def test_without_invalid_episodes_no_second_mean_is_printed(tmp_path, capsys):
    code, out = analyze(make_run(tmp_path, hits((50, 50, 50, 50))), capsys)
    assert code == 0 and "without invalid" not in out and "invalid included" not in out, out


@pytest.mark.parametrize("per_suite,named", [
    ((53, 71, 63, 23), []), ((52, 71, 63, 23), ["libero_spatial"]), ((53, 70, 62, 22),
     ["libero_object", "libero_goal", "libero_10"]),
    ((100, 100, 100, 22), ["libero_10"])])  # named under a rule 2 verdict as well
def test_a_suite_more_than_20_points_under_the_user_report_is_named(tmp_path, capsys, per_suite, named):
    code, out = analyze(make_run(tmp_path, hits(per_suite)), capsys)
    (line,) = lines_with(out, "more than 20 points under the user report")
    assert code == 0 and [s for s in SUITES if s in line] == named, line


def test_every_rate_that_holds_invalid_episodes_says_so_and_the_second_mean_has_its_interval(tmp_path, capsys):
    """By hand. Arm P: Spatial, Object and LIBERO-10 succeed from states 0 to 5 of every task, and their states 0 and
    1 are invalid; Goal has five tasks at 10/10 and five at 0/10, all valid. Arm R is all valid. Only Goal's drawn
    rate varies, Binomial(10, 0.5) / 10, 2.5% and 97.5% points 0.2 and 0.8.
    With everything: 60, 60, 50, 60, mean 57.5%, (1.8 + 0.2) / 4 = 50% to (1.8 + 0.8) / 4 = 65%.
    Without invalid: 4/8 in three suites, mean 50%, (1.5 + 0.2) / 4 = 42.5% to (1.5 + 0.8) / 4 = 57.5%.
    Spatial is 13 points under the user report's 73 with the invalid episodes (not named), 23 without them.
    """
    def outcome(arm, suite, i, k):
        if suite == "libero_goal":
            return {"first": 1} if i % 2 == 0 else {}
        got = {"first": 1} if k < 6 else {}
        return {**got, "reasons": ["solved before the policy acted"]} if arm == "P" and k < 2 else got

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0, out
    said = "all episodes, invalid included"

    (ours,) = lines_with(out, "ours, arm P first-frame")  # the published table holds the invalid episodes
    assert ours.split()[:5] == ["60.0", "60.0", "50.0", "60.0", "57.50%"] and said in ours, ours
    (other,) = lines_with(out, "ours, arm R first-frame")
    assert "invalid" not in other, other

    (under,) = lines_with(out, "more than 20 points under the user report")  # and so does this list
    assert [s for s in SUITES if s in under] == ["libero_object", "libero_goal"] and said in under, under

    assert lines_with(out, f"arm P libero_spatial, {said}, first-frame: 60/100 = 60.0%"), out
    assert lines_with(out, "arm P libero_spatial without invalid, first-frame: 40/80 = 50.0%"), out
    assert lines_with(out, "arm P libero_goal first-frame: 50/100 = 50.0%"), out  # nothing invalid there
    assert lines_with(out, "arm R libero_spatial first-frame: 60/300 = 20.0%"), out
    task = out.split("Per task")[1].split(f"libero_10 2  {EXPECTED['libero_10'][2][0]}\n")[1].splitlines()
    assert f"arm P, {said}, first-frame: 6/10" in task[0] and "arm P without invalid, first-frame: 4/8" in task[1]
    assert "arm R first-frame: 6/30" in task[2], task[:3]

    assert lines_with(out, "VERDICT", "rule 4", "57.50% (95% 50.00 to 65.00"), out
    assert lines_with(out, "arm P first-frame: 57.50% (95% 50.00 to 65.00)"), out
    assert lines_with(out, "arm P first-frame without invalid: 50.00% (95% 42.50 to 57.50)"), out
    means = out.split("Mean of the four suites")[1].split("Start states")[0].splitlines()
    at = means.index("  arm P stable without invalid: 0.00% (95% 0.00 to 0.00)")
    assert "zero width" in means[at + 1], means


def test_a_task_without_a_valid_episode_leaves_the_second_mean_without_an_interval(tmp_path, capsys):
    def outcome(arm, suite, i, k):
        if (arm, suite, i) == ("P", "libero_spatial", 3):
            return {"reasons": [NON_FINITE]}
        return {"first": 1} if k < 5 else {}

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0, out
    assert lines_with(out, "arm P first-frame without invalid: 50.00% (no interval: a task has no valid episode)"), out


def test_the_whole_verdict_block_is_arm_ps_when_arm_r_ran_differently(tmp_path, capsys):
    """By hand. Arm P: every task of Spatial and Object succeeds from states 0 to 6, of LIBERO-10 from 0 to 5, and
    Goal has five tasks at 10/10 and five at 0/10: (0.7 + 0.7 + 0.5 + 0.6) / 4 = 62.5%. Only Goal's drawn rate
    varies (0.2 to 0.8, as above), so the interval is (2.0 + 0.2) / 4 = 55% to (2.0 + 0.8) / 4 = 70%. Against 73,
    91, 83 and 43, Object and Goal are more than 20 points under. Arm R: Object and Goal always succeed, Spatial and
    LIBERO-10 never: 50% (rule 4), an interval without width, and Spatial and LIBERO-10 under.
    """
    def outcome(arm, suite, i, k):
        if arm == "R":
            return {"first": 1} if suite in ("libero_object", "libero_goal") else {}
        if suite == "libero_goal":
            return {"first": 1} if i % 2 == 0 else {}
        return {"first": 1} if k < (6 if suite == "libero_10" else 7) else {}

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0, out
    assert lines_with(out, "VERDICT", "rule 3", "62.50% (95% 55.00 to 70.00"), out
    assert lines_with(out, "crosses 62.5%", "not settled by this run"), out
    assert not lines_with(out, "crosses 77.3%"), out
    (under,) = lines_with(out, "more than 20 points under the user report")
    assert [s for s in SUITES if s in under] == ["libero_object", "libero_goal"], under
    assert "invalid included" not in out, out


# --- the interval ------------------------------------------------------------------------------------------------

def test_the_interval_resamples_within_each_suite(tmp_path):
    """Every task of a suite has that suite's rate, so no draw within a suite can move anything, although the
    suites differ a lot. Pooling the 40 tasks would give a wide interval.
    """
    n = np.full((4, 10), 10)
    k = np.repeat([[10], [5], [0], [5]], 10, axis=1)
    assert suite_mean_task_ci(k, n) == pytest.approx((0.5, 0.5), abs=1e-12)


def test_the_interval_resamples_whole_tasks_not_episodes():
    """One suite has five tasks at 10/10 and five at 0/10; its drawn rate is Binomial(10, 0.5) / 10, whose 2.5%
    and 97.5% points are 0.2 and 0.8. Resampling episodes would give about 0.4 to 0.6.
    """
    n = np.full((4, 10), 10)
    k = np.full((4, 10), 5)
    k[2] = [10, 0, 10, 0, 10, 0, 10, 0, 10, 0]
    low, high = suite_mean_task_ci(k, n)
    assert (low, high) == pytest.approx(((1.5 + 0.2) / 4, (1.5 + 0.8) / 4), abs=1e-12)
    assert suite_mean_task_ci(k, n) == (low, high)


def test_the_interval_is_a_95_percent_interval_not_a_90_percent_one():
    """Goal has two tasks at 10/10 and eight at 0/10; its drawn rate is Binomial(10, 0.2) / 10. P(0) = 0.107, so the
    low end is 0 at either level; P(<=4) = 0.967 and P(<=5) = 0.994, so the 97.5% point is 0.5 and the 95% point of a
    90% interval would be 0.4 (upper end 0.475).
    """
    n = np.full((4, 10), 10)
    k = np.full((4, 10), 5)
    k[2] = [10, 10, 0, 0, 0, 0, 0, 0, 0, 0]
    assert suite_mean_task_ci(k, n) == pytest.approx((1.5 / 4, (1.5 + 0.5) / 4), abs=1e-12)


def test_the_mean_without_invalid_episodes_pools_the_valid_ones_of_the_drawn_tasks(tmp_path, capsys):
    """By hand. Arm P: Goal's even tasks succeed from states 0 and 1 and their other 8 states are invalid; its odd
    tasks have 10 valid failures. Every task of the other suites is 5/10. Arm R is all failures.
    Without invalid, Goal is 10 of 60 and the mean (1.5 + 1/6) / 4 = 41.67%. A draw with x even tasks has the rate
    2x / (2x + 10 (10 - x)), x Binomial(10, 0.5) with 2.5% and 97.5% points 2 and 8: 4/84 and 16/36, so the interval
    is (1.5 + 1/21) / 4 = 38.69% to (1.5 + 4/9) / 4 = 48.61%. Averaging the drawn tasks' own rates, which have 2 and
    10 episodes, would give 42.50% to 57.50%.
    """
    def outcome(arm, suite, i, k):
        if arm == "R":
            return {}
        if suite != "libero_goal":
            return {"first": 1} if k < 5 else {}
        if i % 2:
            return {}
        return {"first": 1} if k < 2 else {"reasons": [NON_FINITE]}

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0, out
    assert lines_with(out, "arm P first-frame without invalid: 41.67% (95% 38.69 to 48.61)"), out
    assert lines_with(out, "arm P first-frame: 40.00% (95% 38.50 to 41.50)"), out


def test_the_interval_needs_episodes_in_every_task():
    n = np.full((4, 10), 10)
    n[1, 3] = 0
    with pytest.raises(ValueError, match="every task"):
        suite_mean_task_ci(np.zeros((4, 10)), n)


@pytest.mark.parametrize("low,high,crossed", [
    (0.60, 0.65, True), (0.60, 0.625, True), (0.625, 0.70, False), (0.63, 0.70, False), (0.55, 0.62, False),
    # an end that is the line itself, rounded a hair under it, is on the line
    (0.6249999999999999, 0.6249999999999999, False), (0.6249999999999999, 0.70, False),
    (0.60, 0.6249999999999999, True)])
def test_an_interval_crosses_a_line_when_it_holds_values_on_both_sides(low, high, crossed):
    assert E0.crosses(low, high, Fraction(625, 1000)) is crossed


def test_an_interval_across_a_line_says_the_verdict_is_not_settled(tmp_path, capsys):
    def outcome(arm, suite, i, k):  # tasks 0 to 7 always, tasks 8 and 9 never: 80% with a wide interval
        return {"first": 1} if i < 8 else {}

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0, out
    assert lines_with(out, "crosses 77.3%", "not settled by this run"), out
    assert not lines_with(out, "crosses 62.5%")
    assert lines_with(out, "10000 draws", "10 tasks of each suite", "seed 0"), out


def test_an_interval_on_one_side_of_the_lines_is_not_flagged_and_zero_width_is_warned(tmp_path, capsys):
    code, out = analyze(make_run(tmp_path, hits((100, 50, 50, 50))), capsys)  # exactly 62.5 in every draw
    assert code == 0 and "not settled" not in out, out
    assert lines_with(out, "arm P first-frame", "62.50%", "62.50 to 62.50")
    assert lines_with(out, "WARNING", "zero width")


# --- the four tasks, per-task rates and the published table -------------------------------------------------------

def test_the_affected_tasks_are_listed_apart_and_stay_in_the_mean(tmp_path, capsys):
    wins = {("libero_spatial", 5): 1, ("libero_10", 0): 2, ("libero_10", 1): 3, ("libero_10", 7): 4}

    def outcome(arm, suite, i, k):
        return {"first": 2} if k < wins.get((suite, i), 0) else {}

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0, out
    part = out.split("Start states that settle differently")[1].split("Arm P against arm R")[0]
    assert "stay in the judged mean" in part
    for (suite, i), k in wins.items():
        block = part.split(f"{suite} {i}  {EXPECTED[suite][i][0]}\n")[1].splitlines()[:2]
        assert f"arm P first-frame: {k}/10 = {10 * k}.0%" in block[0] and f"arm R first-frame: {k}/30" in block[1]
    assert part.count("arm P first-frame") == 4
    # 1 of Spatial's 100 and 9 of LIBERO-10's 100: the mean is (1 + 0 + 0 + 9) / 4
    assert lines_with(out, "VERDICT", "2.50%")
    per_task = out.split("Per task")[1]
    assert per_task.count("arm P first-frame") == 40 and per_task.count("arm R first-frame") == 40
    assert "arm P first-frame: 4/10" in per_task.split(f"libero_10 7  {EXPECTED['libero_10'][7][0]}\n")[1][:200]


def test_the_published_numbers_are_printed_beside_ours(tmp_path, capsys):
    code, out = analyze(make_run(tmp_path, hits((50, 50, 50, 50))), capsys)
    assert code == 0, out
    for row in (("SmolVLA paper", "90", "96", "92", "71", "87.3"), ("User report", "73", "91", "83", "43", "72.5"),
                ("2611.38676", "75.4", "92.8", "89.0", "70.6", "82.0"),
                ("2611.38676", "58.8", "69.0", "77.6", "46.8", "63.1")):
        assert lines_with(out, *row), row
    assert lines_with(out, "arm P first-frame", "50.0", "50.00%")


# --- arm P against arm R ------------------------------------------------------------------------------------------

def paired_outcome(arm, suite, i, k):
    """P succeeds from states 0 to 2; R from states 0 to 4 and from every state above 9."""
    return {"first": 4} if (k < 3 if arm == "P" else k < 5 or k >= 10) else {}


def test_pairs_are_matched_by_suite_task_and_start_state_not_by_position(tmp_path, capsys):
    def shuffle(arm, suite, rows):
        order = np.random.default_rng(len(suite)).permutation(len(rows))
        return [rows[j] for j in order]

    code, out = analyze(make_run(tmp_path, paired_outcome, edit=shuffle), capsys)
    assert code == 0, out
    part = out.split("Arm P against arm R")[1].split("Per task")[0]
    first = part.split("first-frame")[1].split("stable success")[0]
    assert "paired: both 120, arm R only 80, arm P only 0, neither 200" in first, first
    assert "exact McNemar p = 1.65e-24" in first
    assert "difference arm P - arm R: -20.0 points" in first
    assert "400 pairs" in part


def test_a_pair_with_an_invalid_side_is_dropped_and_counted(tmp_path, capsys):
    bad = {("P", "libero_spatial", 0, 0): SOLVED, ("R", "libero_spatial", 1, 4): NON_FINITE,
           ("R", "libero_spatial", 2, 15): OUT_OF_RANGE}  # state 15 is in no pair

    def outcome(arm, suite, i, k):
        got = paired_outcome(arm, suite, i, k)
        reason = bad.get((arm, suite, i, k))
        return {**got, "reasons": [reason]} if reason else got

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0, out
    part = out.split("Arm P against arm R")[1].split("Per task")[0]
    assert lines_with(part, "398 pairs", "2 dropped", f"arm P {SOLVED} 1", f"arm R {NON_FINITE} 1"), part
    assert OUT_OF_RANGE not in part
    assert "paired: both 119, arm R only 79, arm P only 0, neither 200" in part


def test_no_valid_pair_is_said_and_not_computed(tmp_path, capsys):
    def outcome(arm, suite, i, k):
        return {"reasons": [NON_FINITE]} if arm == "P" else {}

    code, out = analyze(make_run(tmp_path, outcome), capsys)
    assert code == 0 and lines_with(out, "0 pairs", "400 dropped") and "McNemar p =" not in out, out
    assert lines_with(out, "arm P first-frame without invalid: n/a (a suite has no valid episode)"), out
    assert lines_with(out, "arm P libero_spatial, all episodes, invalid included, first-frame: 0/100"), out


# --- rule 1: no verdict ------------------------------------------------------------------------------------------

def assert_no_verdict(root, capsys, *named):
    code, out = analyze(root, capsys)
    assert code != 0 and "NO VERDICT (rule 1" in out, out
    assert "VERDICT, rule" not in out and "%" not in out, out  # not one rate of a run that is not whole
    for text in named:
        assert text in out, (text, out)
    return out


def one_log(arm, suite, change):
    def edit(a, s, rows):
        return change(rows) if (a, s) == (arm, suite) else rows
    return edit


def test_a_missing_episode_stops_the_verdict_and_is_named(tmp_path, capsys):
    edit = one_log("P", "libero_goal", lambda rows: [r for r in rows if (r["task_index"], r["init_state_id"])
                                                     != (3, 7)])
    assert_no_verdict(make_run(tmp_path, edit=edit), capsys, "P/libero_goal", "missing 1", "task 3 state 7")


def test_a_repeated_start_state_stops_the_verdict_although_the_count_is_right(tmp_path, capsys):
    def change(rows):
        rows[37] = dict(rows[36])  # task 3: state 6 twice, state 7 never
        return rows

    assert_no_verdict(make_run(tmp_path, edit=one_log("P", "libero_10", change)), capsys, "P/libero_10",
                      "missing 1", "task 3 state 7", "extra 1", "task 3 state 6")


@pytest.mark.parametrize("arm,k", [("P", 4), ("P", 10), ("R", 30)])
def test_an_extra_episode_stops_the_verdict(tmp_path, capsys, arm, k):
    change = lambda rows: rows + [{**rows[0], "init_state_id": k}]  # noqa: E731
    assert_no_verdict(make_run(tmp_path, edit=one_log(arm, "libero_object", change)), capsys,
                      f"{arm}/libero_object", "extra 1", f"task 0 state {k}")


@pytest.mark.parametrize("skip", [[("P", "libero_10")], [("R", "libero_goal")], [("R", s) for s in SUITES]])
def test_a_missing_suite_or_arm_stops_the_verdict(tmp_path, capsys, skip):
    named = [f"{arm}/{suite}/episodes.jsonl is missing" for arm, suite in skip]
    assert_no_verdict(make_run(tmp_path, skip=skip), capsys, *named)


def recorded_crash(tmp_path, row, every, steps):
    """The row EpisodeRecorder writes when LiberoEnv.step raises after `steps` steps: the hooks call
    finish(crashed=<exception name>) with the chunk of the step that raised already added.
    """
    measured = ("file", "steps", "n_calls", "success", "first_success_step", "stable_step", "valid",
                "invalid_reasons", "wall_s")
    rec = EpisodeRecorder(tmp_path / "rec", {}, hold=row["stable_steps"])
    rec.start({key: value for key, value in row.items() if key not in measured}, False, np.zeros(3))
    for step in range(steps + 1):
        if step % every == 0:
            rec.add_chunk(np.zeros((4, 50, 7)), np.ones(2))
        if step < steps:
            rec.add_step(np.zeros(7), np.zeros(3), False)
    return rec.finish(crashed="MujocoException")


@pytest.mark.parametrize("arm,suite,i,k,steps,calls", [
    ("P", "libero_spatial", 3, 7, 5, 6), ("P", "libero_goal", 0, 0, 0, 1), ("R", "libero_10", 4, 15, 25, 3),
    ("R", "libero_object", 9, 29, 10, 2)])
def test_a_crashed_episode_stops_the_verdict_in_either_arm(tmp_path, capsys, arm, suite, i, k, steps, calls):
    """The log is whole (the crash took no other episode with it), so the crash is the only problem. It is named as a
    crash, not as a short episode or a wrong number of calls.
    """
    def change(rows):
        at = next(j for j, r in enumerate(rows) if (r["task_index"], r["init_state_id"]) == (i, k))
        crashed = recorded_crash(tmp_path, rows[at], ARMS[arm][0], steps)
        assert (crashed["steps"], crashed["n_calls"], crashed["valid"]) == (steps, calls, False)
        assert crashed["invalid_reasons"] == ["crashed: MujocoException"]
        return rows[:at] + [crashed] + rows[at + 1:]

    root = make_run(tmp_path / "run", edit=one_log(arm, suite, change))
    out = assert_no_verdict(root, capsys, f"{arm}/{suite}: 1 episode(s) crashed", f"task {i} state {k}",
                            "crashed: MujocoException")
    assert "rows are wrong" not in out and ": missing" not in out, out


def test_every_crash_is_counted_whatever_else_is_wrong_with_its_row(tmp_path, capsys):
    """Six crashed rows, one of which was also solved before the policy acted: the count and the first five."""
    def outcome(arm, suite, i, k):
        if (arm, suite) == ("R", "libero_goal") and k == 12 and i < 6:
            return {"reasons": ["crashed: EGLError", SOLVED] if i == 0 else ["crashed: EGLError"]}
        return {}

    assert_no_verdict(make_run(tmp_path, outcome), capsys, "R/libero_goal: 6 episode(s) crashed", "task 0 state 12",
                      "task 4 state 12", "and 1 more", "crashed: EGLError")


@pytest.mark.parametrize("reason,steps", [(SOLVED, 280), (NON_FINITE, 21), (OUT_OF_RANGE, 280)])
def test_an_episode_invalid_for_another_reason_is_still_judged(tmp_path, capsys, reason, steps):
    """250 of 400 = 62.50% (rule 3) with the invalid success; without it 62/99 in Spatial and rule 4. The row of the
    short case ended before the limit without stable success, which stops the verdict only for a valid episode.
    """
    def edit(arm, suite, rows):
        if (arm, suite) == ("P", "libero_spatial"):
            assert (rows[0]["first_success_step"], rows[0]["success"]) == (0, False)
            rows[0] = {**rows[0], "valid": False, "invalid_reasons": [reason], "steps": steps, "n_calls": steps}
        return rows

    code, out = analyze(make_run(tmp_path, hits((63, 63, 62, 62)), edit=edit), capsys)
    assert code == 0, out
    assert lines_with(out, "VERDICT", "rule 3", "62.50%"), out
    assert lines_with(out, "arm P", "1 of 400", f"{reason} 1"), out


def test_a_trial_directory_never_gives_a_verdict(tmp_path, capsys):
    assert_no_verdict(make_run(tmp_path, hits((2, 2, 2, 2)), episodes=2), capsys, "P/libero_spatial: missing 80",
                      "R/libero_10: missing 280", "--eval.n_episodes=2")


def test_an_empty_log_is_a_suite_without_episodes(tmp_path, capsys):
    edit = one_log("P", "libero_object", lambda rows: [])
    assert_no_verdict(make_run(tmp_path, edit=edit), capsys, "P/libero_object: missing 100")


def test_the_script_exits_with_the_status_of_its_verdict(tmp_path):
    """Run as the user runs it, so that what it imports from scripts/ is found too."""
    done = subprocess.run([sys.executable, str(SCRIPT), str(make_run(tmp_path, episodes=2))], cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert done.returncode == 1 and "NO VERDICT" in done.stdout, done.stderr


def test_arm_r_run_with_arm_ps_ten_starts_is_not_whole(tmp_path, capsys):
    change = lambda rows: [r for r in rows if r["init_state_id"] < 10]  # noqa: E731
    assert_no_verdict(make_run(tmp_path, edit=one_log("R", "libero_spatial", change)), capsys,
                      "R/libero_spatial: missing 200")


def setting(**values):
    """Changes one row of the log, so a check that reads only the first row misses it."""
    return lambda rows: rows[:41] + [{**rows[41], **values}] + rows[42:]


def args_of(row, old, new):
    return row["lerobot_args"].replace(old, new)


@pytest.mark.parametrize("change,named", [
    (setting(n_action_steps=10), "n_action_steps"), (setting(k_samples=1), "k_samples"),
    (setting(eval_seed=1), "eval_seed"), (setting(clean_language=False), "clean_language"),
    (setting(original_language=True), "original_language"), (setting(stable_steps=5), "stable_steps"),
    (setting(experiment="E1"), "experiment"), (setting(original_tasks=False), "original_tasks"),
    (setting(n_calls=28), "asked every 1 steps"), (setting(steps=279, n_calls=279), "limit of 280"),
    # ended on the first success frame, without holding it: what made stable success unreachable before
    (setting(first_success_step=20, steps=21, n_calls=21), "before the limit of 280"),
    (setting(steps=281, n_calls=281), "limit of 280"), (setting(success=True), "first_success_step"),
    (setting(valid=False), "invalid_reasons"), (setting(suite="libero_10"), "libero_10"),
    (setting(task_name="pick_up_the_book"), "pick_up_the_book"),
    (setting(instruction="pick up the black bowl table 1"), "table 1"),
    (setting(task_index=1958), "1958")])
def test_one_row_that_ran_another_protocol_stops_the_verdict(tmp_path, capsys, change, named):
    assert_no_verdict(make_run(tmp_path, edit=one_log("P", "libero_spatial", change)), capsys, "P/libero_spatial",
                      named)


@pytest.mark.parametrize("old,new", [
    ("smolvla_libero", "smolvla_base"), ("--seed=1000", "--seed=1"), ("n_action_steps=1 ", "n_action_steps=10 "),
    ("--eval.batch_size=1", "--eval.batch_size=1 --env.episode_length=900"), ("--env.type=libero_plus ", "")])
def test_other_lerobot_arguments_than_the_jobs_stop_the_verdict(tmp_path, capsys, old, new):
    def change(rows):
        return rows[:41] + [{**rows[41], "lerobot_args": args_of(rows[41], old, new)}] + rows[42:]

    assert_no_verdict(make_run(tmp_path, edit=one_log("P", "libero_spatial", change)), capsys, "P/libero_spatial",
                      "lerobot_args")


@pytest.mark.parametrize("field", ["original_tasks", "first_success_step", "init_state_id", "n_action_steps"])
def test_a_row_without_a_field_that_is_judged_stops_the_verdict(tmp_path, capsys, field):
    def change(rows):
        del rows[41][field]
        return rows

    assert_no_verdict(make_run(tmp_path, edit=one_log("R", "libero_goal", change)), capsys, "R/libero_goal", field)


def test_a_truncated_row_stops_the_verdict_and_is_named(tmp_path, capsys):
    root = make_run(tmp_path)
    log = root / "R" / "libero_10" / "episodes.jsonl"
    log.write_text(log.read_text()[:-40])
    assert_no_verdict(root, capsys, "R/libero_10/episodes.jsonl line 300")


def test_the_lerobot_variants_are_refused(tmp_path, capsys):
    """A variants log in place of an original-tasks log: no original_tasks, indices of the registry."""
    change = lambda rows: [{**r, "original_tasks": False, "task_index": 1958} for r in rows]  # noqa: E731
    assert_no_verdict(make_run(tmp_path, edit=one_log("P", "libero_10", change)), capsys, "P/libero_10",
                      "100 of 100 rows are not original-tasks rows")


def test_a_log_outside_the_eight_directories_is_named_and_not_read(tmp_path, capsys):
    root = make_run(tmp_path, hits((50, 50, 50, 50)))
    old = root / "P" / "libero_goal.failed"
    old.mkdir()
    (old / "episodes.jsonl").write_text("not read\n")
    code, out = analyze(root, capsys)
    assert code == 0 and lines_with(out, "not read", "P/libero_goal.failed/episodes.jsonl"), out


def test_a_directory_that_does_not_exist_is_named(tmp_path):
    with pytest.raises(SystemExit, match="nowhere"):
        E0.main([str(tmp_path / "nowhere")])


# --- the rows the job really writes ------------------------------------------------------------------------------

@pytest.mark.parametrize("task,arm,suite", [(2, "P", "libero_goal"), (7, "R", "libero_10")])
def test_the_rows_of_the_jobs_own_arguments_pass_every_check(tmp_path, monkeypatch, capsys, request, task, arm,
                                                             suite):
    """e0.sbatch's arguments, through run_eval.py itself and the recorder, in process: LIBERO is test_t6_originals'
    fake registry, and lerobot-eval and the hooks are stood in for by a loop that drives the recorder.
    """
    rc, argv, out = submit(tmp_path, task)
    assert rc == 0, out
    bench = request.getfixturevalue("registry")
    log_dir = tmp_path / "out" / "e0" / "e0" / arm / suite
    seen = {}

    def install(rec: EpisodeRecorder, k_samples):
        seen["rec"] = rec

    def lerobot_eval():
        args = dict(a.split("=", 1) for a in sys.argv[1:])
        rec, every = seen["rec"], int(args["--policy.n_action_steps"])
        for i, t in enumerate(bench.get_benchmark_dict()[args["--env.task"]]().tasks):
            for k in range(int(args["--eval.n_episodes"])):
                rec.start({"suite": suite, "task_index": i, "task_name": t.name, "instruction": t.language,
                           "init_state_id": k, "control_freq": 20.0, "gpu": "fake"}, False, np.zeros(3))
                for step in range(rec.hold + 1):
                    if step % every == 0:
                        rec.add_chunk(np.zeros((4, 50, 7)), np.ones(2))
                    if rec.add_step(np.zeros(7), np.zeros(3), step > 0):
                        break
                rec.finish()
        return 0

    point = types.SimpleNamespace(name="lerobot-eval", load=lambda: lerobot_eval)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [point])
    monkeypatch.setattr(lerobot_hooks, "install", install)
    monkeypatch.setattr(sys, "argv", argv[0].split())
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(RUN_EVAL), run_name="__main__")
    assert done.value.code == 0
    rows = [json.loads(line) for line in (log_dir / "episodes.jsonl").read_text().splitlines()]
    assert len(rows) == 10 * ARMS[arm][1]
    assert rows[0]["first_success_step"] == 1 and rows[0]["success"]
    assert E0.log_problems(rows, arm, suite, f"{arm}/{suite}") == []


# --- the GPU types (6.3b) ----------------------------------------------------------------------------------------

GPU_HEADER = "GPU type per arm and suite (the gpu field of each row):"
NO_GPU = ("  WARNING: no GPU recorded (the gpu field is missing or empty, or 'cpu', written when torch sees no CUDA "
          "device): ")
UNMATCHED = ". Those rows are not taken to be on the same type as any other."
ABSENT = object()


def set_gpus(changes):
    """An edit for make_run: changes[arm, suite] lists (number of rows, gpu) taken in order from the log's start."""
    def edit(arm, suite, rows):
        start = 0
        for number, gpu in changes.get((arm, suite), ()):
            for row in rows[start:start + number]:
                if gpu is ABSENT:
                    del row["gpu"]
                else:
                    row["gpu"] = gpu
            start += number
        return rows
    return edit


def gpu_block(out):
    lines = out.splitlines()
    start = lines.index(GPU_HEADER)
    return lines[start + 1:lines.index("", start)]


def per_log(other):
    """The eight per-log lines: every row on a B200, except where other[arm, suite] says otherwise."""
    return [f"  arm {arm} {suite}: " + other.get((arm, suite), f"{B200} ({10 * n} rows)")
            for arm, (_, n) in ARMS.items() for suite in SUITES]


def places(*left_out):
    return ", ".join(f"arm {arm} {suite}" for arm in ARMS for suite in SUITES if (arm, suite) not in left_out)


def test_one_gpu_type_is_named_per_arm_and_suite_without_a_warning(tmp_path, capsys):
    code, out = analyze(make_run(tmp_path), capsys)
    assert code == 0, out
    assert gpu_block(out) == per_log({})


def test_two_gpu_types_across_jobs_are_warned_about_with_what_ran_on_which(tmp_path, capsys):
    edit = set_gpus({("P", "libero_object"): [(100, RTX)], ("R", "libero_10"): [(300, RTX)]})
    code, out = analyze(make_run(tmp_path, edit=edit), capsys)
    assert code == 0, out
    assert gpu_block(out) == per_log({("P", "libero_object"): f"{RTX} (100 rows)",
                                      ("R", "libero_10"): f"{RTX} (300 rows)"}) + [
        "  WARNING: the run used 2 GPU types.",
        f"    {B200} ran: {places(('P', 'libero_object'), ('R', 'libero_10'))}",
        f"    {RTX} ran: arm P libero_object, arm R libero_10"]


def test_two_gpu_types_within_one_job_are_warned_about(tmp_path, capsys):
    """The other type is on the last 40 rows of one log, so reading a log's first row would miss it."""
    edit = set_gpus({("P", "libero_goal"): [(60, B200), (40, RTX)]})
    code, out = analyze(make_run(tmp_path, edit=edit), capsys)
    assert code == 0, out
    assert gpu_block(out) == per_log({("P", "libero_goal"): f"{B200} (60 rows), {RTX} (40 rows)"}) + [
        "  WARNING: the run used 2 GPU types.",
        f"    {B200} ran: {places()}",
        f"    {RTX} ran: arm P libero_goal"]


@pytest.mark.parametrize("value", [ABSENT, "", "cpu", None, 0], ids=["absent", "empty", "cpu", "null", "number"])
def test_a_row_without_a_gpu_is_flagged_and_does_not_stop_the_verdict(tmp_path, capsys, value):
    """One type besides: the rows without one are not a second type, and are not counted as the first."""
    edit = set_gpus({("P", "libero_spatial"): [(3, value)], ("R", "libero_goal"): [(7, value)]})
    code, out = analyze(make_run(tmp_path, edit=edit), capsys)
    assert code == 0, out
    assert lines_with(out, "VERDICT", "rule 4"), out
    assert gpu_block(out) == per_log({
        ("P", "libero_spatial"): f"{B200} (97 rows), not recorded (3 rows)",
        ("R", "libero_goal"): f"{B200} (293 rows), not recorded (7 rows)"}) + [
        NO_GPU + "arm P libero_spatial (3 rows), arm R libero_goal (7 rows)" + UNMATCHED]


def test_a_run_that_records_no_gpu_at_all_is_flagged_for_every_log(tmp_path, capsys):
    """Every row alike is not agreement: no type is named, and all eight logs are flagged."""
    edit = set_gpus({(arm, suite): [(300, "cpu")] for arm in ARMS for suite in SUITES})
    code, out = analyze(make_run(tmp_path, edit=edit), capsys)
    assert code == 0, out
    block = gpu_block(out)
    assert block[:8] == [f"  arm {arm} {suite}: not recorded ({10 * n} rows)"
                         for arm, (_, n) in ARMS.items() for suite in SUITES]
    assert block[8:] == [NO_GPU + ", ".join(f"arm {arm} {suite} ({10 * n} rows)"
                                            for arm, (_, n) in ARMS.items() for suite in SUITES) + UNMATCHED]


@pytest.mark.parametrize("edit", [
    set_gpus({("P", "libero_goal"): [(40, RTX)]}), set_gpus({("R", "libero_object"): [(300, RTX)]}),
    set_gpus({("P", "libero_10"): [(5, ABSENT)]})], ids=["within a job", "across jobs", "not recorded"])
def test_the_gpu_warning_changes_nothing_else(tmp_path, capsys, edit):
    """The whole report but the GPU block, verdict included, and the exit status, as with one type."""
    def rest(out):
        lines = out.splitlines()[1:]  # the first line names the directory
        start = lines.index(GPU_HEADER)
        return lines[:start] + lines[lines.index("", start):]

    outcome = hits((70, 65, 60, 60))
    code, out = analyze(make_run(tmp_path / "one", outcome), capsys)
    warned_code, warned = analyze(make_run(tmp_path / "warned", outcome, edit=edit), capsys)
    assert code == warned_code == 0
    assert "WARNING" in "\n".join(gpu_block(warned))
    assert lines_with(out, "VERDICT", "rule 3", "63.75%"), out
    assert rest(warned) == rest(out)


@pytest.mark.parametrize("available,recorded", [(False, None), (True, RTX)])
def test_what_the_hooks_write_without_a_gpu_is_not_read_as_a_type(monkeypatch, available, recorded):
    """Through lerobot_hooks itself, so the two cannot drift apart. The fake torch has only what it calls."""
    cuda = types.SimpleNamespace(is_available=lambda: available, get_device_name=lambda: RTX)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    assert E0.gpu_of({"gpu": lerobot_hooks._gpu_name()}) == recorded
