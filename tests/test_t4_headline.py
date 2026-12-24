"""PLAN T4/4.3, D-11: analyze_monitor.py's headline, baselines and verdict.

The headline is the AUROC at matched elapsed time within perturbation family x base task, averaged over these
strata by their success-failure pairs. Expected values are counted by hand or enumerated here. Logs are written
by the real EpisodeRecorder on real loop-pool scenarios, with the helpers of test_t4_alarm.py: a policy call of
level v has disagreement v*v, and inconsistency and feature drift are 0.
"""
import contextlib
import io
import itertools
import re
import runpy
import sys
from collections import Counter

import numpy as np
import pytest

from redqueen.monitor import values_at
from redqueen.recorder import EpisodeRecorder
from redqueen.scores import action_norm
from redqueen.stats import (auroc, average_precision, stratified_auroc, stratified_permutation_p,
                            stratum_counts, task_bootstrap_ci)
from test_t4_alarm import (A, B, C, LAYOUT, ROBOT, SCRIPT, TASK_A, TASK_C, picker, run_script)

SCRIPT_NS = runpy.run_path(str(SCRIPT), run_name="not_main")
ALPHA = 0.05 / 3
THREE = ("disagreement", "inconsistency", "feature_drift")

# --- the library functions ------------------------------------------------------------------------------


def test_average_precision_by_hand_with_ties():
    # Failures are the positives. 0.9: 1 of 1 -> recall 1/2 at precision 1. The two 0.8s enter together:
    # recall 1 at precision 2/3. AP = 0.5 * 1 + 0.5 * 2/3.
    assert average_precision([0.8, 0.9, 0.1, 0.8], [False, True, False, True]) == pytest.approx(5 / 6)
    assert average_precision([0.8, 0.9, 0.1, 0.8], [True, True, False, False]) == pytest.approx(5 / 6)
    # All tied: the failure rate, which is what a random score gets.
    assert average_precision([7, 7, 7, 7, 7], [True, False, False, True, False]) == pytest.approx(0.4)
    for labels in ([True, True], [False, False], []):
        assert np.isnan(average_precision(np.zeros(len(labels)), labels))


def test_action_norm_is_the_l2_norm_of_each_steps_action():
    actions = np.array([[3, 4, 0, 0, 0, 0, 0], [0, 0, 0, 2, 3, 6, 0], [0, 0, 0, 0, 0, 0, -1]], np.float32)
    assert action_norm(actions).tolist() == [5.0, 7.0, 1.0]


def test_the_score_at_step_t_includes_step_t_and_nothing_later():
    alive, values = values_at([np.array([1, 2, 9, 30.]), np.array([5, 4.]), np.array([7, 1, 2.])], 2)
    assert alive.tolist() == [True, False, True] and values.tolist() == [9.0, 7.0]


def test_stratified_auroc_by_hand():
    # x: failures 3 and 5 against successes 1 and 4: 3 of 4 pairs. y: a tie, half of 1 pair. z: only failures.
    scores = [3, 5, 1, 4, 2, 2, 100, 101]
    failed = [True, True, False, False, True, False, True, True]
    strata = np.array(["x", "x", "x", "x", "y", "y", "z", "z"])
    assert stratum_counts(scores, failed, strata) == {"x": (3.0, 4), "y": (0.5, 1)}
    assert stratified_auroc(scores, failed, strata) == pytest.approx(3.5 / 5)
    assert np.isnan(stratified_auroc(scores[6:], failed[6:], strata[6:]))


@pytest.mark.parametrize("known", ["family", "task"])
def test_a_score_that_only_knows_the_group_is_high_pooled_and_exactly_half_within_it(known):
    # Group g holds 20 episodes of which 4, 10 or 16 fail; the score is the group's number.
    group = np.repeat([0, 1, 2], 20)
    failed = np.concatenate([np.arange(20) < k for k in (4, 10, 16)])
    other = np.tile([0, 1], 30)
    cells = np.array([f"{g} | {o}" for g, o in zip(group, other, strict=True)])
    family = group if known == "family" else other
    task = group if known == "task" else other
    assert auroc(group, failed) > 0.75
    assert stratified_auroc(group, failed, cells) == 0.5
    assert stratified_permutation_p(group[None], failed, cells, n_perm=200)[0] == 1.0
    assert stratified_auroc(group, failed, group) == 0.5
    assert len(np.unique(family)) * len(np.unique(task)) == 6  # both groupings are crossed in `cells`


def exact_p(scores, failed, strata):
    """Every relabelling that keeps each stratum's number of failures, counted one by one."""
    groups = [np.flatnonzero(strata == k) for k in np.unique(strata)]

    def concordant(fails, g):
        return sum((scores[f] > scores[s]) + 0.5 * (scores[f] == scores[s]) for f in fails for s in g
                   if s not in fails)

    choices = [list(itertools.combinations(g, int(failed[g].sum()))) for g in groups]
    pairs = sum(len(c[0]) * (len(g) - len(c[0])) for c, g in zip(choices, groups, strict=True))
    seen = sum(concordant(tuple(g[failed[g]]), g) for g in groups)
    values = [sum(concordant(f, g) for f, g in zip(pick, groups, strict=True)) for pick in itertools.product(*choices)]
    return float(np.mean([abs(v - pairs / 2) >= abs(seen - pairs / 2) - 1e-9 for v in values]))


def test_permutation_p_matches_full_enumeration():
    # Two strata on different scales (a shuffle across them would give another p), with ties, and two scores
    # judged at once. 35 * 10 = 350 relabellings.
    strata = np.array(["a"] * 7 + ["b"] * 5)
    failed = np.array([1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0], bool)
    scores = np.array([[9, 7, 4, 6, 4, 2, 1, 130, 120, 120, 110, 100],
                       [2, 2, 5, 1, 6, 6, 7, 300, 100, 200, 300, 400]], float)
    p = stratified_permutation_p(scores, failed, strata, n_perm=20000)
    want = [exact_p(s, failed, strata) for s in scores]
    assert 0.02 < want[0] < 0.5 and 0.02 < want[1] < 0.5  # neither is degenerate
    assert p == pytest.approx(want, abs=0.01)
    assert stratified_permutation_p(scores, failed, strata, n_perm=20000).tolist() == p.tolist()


def test_permutation_p_counts_the_observed_labelling_once():
    # 10 failures above 10 successes: 2 of 184756 labellings are as extreme, so 99 shuffles hit none.
    failed = np.arange(20) >= 10
    p = stratified_permutation_p(np.arange(20.0)[None], failed, np.zeros(20), n_perm=99)
    assert p.tolist() == [1 / 100]
    assert np.isnan(stratified_permutation_p(np.arange(4.0)[None], [True, True, False, False],
                                             np.array([0, 0, 1, 1]), n_perm=9)[0])


# --- the rules ------------------------------------------------------------------------------------------


def matched(success_lengths, failure_lengths=()):
    lengths = np.array([*success_lengths, *failure_lengths])
    return SCRIPT_NS["matched_time"](lengths, np.arange(len(lengths)) >= len(success_lengths))


def test_matched_time_is_the_latest_step_with_nine_tenths_of_the_successes_running():
    # "Running at t" is longer than t: a success of 151 steps runs at 150, one of 150 steps does not.
    assert matched([151] * 9 + [40]) == 150
    assert matched([151] * 8 + [40] * 2) is None
    assert matched([151] * 10 + [150]) == 150 and matched([150] * 10) == 100
    assert matched([151] * 9 + [150] * 2) == 100  # 9 of 11 is 82%
    assert matched([521] * 3) == 300
    assert matched([51, 51], [520] * 19) == 50  # failures do not count, though 19 of 21 episodes run at 300
    assert matched([50]) is None and matched([], [520] * 3) is None


def test_the_pipeline_and_too_few_gates_and_their_boundaries():
    gate = SCRIPT_NS["gate"]
    assert gate(597, 60, 6) is None
    assert gate(596, 200, 10).startswith("pipeline check, not a verdict: 596 valid episodes, fewer than 597")
    assert gate(16, 0, 0).startswith("pipeline check, not a verdict")  # the first case that applies decides
    assert gate(597, 59, 10).startswith("too few to judge: 59 successes in 10 base tasks")
    assert gate(663, 200, 5).startswith("too few to judge: 200 successes in 5 base tasks")


@pytest.mark.parametrize("value, p, words", [
    (0.612, np.nextafter(ALPHA, 0), "predicts failure beyond elapsed time, perturbation family and task"),
    (0.612, ALPHA, "inconclusive"),
    (0.388, np.nextafter(ALPHA, 0), "REVERSED"),
    (0.388, 0.2, "inconclusive"),
    (0.5, 0.001, "inconclusive"),
    (np.nan, np.nan, "no verdict: no stratum holds both outcomes"),
])
def test_one_scores_verdict(value, p, words):
    line = SCRIPT_NS["score_verdict"]("disagreement", value, p, (0.45, 0.66, 0), 8, 10)
    assert line.startswith("disagreement: ") and words in line
    for other in ("predicts failure", "REVERSED", "inconclusive", "no verdict"):
        assert (other in line) == (other in words)
    if "predicts" in words:  # the number of contributing tasks in the same sentence
        assert "on the tasks the policy sometimes solves (8 of 10 base tasks contribute)" in line
        assert "0.612" in line and ". " not in line.split("sometimes solves")[0]
    if words == "inconclusive":
        assert "claim nothing" in line and "0.450..0.660" in line


# --- the script, on a hand-made log --------------------------------------------------------------------


def episode(rec, scen, level, success, steps=70):
    """One call of `level` at step 0 and actions of norm 1/level. A success gets a second, much larger call and
    action at step 60, after the matched time, which the score at step 50 must not see.
    """
    rec.start({"suite": scen.suite, "task_index": scen.registry_index, "task_name": scen.name},
              success_at_reset=False, state0=np.zeros(4))
    for t in range(steps):
        late = success and t >= 60
        if t == 0 or (success and t == 60):
            chunks = np.zeros((2, 100, 7))  # longer than the 60 steps between the two calls
            chunks[1:] = 200 if late else 2 * level
            rec.add_chunk(chunks, np.ones(6))
        rec.add_step(np.array([30, 40, 0, 0, 0, 0, 0] if late else [0.6 / level, 0.8 / level, 0, 0, 0, 0, 0]),
                     np.zeros(4), success and t == steps - 1)
    rec.finish()


def write(out_dir, episodes):
    rec = EpisodeRecorder(out_dir, {}, hold=1)
    pick = picker()
    for part, family, *rest in episodes:
        episode(rec, pick(part, family), *rest)


# (task, family, level, success[, steps]). Strata with both outcomes among the episodes longer than 50 steps:
# A/Layout failures 3, 5 vs successes 1, 4 (3 of 4 pairs), A/Robot 2 vs 2 (0.5 of 1), B/Layout 10 vs 20, 30, 5
# (1 of 3): 4.5 of 8. B/Robot and C/Layout hold failures only, so C has no pairs. The last failure ends at 40.
HAND = [(A, LAYOUT, 3, False), (A, LAYOUT, 5, False), (A, LAYOUT, 1, True), (A, LAYOUT, 4, True),
        (A, ROBOT, 2, False), (A, ROBOT, 2, True),
        (B, LAYOUT, 10, False), (B, LAYOUT, 20, True), (B, LAYOUT, 30, True), (B, LAYOUT, 5, True),
        (B, ROBOT, 7, False), (B, ROBOT, 8, False), (C, LAYOUT, 9, False), (A, LAYOUT, 100, False, 40)]


@pytest.fixture(scope="module")
def hand_log(tmp_path_factory):
    d = tmp_path_factory.mktemp("headline")
    write(d, HAND)
    r = run_script(d, "--at", "50", "100")
    assert r.returncode == 0, r.stderr
    return d, r.stdout


def table(stdout, title):
    """{first word: the other words} of the lines of the block that starts at the line `title...`."""
    lines = stdout.splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith(title))
    block = itertools.takewhile(str.strip, lines[i + 1:])
    return {line.split()[0]: line.split()[1:] for line in block}


def test_the_headline_on_a_hand_made_log(hand_log):
    out = hand_log[1]
    assert "Matched time: step 50 (6 of 6 valid successes still running, 100%)" in out
    assert "13 episodes (7 failed, 6 succeeded)" in out
    assert "Strata with both outcomes: 3 of 5, 8 pairs, from 2 of 3 base tasks" in out
    assert f"Tasks with no pairs (1): {TASK_C}\n" in out and f"no pairs (1): {TASK_A}" not in out
    assert "covers only tasks the policy sometimes solves" in out
    rows = table(out, "  score ")
    # headline, p, within family only: Layout 9.5 of 20 pairs, Robot 2.5 of 3.
    assert rows["disagreement"][0] == "0.562" and rows["disagreement"][2] == "0.522"
    assert rows["action_norm"][0] == "0.438" and rows["action_norm"][2] == "0.478"  # 1/level: reversed
    for name in ("inconsistency", "feature_drift", "timestep", "family"):
        assert rows[name][:2] == ["0.500", "1.00000"]
    # 48 relabellings of the three strata, 40 of them at least as far from 4 of 8 as 4.5 is.
    failed = np.array([not e[3] for e in HAND[:10]])
    strata = np.array(["x"] * 4 + ["y"] * 2 + ["z"] * 4)
    want = exact_p(np.array([e[2] for e in HAND[:10]], float), failed, strata)
    assert float(rows["disagreement"][1]) == pytest.approx(want, abs=0.01)
    assert "failure rate of the episode's family in this same log, which flatters it" in out
    # Whole tasks: A holds 3.5 of 5 pairs, B 1 of 3, C none. A draw of C alone (1 in 27) has no pair.
    assert rows["disagreement"][3] == "0.333..0.700" and 300 < int(rows["disagreement"][4].strip("()")) < 450


def test_each_family_and_each_step_are_printed(hand_log):
    out = hand_log[1]
    [layout] = [ln for ln in out.splitlines() if ln.startswith(f"    {LAYOUT} (")]
    [robot] = [ln for ln in out.splitlines() if ln.startswith(f"    {ROBOT} (")]
    assert layout.startswith(f"    {LAYOUT} (n=9: 4 failed, 5 succeeded): disagreement 0.475,")
    assert robot.startswith(f"    {ROBOT} (n=4: 3 failed, 1 succeeded): disagreement 0.833,")
    rows = table(out, "  Headline at each step")
    assert rows["step"] == ["50", "100", "150", "200", "300"]
    assert rows["pairs"] == ["8", "0", "0", "0", "0"]
    assert rows["disagreement"] == ["0.562", "--", "--", "--", "--"]


def test_auroc_and_auprc_tables_hold_the_baselines_and_the_failure_rate(hand_log):
    out = hand_log[1]
    roc = table(out, "score ")
    assert roc["family"][1] == "0.631"  # pooled at step 50 the family alone ranks failures higher
    assert roc["timestep"][1] == "0.500" and "action_norm" in roc
    prc = table(out, "AUPRC")
    assert prc["failure"] == ["rate", "0.571", "0.538", "--"]  # 8 of 14; 7 of 13 at step 50
    assert prc["inconsistency"] == ["0.571", "0.538", "--"]
    assert set(prc) >= {*THREE, "timestep", "family", "action_norm"}
    [rate] = [ln for ln in out.splitlines() if ln.startswith("Failure rate with n")]
    assert "naive 8/14 57% (" in rate and "t=50 7/13 54% (" in rate and "t=100 no estimate (n=0)" in rate


def test_the_verdict_of_a_small_log_is_a_pipeline_check(hand_log):
    out = hand_log[1]
    verdict = out[out.index("VERDICT"):]
    assert "pipeline check, not a verdict: 14 valid episodes, fewer than 597" in verdict
    assert not any(f"{name}:" in verdict for name in THREE)


def test_the_at_flag_does_not_choose_the_headline_step(hand_log):
    d, out = hand_log
    r = run_script(d)  # run_script itself passes --at 2 4
    assert r.returncode == 0, r.stderr
    assert r.stdout[r.stdout.index("Headline (D-11)"):] == out[out.index("Headline (D-11)"):]


@pytest.mark.parametrize("episodes, why", [
    ([(A, LAYOUT, 3, False), (A, ROBOT, 2, False), (B, LAYOUT, 1, False)], "no valid success"),
    ([(A, LAYOUT, 3, True), (A, ROBOT, 2, True), (B, LAYOUT, 1, True)], None),
    ([(A, LAYOUT, 3, False), (B, ROBOT, 2, True)], None),  # both outcomes, never in one stratum
    ([(A, LAYOUT, 3, False, 30), (A, LAYOUT, 2, True, 30)], "no step of 50, 100, 150, 200, 300"),
])
def test_a_proving_run_with_nothing_to_compare_goes_through(tmp_path, episodes, why):
    write(tmp_path, episodes)
    r = run_script(tmp_path, "--at", "50")
    assert r.returncode == 0, r.stderr
    assert "nan" not in r.stdout
    assert "pipeline check, not a verdict" in r.stdout[r.stdout.index("VERDICT"):]
    rows = table(r.stdout, "  score ")
    for name in THREE:
        assert rows[name][:3] == ["--", "--", "--"]
    if why:
        assert f"Matched time: none: {why}" in r.stdout
    else:
        assert "Matched time: step 50" in r.stdout and "0 pairs, from 0 of" in r.stdout


def test_a_log_without_a_valid_episode_stops(tmp_path):
    r = run_script(tmp_path)
    assert r.returncode != 0 and "no valid episode under" in r.stderr and "VERDICT" not in r.stdout


def test_actions_that_are_not_finite_stop_the_analysis(tmp_path):
    rec = EpisodeRecorder(tmp_path, {}, hold=1)
    scen = picker()(A, LAYOUT)
    rec.start({"suite": "libero_10", "task_index": scen.registry_index, "task_name": scen.name},
              False, np.zeros(4))
    rec.add_chunk(np.zeros((2, 4, 7)), np.ones(6))
    rec.add_step(np.full(7, np.nan), np.zeros(4), False)
    rec.finish()
    r = run_script(tmp_path)
    assert r.returncode != 0 and "actions" in r.stderr and "not finite" in r.stderr and r.stdout == ""


# --- the verdict at the run's size, on episodes held in memory -----------------------------------------


def run_sized(n=663, n_ok=None, ok_tasks=8, ok_steps=160):
    """Episodes of 10 base tasks in 4 families, held in memory. The first `ok_tasks` tasks have successes (a
    third of their episodes, or `n_ok` in all). Disagreement is higher on failures, feature drift lower,
    inconsistency is the same everywhere.
    """
    tasks = np.array([f"task {i % 10}" for i in range(n)])
    families = np.array([f"family {(i // 10) % 4}" for i in range(n)])
    able = [i for i in range(n) if i % 10 < ok_tasks]
    ok = set(able[::3] if n_ok is None else able[:n_ok])
    failed = np.array([i not in ok for i in range(n)])
    noise = np.random.default_rng(1).normal(size=n)
    episodes = []
    for i in range(n):
        steps = 200 if failed[i] else ok_steps
        flat = np.ones(steps)
        series = {"disagreement": flat * (failed[i] + noise[i]), "inconsistency": flat,
                  "feature_drift": flat * (noise[i] - failed[i]), "action_norm": flat * noise[i],
                  "timestep": np.arange(1, steps + 1) / 520}
        episodes.append({"series": series})
    SCRIPT_NS["add_family_baseline"](episodes, failed, families)
    return episodes, failed, tasks, families


def verdict(*run):
    episodes, failed, tasks, families = run
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        head = SCRIPT_NS["print_headline"](episodes, failed, tasks, families)
        SCRIPT_NS["print_verdict"](failed, tasks, head)
    text = out.getvalue()
    return text[:text.index("VERDICT")], text[text.index("VERDICT"):].splitlines()[1:]


def test_each_score_gets_its_verdict_on_a_run_of_663_with_all_the_shuffles():
    before, lines = verdict(*run_sized())
    assert SCRIPT_NS["N_PERM"] == 20000 and "20000 shuffles, seed 0" in before
    assert "Matched time: step 150" in before
    assert "from 8 of 10 base tasks" in before and "Tasks with no pairs (2): task 8; task 9\n" in before
    assert [line.split(":")[0].strip() for line in lines] == list(THREE)  # no baseline gets a verdict
    assert "predicts failure" in lines[0] and "(8 of 10 base tasks contribute)" in lines[0]
    assert "inconclusive" in lines[1]
    assert "REVERSED" in lines[2] and "investigate" in lines[2]


@pytest.mark.parametrize("kwargs, words", [
    ({"n": 596}, "pipeline check, not a verdict: 596 valid"),
    ({"n_ok": 59}, "too few to judge: 59 successes in 8 base tasks"),
    ({"ok_tasks": 5}, "successes in 5 base tasks"),
    # 663 = 66 tens and 3: 531 episodes are in the first 8 tasks, and every third of them is a success.
    ({"ok_steps": 50},
     "no verdict: no step of 50, 100, 150, 200, 300 has at least 90% of the 177 valid successes"),
])
def test_a_run_that_cannot_be_judged_gives_no_score_a_verdict(monkeypatch, kwargs, words):
    monkeypatch.setitem(SCRIPT_NS["print_headline"].__globals__, "N_PERM", 9)
    _, lines = verdict(*run_sized(**kwargs))
    assert len(lines) == 1 and words in lines[0]


def test_the_gates_count_every_success_and_the_verdict_counts_only_tasks_with_pairs(monkeypatch):
    """62 successes in 6 base tasks: judged, though 6 of them end before the matched time, and two of those tasks
    have no pair at it.
    """
    monkeypatch.setitem(SCRIPT_NS["print_headline"].__globals__, "N_PERM", 99)  # the smallest p, 0.01, is below ALPHA
    episodes, failed, tasks, families = run_sized(n_ok=62, ok_tasks=6)
    # Task 5 keeps only its 10 successes: no failure to pair them with.
    tasks[(tasks == "task 5") & failed] = "task 6"
    # Task 4 keeps 6 successes, all ending at step 100; its other 4 move to task 0.
    task4 = np.flatnonzero((tasks == "task 4") & ~failed)
    tasks[task4[6:]] = "task 0"
    for i in task4[:6]:
        episodes[i]["series"] = {name: s[:100] for name, s in episodes[i]["series"].items()}
    before, lines = verdict(episodes, failed, tasks, families)
    assert "Matched time: step 150 (56 of 62 valid successes still running, 90%)" in before
    assert "from 4 of 10 base tasks" in before
    assert "Tasks with no pairs (6): task 4; task 5; task 6; task 7; task 8; task 9\n" in before
    assert [line.split(":")[0].strip() for line in lines] == list(THREE)  # not "too few to judge"
    assert "predicts failure" in lines[0] and "(4 of 10 base tasks contribute)" in lines[0]


# --- every input of the verdict, on a run where each plausible neighbour of it reads differently ------------


def mixed_run():
    """597 valid episodes, 60 of them successes, in 6 of 10 base tasks: all three gates exactly at their edge.

    Task: successes, failures. 0 to 3: 11 each, and 16, 24, 40, 60 (all pairs: 4 tasks, 8 strata). 4: 6 successes
    that end at step 101, before the matched time, and 60 failures. 5: 10 successes, no failure. 6 to 8: 99
    failures. 9: 40 failures that end at step 40. At step 150 run 54 successes and 497 failures of 9 tasks.

    A score reads noise below 1 until step 120, then its value v, and 20000 - v from step 155, so only the
    running maximum through step 150 is v. v holds a level of the base task, which family-only and pooled AUROCs
    read and the headline does not, plus a shift for failures. Returns (episodes, failed, tasks, families, v).
    """
    cells = [(t, ok, fail) for t, (ok, fail) in enumerate(zip((11, 11, 11, 11), (16, 24, 40, 60), strict=True))]
    cells += [(4, 6, 60), (5, 10, 0), (6, 0, 99), (7, 0, 99), (8, 0, 99), (9, 0, 40)]
    task, family, failed, steps = [], [], [], []
    for t, n_ok, n_fail in cells:
        for is_failed, n in ((False, n_ok), (True, n_fail)):
            task += [t] * n
            family += [i % 2 for i in range(n)]
            failed += [is_failed] * n
            steps += [(40 if t == 9 else 200) if is_failed else (101 if t == 4 else 160)] * n
    task, failed = np.array(task), np.array(failed)
    level = 100 * np.array([0, 1, 2, 3, 4, 0, 5, 5, 5, 5])[task]
    rng = np.random.default_rng(4)
    # Harder tasks score lower, higher, lower; failures within a task score higher, lower, higher.
    shift = np.outer([0.58, -0.35, 0.52], failed)
    v = 1000 + np.outer([-1, 1, -1], level) + shift + rng.normal(size=(3, len(task)))
    other = np.random.default_rng(5)
    episodes = []
    for i, n in enumerate(steps):
        series = {"action_norm": np.full(n, other.normal()), "timestep": np.arange(1, n + 1) / 520}
        for name, value in zip(THREE, v[:, i], strict=True):
            s = other.random(n)
            s[120:], s[155:] = value, 20000 - value
            series[name] = s
        episodes.append({"row": {"suite": "libero_10", "success": not failed[i]}, "series": series})
    tasks = np.array([f"task {t}" for t in task])
    return episodes, failed, tasks, np.array([f"family {f}" for f in family]), v


def pairs_of(v, failed, member):
    """(concordant pairs, pairs) among the episodes of `member`, one comparison at a time."""
    fail, ok = v[member & failed], v[member & ~failed]
    return (fail[:, None] > ok).sum() + 0.5 * (fail[:, None] == ok).sum(), len(fail) * len(ok)


def null_p(v, failed, strata):
    """The exact two-sided p of the stratified AUROC, by counting the rank sums that each stratum's successes
    can take and adding the strata up. v holds no ties.
    """
    total, seen, pairs = np.ones(1), 0, 0
    for key in np.unique(strata):
        member = strata == key
        n, n_ok = int(member.sum()), int(np.sum(member & ~failed))
        if not 0 < n_ok < n:
            continue
        ranks = v[member].argsort().argsort() + 1
        ways = np.zeros((n_ok + 1, ranks.sum() + 1))
        ways[0, 0] = 1
        for r in ranks:
            ways[1:, r:] += ways[:-1, :-r].copy()
        # Concordant pairs: the successes' rank sum is as far below its largest value as they are many.
        top = n_ok * (2 * n - n_ok + 1) // 2
        total = np.convolve(total, (ways[n_ok] / ways[n_ok].sum())[:top + 1][::-1])
        seen += top - ranks[~failed[member]].sum()
        pairs += n_ok * (n - n_ok)
    return float(total[np.abs(np.arange(len(total)) - pairs / 2) >= abs(seen - pairs / 2)].sum())


def test_each_verdict_line_reports_its_own_score_and_its_own_counts(monkeypatch, capsys, tmp_path):
    episodes, failed, tasks, families, v = mixed_run()
    main = SCRIPT_NS["main"]
    monkeypatch.setitem(main.__globals__, "load_run", lambda root: (episodes, Counter({"bad": 70}), 70))
    monkeypatch.setitem(main.__globals__, "tasks_and_families", lambda eps: (tasks, families))
    monkeypatch.setattr(sys, "argv", ["analyze_monitor.py", str(tmp_path)])
    main()
    out = capsys.readouterr().out
    assert "597 valid episodes: 537 failed, 60 succeeded" in out
    assert "Matched time: step 150 (54 of 60 valid successes still running, 90%)" in out
    assert "from 4 of 10 base tasks" in out
    rows = table(out, "  score ")
    lines = out[out.index("VERDICT"):].splitlines()[1:]
    assert [line.split(":")[0].strip() for line in lines] == list(THREE)

    alive = np.array([len(e["series"]["timestep"]) > 150 for e in episodes])
    f, task, family = failed[alive], tasks[alive], families[alive]
    strata = np.array([f"{a} {b}" for a, b in zip(family, task, strict=True)])
    words = ("predicts failure", "unexpected, REVERSED", "inconclusive")
    for name, value, line, word in zip(THREE, v[:, alive], lines, words, strict=True):
        by_task = np.array([np.sum([pairs_of(value, f, strata == k) for k in np.unique(strata[task == t])], axis=0)
                            for t in np.unique(task)])
        headline = by_task[:, 0].sum() / by_task[:, 1].sum()
        hits, n = np.sum([pairs_of(value, f, family == k) for k in np.unique(family)], axis=0)
        assert (headline - 0.5) * (hits / n - 0.5) < 0  # family only lies on the other side of 0.5
        p = null_p(value, f, strata)
        printed = re.search(r"headline (\d\.\d{3}).*?p = (\d\.\d{5})", line)
        assert word in line and list(printed.groups()) == rows[name][:2]
        assert printed[1] == f"{headline:.3f}"
        assert float(printed[2]) == pytest.approx(p, abs=5 * np.sqrt(p * (1 - p) / 20000))
        low, high, _ = task_bootstrap_ci(by_task[:, 0], by_task[:, 1])
        assert rows[name][3] == f"{low:.3f}..{high:.3f}"
        if word == "inconclusive":
            assert ALPHA < p < 2 * ALPHA and f"tasks 95% {rows[name][3]}" in line  # one-sided p would pass
        if word == "predicts failure":
            assert "(4 of 10 base tasks contribute)" in line
