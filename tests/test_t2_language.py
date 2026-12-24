"""T2/2.2: the same Language Instructions scenarios, run with the reworded and with the original instruction.

What the fakes claim about the real stack, and where it comes from:
  registry      `libero.libero.benchmark.task_maps[suite][name]` is a namedtuple with a `language` field
                (the shipped rewrite has run on it since 2026-11, RESULTS). A Language variant's text comes from its BDDL file
                (LIBERO-plus 4976dc3, source read 2026-12-23); "bddl rewording <id>" stands in for it.
  instruction   LiberoEnv takes `task.language` as `task_description` and LeRobot passes it to the policy
                (LeRobot e581c1d, source read 2026-12-23). UNVERIFIED that the model's tokenizer then sees it:
                CLUSTER CHECK T2/2.3.
  index         position i of the suite in the registry is classification task id i+1 (checked on the cluster for
                id 1 only, see Scenario.registry_index).
  env, policy   `_fake_libero_env` (test_core) and `_make_policy` (test_t0_hooks_policy), with their own labels.
  lerobot-eval  one episode per id of --env.task_ids, in order. UNVERIFIED against LeRobot, as in T0 and T1.
The job tests replace `python` and `git` with shell functions; only the script's own shell logic is exercised.
"""
import collections
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from redqueen.recorder import EpisodeRecorder
from redqueen.scenarios import Scenario, load_scenarios
from redqueen.splits import load_split
from test_t0_search_checks import rows_of, run_search
from test_t1_hook_check import HOLD, PREDICATE, STUB_ENV, arm_calls, lines, one, split_args

ROOT = Path(__file__).resolve().parent.parent
CLASSIFICATION = ROOT / "configs" / "task_classification.json"
MANIFEST = ROOT / "configs" / "exam_manifest.json"
DRAW = ROOT / "scripts" / "language_ids.py"
COMPARE = ROOT / "scripts" / "compare_language.py"
CHECK = ROOT / "scripts" / "check_logs.py"
RUN_EVAL = ROOT / "scripts" / "hpc" / "run_eval.py"
JOB = ROOT / "scripts" / "hpc" / "language_check.sbatch"

# The ten LIBERO-10 base tasks and the instruction each should give, written by hand.
BASE_TEXT = {
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it":
        "turn on the stove and put the moka pot on it",
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it":
        "put the black bowl in the bottom drawer of the cabinet and close it",
    "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it":
        "put the yellow and white mug in the microwave and close it",
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove":
        "put both moka pots on the stove",
    "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket":
        "put both the alphabet soup and the cream cheese box in the basket",
    "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket":
        "put both the alphabet soup and the tomato sauce in the basket",
    "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket":
        "put both the cream cheese box and the butter in the basket",
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate":
        "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate":
        "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy":
        "pick up the book and place it in the back compartment of the caddy",
}
TAIL = "_view_0_0_100_0_0_initstate_0"

SCENARIOS = load_scenarios(CLASSIFICATION, ("libero_10",))[0]
NAME_AT = {s.registry_index: s.name for s in SCENARIOS}
POOL = [s for s in load_split("loop_pool", MANIFEST, CLASSIFICATION)
        if s.suite == "libero_10" and s.family == "Language Instructions"]


def base_of(name):
    return name.split("_language_")[0]


def ids_of(base):
    return sorted(s.registry_index for s in POOL if base_of(s.name) == base)


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem + "_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call(path, *argv):
    """A script's main() in this process; returns (stdout, the SystemExit message or "")."""
    out, error = io.StringIO(), ""
    with contextlib.redirect_stdout(out):
        try:
            assert load(path).main([str(a) for a in argv]) == 0
        except SystemExit as e:
            error = str(e)
    return out.getvalue(), error


def script(path, *argv):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, str(path), *map(str, argv)], cwd=ROOT, env=env,
                          capture_output=True, text=True)


# --- the instruction conversion ------------------------------------------------------------------

def test_base_instruction_of_real_names():
    from redqueen.language import base_instruction

    assert base_instruction(
        "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket_language_1" + TAIL
    ) == "put both the alphabet soup and the tomato sauce in the basket"
    for base, text in BASE_TEXT.items():
        assert base_instruction(f"{base}_language_12{TAIL}") == text
    # every Language variant T2 may draw converts to the text of its own base task
    assert len(POOL) == 186
    for s in POOL:
        assert base_instruction(s.name) == BASE_TEXT[base_of(s.name)], s.name


@pytest.mark.parametrize("name", [
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_table_1",   # not a Language variant
    "_language_3" + TAIL,                                        # nothing before the cut
    "KITCHEN_SCENE8_put_2_moka_pots_on_the_stove_language_3",   # digits survive the cleaning
    "SCENE_put_the_Mug_away_language_3",                        # capitals survive the cleaning
])
def test_a_name_that_cannot_be_converted_raises(name):
    from redqueen.language import base_instruction

    with pytest.raises(ValueError, match="base instruction"):
        base_instruction(name)


Task = collections.namedtuple("Task", "name language")
OTHER_NAMES = ["KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_table_1",
               "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_view_0_0_100_0_0_initstate_441",
               "pick_up_the_black_bowl_on_the_table_center_and_place_it_on_the_plate_tb_3"]
LANGUAGE_NAME = "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_language_7" + TAIL


def fake_registry(monkeypatch, names):
    bench = types.ModuleType("libero.libero.benchmark")
    bench.task_maps = {"libero_10": {n: Task(n, f"shipped {n}") for n in names}}
    inner, outer = types.ModuleType("libero.libero"), types.ModuleType("libero")
    inner.benchmark, outer.libero = bench, inner
    for name, module in (("libero", outer), ("libero.libero", inner), ("libero.libero.benchmark", bench)):
        monkeypatch.setitem(sys.modules, name, module)
    return bench.task_maps["libero_10"]


def texts(tasks):
    return {name: task.language for name, task in tasks.items()}


def test_the_flag_gives_language_variants_their_base_text_and_leaves_the_rest_alone(monkeypatch):
    from redqueen.language import rewrite_libero_tasks

    names = [*OTHER_NAMES, LANGUAGE_NAME]
    off = fake_registry(monkeypatch, names)
    assert rewrite_libero_tasks() == 3
    off = texts(off)
    on = fake_registry(monkeypatch, names)
    assert rewrite_libero_tasks(original_language=True) == 4
    on = texts(on)
    assert off[LANGUAGE_NAME] == f"shipped {LANGUAGE_NAME}"  # default: the reworded text stays
    assert on[LANGUAGE_NAME] == "put both moka pots on the stove"
    assert {n: on[n] for n in OTHER_NAMES} == {n: off[n] for n in OTHER_NAMES}
    assert off[OTHER_NAMES[0]] == "put both moka pots on the stove"


def test_the_flag_raises_when_the_registry_holds_no_language_variant(monkeypatch):
    from redqueen.language import rewrite_libero_tasks

    fake_registry(monkeypatch, OTHER_NAMES)
    with pytest.raises(RuntimeError, match="Language"):
        rewrite_libero_tasks(original_language=True)


# --- the draw ------------------------------------------------------------------------------------

def drawn(n, seed):
    r = script(DRAW, "--n", n, "--seed", seed)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("[") and r.stdout.endswith("]\n")
    return json.loads(r.stdout)


@pytest.mark.parametrize("n,per", [(10, 1), (60, 6)])
def test_the_draw_takes_the_same_number_of_loop_pool_language_variants_from_every_base_task(n, per):
    ids = drawn(n, 1)
    assert len(ids) == len(set(ids)) == n and ids == sorted(ids)
    assert set(ids) <= {s.registry_index for s in POOL}
    assert collections.Counter(base_of(NAME_AT[i]) for i in ids) == dict.fromkeys(BASE_TEXT, per)


def test_the_draw_depends_only_on_the_seed():
    assert drawn(60, 1) == drawn(60, 1)
    assert drawn(60, 1) != drawn(60, 2)


def test_the_two_defective_task_ids_are_real_pool_members_and_never_drawn():
    # PLAN names them by 1-based task id, so their registry indices are one lower.
    assert NAME_AT[1400].endswith("cream_cheese_box_in_the_basket_language_36" + TAIL)
    assert "right_plate_language_44" in NAME_AT[1291]
    assert {1400, 1291} <= {s.registry_index for s in POOL}
    draw = load(DRAW).draw
    pool = load_split("loop_pool", MANIFEST, CLASSIFICATION)
    for seed in range(40):
        ids = draw(pool, 70, seed)  # 7 per base task, all the smallest base task has
        assert len(ids) == 70 and not {1400, 1291} & set(ids)


def hand_pool(group0=(1400, 1401, 1402), group1=(1291, 1292, 1293), n_bases=10):
    """Task ids per base task: groups 0 and 1 hold a defective id between its two neighbours."""
    def scenario(task_id, base, suite="libero_10", family="Language Instructions"):
        return Scenario(suite, task_id, f"{base}_language_{task_id}{TAIL}", family, 1)

    bases = list(BASE_TEXT)[:n_bases]
    groups = [group0, group1] + [(10 * g, 10 * g + 1) for g in range(2, 10)]
    pool = [scenario(i, base) for base, ids in zip(bases, groups, strict=False) for i in ids]
    # neither of these may be drawn: another family, and another suite
    pool += [scenario(5000 + g, base, family="Light Conditions") for g, base in enumerate(bases)]
    pool += [scenario(6000 + g, base, suite="libero_goal") for g, base in enumerate(bases)]
    return pool


def test_the_draw_skips_the_defective_ids_other_families_and_other_suites():
    ids = load(DRAW).draw(hand_pool(), 20, 3)
    others = [10 * g + k - 1 for g in range(2, 10) for k in (0, 1)]
    assert sorted(ids) == sorted([1399, 1401, 1290, 1292] + others)


def test_a_base_task_with_too_few_ids_raises():
    draw = load(DRAW).draw
    with pytest.raises(ValueError, match="turn_on_the_stove.*2 eligible.*3"):
        draw(hand_pool(), 30, 0)
    with pytest.raises(ValueError, match="9 base tasks"):
        draw(hand_pool(n_bases=9), 10, 0)


@pytest.mark.parametrize("n", [0, -10, 5, 15, 61])
def test_an_n_that_is_not_a_positive_multiple_of_10_is_refused(n):
    r = script(DRAW, "--n", n, "--seed", 1)
    assert r.returncode != 0 and f"N={n}" in r.stderr and "multiple of 10" in r.stderr
    assert not r.stdout


# --- the analysis --------------------------------------------------------------------------------

def episode_kind_args(kind):
    state0 = np.array([np.nan if kind == "broken" else 0.0], np.float32)
    return kind in ("solved", "broken"), state0, PREDICATE[{"solved": "held", "broken": "none"}.get(kind, kind)]


def write_arm(run, arm, episodes, edit=None):
    """episodes: (registry index, kind) in run order. `edit(index, meta, scenario)` corrupts a row for a test."""
    meta = {"run_tag": "t2", "k_samples": 4, "stable_steps": HOLD, "clean_language": True,
            "original_language": arm == "original", "lerobot_args": "--seed=1000 --policy.n_action_steps=10"}
    for index, kind in episodes:
        name = NAME_AT[index]
        text = BASE_TEXT[base_of(name)] if arm == "original" else f"reworded {index}"
        row_meta = dict(meta)
        scenario = {"suite": "libero_10", "task_index": index, "task_name": name, "instruction": text,
                    "init_state_id": 0}
        if edit:
            edit(arm, index, row_meta, scenario)
        rec = EpisodeRecorder(run / arm, row_meta, hold=HOLD)
        rec.n_written = len(list((run / arm / "episodes").iterdir()))
        bad, state0, predicate = episode_kind_args(kind)
        rec.start(scenario, success_at_reset=bad, state0=state0)
        for raw in predicate:
            rec.add_step(np.zeros(7), np.zeros(1, np.float32), raw)
        rec.finish()


def make_run(tmp_path, pairs, edit=None, saved=None):
    """pairs: (registry index, reworded kind, original kind)."""
    run = tmp_path / "run"
    run.mkdir(parents=True)
    saved = [i for i, _, _ in pairs] if saved is None else saved
    (run / "ids.json").write_text("[" + ",".join(map(str, saved)) + "]\n")
    (run / "run.txt").write_text("commit: 0123abc\nsample seed: 1\neval seed: 1000\n")
    # the arms list the pairs in opposite orders, so pairing by position would be wrong
    write_arm(run, "reworded", [(i, r) for i, r, _ in pairs], edit)
    write_arm(run, "original", [(i, o) for i, _, o in reversed(pairs)], edit)
    return run


def make_counts(tmp_path, both=0, only_reworded=0, only_original=0, neither=0, touch=(), invalid=0):
    """Stable success per pair. `touch`: (reworded, original) kinds for pairs where neither arm holds.

    `invalid`: further pairs whose original episode is rejected by the validity gate (solved at reset).
    """
    kinds = ([("held", "held")] * both + [("held", "none")] * only_reworded + [("none", "held")] * only_original
             + list(touch) + [("none", "none")] * (neither - len(touch)) + [("none", "solved")] * invalid)
    ids = [s.registry_index for s in sorted(POOL)][: len(kinds)]
    return make_run(tmp_path, [(i, r, o) for i, (r, o) in zip(ids, kinds, strict=True)])


def report(run):
    out, error = call(COMPARE, run)
    assert not error, error
    return out


def section(out, title):
    """The indented lines under a heading, stripped."""
    rest = out.split(f"\n{title}\n", 1)[1].splitlines()
    block = []
    for line in rest:
        if not line.startswith("  "):
            break
        block.append(line.strip())
    return block


def test_known_paired_counts_for_stable_success_and_touched(tmp_path):
    out = report(make_counts(tmp_path, both=3, only_reworded=1, only_original=9, neither=47,
                             touch=[("touch", "none")] * 5))
    assert one(out, "valid pairs:") == "valid pairs: 60   dropped invalid pairs: 0 {}"
    stable = section(out, "stable success (the measure):")
    # Wilson 95% by hand: 4/60 -> 2.6% to 15.9%; 12/60 -> 11.8% to 31.8%
    assert stable[0] == "reworded: 4/60 = 6.7% (Wilson 95% 2.6% to 15.9%)"
    assert stable[1] == "original: 12/60 = 20.0% (Wilson 95% 11.8% to 31.8%)"
    assert stable[2] == "paired: both 3, reworded only 1, original only 9, neither 47"
    assert stable[3] == "exact McNemar p = 0.0215"  # 2 * (C(10,0) + C(10,1)) / 2**10
    assert stable[4].startswith("difference original - reworded: +13.3 points (95% bootstrap ")
    touched = section(out, "touched (predicate true at least once; beside the measure, not judged):")
    assert touched[0].startswith("reworded: 9/60 = 15.0% ")
    assert touched[1].startswith("original: 12/60 = 20.0% ")
    assert touched[2] == "paired: both 3, reworded only 6, original only 9, neither 42"
    assert touched[3] == "exact McNemar p = 0.607"  # 2 * sum C(15,0..6) / 2**15 = 19898/32768
    assert one(out, "PLAN 2.3 rule").startswith("PLAN 2.3 rule (stable success): REWORDING COSTS SUCCESS:")


@pytest.mark.parametrize("both,only_r,only_o,neither,branch", [
    (0, 0, 0, 10, "PIPELINE CHECK, not a verdict"),   # the N=10 proving run
    (0, 0, 9, 44, "PIPELINE CHECK, not a verdict"),   # 53 pairs
    (0, 0, 0, 54, "TEXT IS NOT THE CAUSE"),
    (3, 0, 0, 57, "TEXT IS NOT THE CAUSE"),           # original 3/60 is exactly 5%
    (4, 0, 0, 56, "INCONCLUSIVE"),
    (0, 0, 2, 52, "TEXT IS NOT THE CAUSE"),           # 2/54 = 3.7%
    (0, 0, 3, 51, "INCONCLUSIVE"),                    # 3/54 = 5.6%
    (0, 0, 6, 54, "REWORDING COSTS SUCCESS"),         # p = 2/64 = 0.031
    (0, 0, 5, 55, "INCONCLUSIVE"),                    # p = 2/32 = 0.0625
    (0, 30, 3, 27, "TEXT IS NOT THE CAUSE"),          # the first case that applies decides
    (0, 30, 4, 26, "REWORDED HIGHER"),
    (10, 6, 0, 44, "REWORDED HIGHER"),
])
def test_which_branch_of_the_rule_applies(tmp_path, both, only_r, only_o, neither, branch):
    out = report(make_counts(tmp_path, both, only_r, only_o, neither))
    line = one(out, "PLAN 2.3 rule")
    assert line.startswith(f"PLAN 2.3 rule (stable success): {branch}"), line


# 60 pairs saved, as in the job; the rule reads the valid ones only
@pytest.mark.parametrize("both,only_o,neither,invalid,branch", [
    (0, 9, 44, 7, "PIPELINE CHECK, not a verdict"),   # 53 valid
    (3, 0, 51, 6, "INCONCLUSIVE"),                    # 3/54 = 5.6% of the valid pairs, 5% of the saved ones
])
def test_the_rule_counts_valid_pairs_and_not_saved_ones(tmp_path, both, only_o, neither, invalid, branch):
    run = make_counts(tmp_path, both=both, only_original=only_o, neither=neither, invalid=invalid)
    assert len(json.loads((run / "ids.json").read_text())) == 60
    out = report(run)
    assert one(out, "valid pairs:").startswith(f"valid pairs: {60 - invalid}   dropped invalid pairs: {invalid} ")
    line = one(out, "PLAN 2.3 rule")
    assert line.startswith(f"PLAN 2.3 rule (stable success): {branch}"), line


def test_the_rule_reads_stable_success_and_not_touched(tmp_path):
    out = report(make_counts(tmp_path, neither=60, touch=[("none", "touch")] * 60))
    assert section(out, "touched (predicate true at least once; beside the measure, not judged):")[1].startswith(
        "original: 60/60")
    assert one(out, "PLAN 2.3 rule").startswith("PLAN 2.3 rule (stable success): TEXT IS NOT THE CAUSE:")
    # no pair disagrees on stable success, and all of them do on touched
    assert section(out, "stable success (the measure):")[-1].startswith("WARNING: no pair disagrees")
    assert len([ln for ln in out.splitlines() if "WARNING" in ln]) == 1


def test_a_pair_invalid_in_either_arm_is_dropped_and_counted_by_reason(tmp_path):
    a, b, c, d = [s.registry_index for s in sorted(POOL)][:4]
    out = report(make_run(tmp_path, [(a, "solved", "held"), (b, "held", "broken"), (c, "broken", "solved"),
                                     (d, "held", "none")]))
    assert one(out, "valid pairs:") == (
        "valid pairs: 1   dropped invalid pairs: 3 {'reworded: solved before the policy acted': 2, "
        "'original: solved before the policy acted': 2, 'original: non-finite simulator state': 1, "
        "'reworded: non-finite simulator state': 1}")
    stable = section(out, "stable success (the measure):")
    assert stable[0].startswith("reworded: 1/1 ") and stable[1].startswith("original: 0/1 ")
    assert stable[2] == "paired: both 0, reworded only 1, original only 0, neither 0"
    assert [ln.split()[2] for ln in lines(out, "pair ") if "DROPPED" in ln] == [str(a), str(b), str(c)]


def test_no_valid_pair_stops_it(tmp_path):
    a = POOL[0].registry_index
    _, error = call(COMPARE, make_run(tmp_path, [(a, "solved", "held")]))
    assert "no valid pairs" in error


def test_the_per_base_task_table_credits_each_pair_to_its_own_task(tmp_path):
    bases = list(BASE_TEXT)
    x, y, z = (ids_of(b) for b in (bases[0], bases[3], bases[5]))
    out = report(make_run(tmp_path, [
        (x[0], "none", "held"), (y[0], "held", "none"), (x[1], "none", "held"), (x[2], "touch", "none"),
        (y[1], "none", "touch"), (z[0], "solved", "held"), (y[2], "held", "broken")]))
    table = out.split("\nper base task", 1)[1]
    blocks = {b.splitlines()[0]: [ln.strip() for ln in b.splitlines()[1:5]]
              for b in table.split("\ntask: ")[1:]}
    assert set(blocks) == {f"{BASE_TEXT[bases[i]]}  (valid pairs {n})" for i, n in ((0, 3), (3, 2), (5, 0))}
    first = blocks[f"{BASE_TEXT[bases[0]]}  (valid pairs 3)"]
    assert first[0].startswith("reworded stable: 0/3 ") and first[1].startswith("original stable: 2/3 ")
    assert first[2].startswith("reworded touched: 1/3 ") and first[3].startswith("original touched: 2/3 ")
    second = blocks[f"{BASE_TEXT[bases[3]]}  (valid pairs 2)"]
    assert second[0].startswith("reworded stable: 1/2 ") and second[1].startswith("original stable: 0/2 ")
    assert second[3].startswith("original touched: 1/2 ")
    assert "Wilson 95%" in first[0]
    assert blocks[f"{BASE_TEXT[bases[5]]}  (valid pairs 0)"][0] == "no valid pair"


def test_the_report_shows_what_text_each_arm_received_and_the_run_record(tmp_path):
    a, b = ids_of(list(BASE_TEXT)[0])[0], ids_of(list(BASE_TEXT)[3])[0]
    out = report(make_run(tmp_path, [(a, "none", "held"), (b, "touch", "none")]))
    printed = out.splitlines()
    assert "commit: 0123abc" in printed and "eval seed: 1000" in printed
    assert one(out, "ids:") == "ids: 2 saved; reworded 2, original 2, all match"
    at = printed.index(one(out, f"pair libero_10 {a} "))
    assert printed[at] == f"pair libero_10 {a}  stable reworded 0 original 1  touched reworded 0 original 1"
    assert printed[at + 1] == f"  reworded: 'reworded {a}'"
    assert printed[at + 2] == f"  original: '{BASE_TEXT[list(BASE_TEXT)[0]]}'"
    assert one(out, "text check:") == (
        "text check: 2 of 2 pairs have different instructions; 2 of 2 original rows carry their base task's "
        "instruction; 2 distinct original instructions")
    assert one(out, "protocol (both arms):") == (
        "protocol (both arms): k_samples 4, stable_steps 10, clean_language True, "
        "lerobot_args '--seed=1000 --policy.n_action_steps=10'")
    assert one(out, "redqueen imported from:") == f"redqueen imported from: {ROOT / 'redqueen' / '__init__.py'}"


def corrupt(arm_hit, **changes):
    """An `edit` that changes fields of the first pair's row in one arm; a None value removes the field."""
    first = sorted(POOL)[0].registry_index

    def edit(arm, index, meta, scenario):
        if arm == arm_hit and index == first:
            for field, value in changes.items():
                target = meta if field in meta else scenario
                if value is None:
                    del target[field]
                else:
                    target[field] = value
    return edit


FIRST = sorted(POOL)[0]
FIRST_BASE = BASE_TEXT[base_of(FIRST.name)]


@pytest.mark.parametrize("edit,named", [
    (corrupt("reworded", instruction=FIRST_BASE), "same instruction in both arms"),
    (corrupt("original", instruction="put something somewhere"), "not their base task's instruction"),
    (corrupt("original", instruction=FIRST_BASE + " "), "not their base task's instruction"),
    (corrupt("original", instruction=f"reworded {FIRST.registry_index}"), "same instruction in both arms"),
    (corrupt("original", original_language=False), "original_language"),
    (corrupt("reworded", original_language=True), "original_language"),
    (corrupt("reworded", original_language=None), "original_language"),
    (corrupt("original", k_samples=1), "protocol"),
    (corrupt("reworded", lerobot_args="--seed=7"), "protocol"),
    (corrupt("original", task_name=sorted(POOL)[1].name), "not the same scenario"),
    (corrupt("original", init_state_id=3), "not the same scenario"),
])
def test_arms_that_are_not_the_intended_comparison_stop_it(tmp_path, edit, named):
    ids = [s.registry_index for s in sorted(POOL)][:3]
    out, error = call(COMPARE, make_run(tmp_path, [(i, "none", "held") for i in ids], edit=edit))
    assert named in error and str(ids[0]) in error
    assert "stable success" not in out  # nothing is compared


def test_a_later_reworded_row_under_another_protocol_stops_it(tmp_path):
    # the first reworded row is the reference, so corrupting it alone never checks the other reworded rows
    ids = [s.registry_index for s in sorted(POOL)][:3]

    def edit(arm, index, meta, scenario):
        if arm == "reworded" and index == ids[2]:
            meta["lerobot_args"] = "--seed=7"

    out, error = call(COMPARE, make_run(tmp_path, [(i, "none", "held") for i in ids], edit=edit))
    assert "protocol" in error and error.endswith(f": libero_10 {ids[2]}")
    assert "stable success" not in out


def test_equal_instructions_stop_it_even_for_an_invalid_pair(tmp_path):
    out, error = call(COMPARE, make_run(tmp_path, [(FIRST.registry_index, "solved", "held")],
                                        edit=corrupt("reworded", instruction=FIRST_BASE)))
    assert "same instruction in both arms" in error


@pytest.mark.parametrize("saved_extra,named", [([999], "reworded: missing libero_10 999"),
                                                ([-1], "not in the saved list")])
def test_arms_that_did_not_run_the_saved_ids_stop_it(tmp_path, saved_extra, named):
    a, b = [s.registry_index for s in sorted(POOL)][:2]
    saved = [a, b, 999] if saved_extra == [999] else [a]
    out, error = call(COMPARE, make_run(tmp_path, [(a, "none", "held"), (b, "none", "held")], saved=saved))
    assert named in error and "stable success" not in out


# --- the record of the setting -------------------------------------------------------------------

def check_run(tmp_path, settings):
    """One episodes.jsonl whose rows carry these values of original_language (None: the field is absent)."""
    for n, value in enumerate(settings):
        meta = {} if value is None else {"original_language": value}
        rec = EpisodeRecorder(tmp_path / "arm", meta, hold=1)
        rec.n_written = n
        rec.start({"suite": "libero_10", "task_index": n}, success_at_reset=False, state0=np.zeros(4))
        rec.add_chunk(np.random.default_rng(n).normal(size=(4, 10, 7)), np.ones(5))
        rec.add_step(np.zeros(7), np.zeros(4), False)
        rec.finish()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = load(CHECK).main([str(tmp_path)])
    return code, out.getvalue()


@pytest.mark.parametrize("settings,shown", [
    ([True, True], "True 2"),
    ([False], "False 1"),
    ([None, None], "not recorded 2"),            # rows from before the field existed
    ([None, False], "False 1, not recorded 1"),  # the flag did not exist, so absent means off
])
def test_check_logs_prints_the_setting_and_reads_old_rows(tmp_path, settings, shown):
    code, out = check_run(tmp_path, settings)
    assert code == 0, out
    assert one(out, "original_language") == f"original_language in arm/episodes.jsonl: {shown}"


@pytest.mark.parametrize("settings", [[True, False], [None, True]])
def test_check_logs_fails_a_log_that_mixes_reworded_and_original_episodes(tmp_path, settings):
    code, out = check_run(tmp_path, settings)
    assert code == 1
    assert "arm/episodes.jsonl: mixes original_language on and off" in out


def test_search_rows_record_that_the_original_language_setting_is_off(tmp_path):
    p = run_search(tmp_path, tmp_path / "run")
    assert p.returncode == 0, p.stderr[-1500:]
    for arm in ("adversary", "uniform"):
        assert [r["original_language"] for r in rows_of(tmp_path / "run" / arm / "episodes.jsonl")] == [False] * 6


# --- run_eval.py, the hooks, the recorder and the analysis together -------------------------------

FAKE_EVAL = '''
"""Stand-in for lerobot-eval: one episode per id, instruction read from the registry run_eval.py rewrote."""
import os
import sys

from libero.libero import benchmark
from lerobot.envs.libero import LiberoEnv
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
from test_t0_hooks_policy import _inputs


def main():
    with open(os.environ["FAKE_CALLS"], "a") as f:
        f.write(" ".join(sys.argv[1:]) + "\\n")
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    tasks = list(benchmark.task_maps["libero_10"].values())
    policy = VLAFlowMatching()
    for i in map(int, opt["--env.task_ids"].strip("[]").split(",")):
        env = LiberoEnv()
        env.task_id, env.task, env.task_description = i, tasks[i].name, tasks[i].language
        # succeeds only with a text that is not the made-up rewording, and only for even ids
        holds = not tasks[i].language.startswith("bddl rewording") and i % 2 == 0
        env._env.script = [False] + ([True] * 10 if holds else [])  # the first value is the check at reset
        env.reset()
        for t in range(12):
            if t % 3 == 0:  # the fake policy's horizon
                policy.sample_actions(*_inputs())
            if env.step([0.0] * 7)[2]:
                break
    return 0
'''

FAKE_BENCHMARK = '''
import collections
import json

Task = collections.namedtuple("Task", "name language")
with open(CLASSIFICATION) as f:
    entries = sorted(json.load(f)["libero_10"], key=lambda e: e["id"])
task_maps = {"libero_10": {e["name"]: Task(e["name"], f"bddl rewording {e['id']}" if "_language_" in e["name"]
                                           else e["name"].replace("_", " ")) for e in entries}}
'''


def fake_site(tmp_path):
    """A directory that makes `lerobot-eval`, lerobot and libero importable. Returns the environment to run in."""
    site = tmp_path / "site"
    files = {
        "fake_lerobot_eval.py": FAKE_EVAL,
        "fake_lerobot_eval-0.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: fake\nVersion: 0.0\n",
        "fake_lerobot_eval-0.0.dist-info/entry_points.txt":
            "[console_scripts]\nlerobot-eval = fake_lerobot_eval:main\n",
        "libero/__init__.py": "",
        "libero/libero/__init__.py": "",
        "libero/libero/benchmark.py": f"CLASSIFICATION = {str(CLASSIFICATION)!r}\n" + FAKE_BENCHMARK,
        "lerobot/__init__.py": "",
        "lerobot/envs/__init__.py": "",
        "lerobot/envs/libero.py": "from test_core import _fake_libero_env\n"
                                  "LiberoEnv = _fake_libero_env(False, [])\n",
        "lerobot/policies/__init__.py": "",
        "lerobot/policies/smolvla/__init__.py": "",
        "lerobot/policies/smolvla/modeling_smolvla.py":
            "from test_t0_hooks_policy import _make_policy\n"
            "VLAFlowMatching, SmolVLMWithExpertModel = _make_policy({})\n",
        "lerobot/policies/smolvla/smolvlm_with_expert.py":
            "from lerobot.policies.smolvla.modeling_smolvla import SmolVLMWithExpertModel\n",
    }
    for name, text in files.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(text)
    path = os.pathsep.join(map(str, (site, ROOT, ROOT / "tests")))
    return {**os.environ, "PYTHONPATH": path, "FAKE_CALLS": str(tmp_path / "calls.log")}


def run_eval(tmp_path, *flags, ids="[1101]"):
    env = fake_site(tmp_path)
    done = subprocess.run([sys.executable, str(RUN_EVAL), *flags, f"--env.task_ids={ids}"], cwd=tmp_path, env=env,
                          capture_output=True, text=True)
    calls = Path(env["FAKE_CALLS"])
    return done, calls.read_text().splitlines() if calls.exists() else []


def test_run_eval_refuses_original_language_with_raw_language(tmp_path):
    done, calls = run_eval(tmp_path, "--original-language", "--raw-language")
    assert done.returncode != 0 and not calls
    assert "--original-language" in done.stderr and "--raw-language" in done.stderr


@pytest.mark.parametrize("flags,setting,text", [
    ((), False, "bddl rewording 1102"),
    (("--original-language",), True, "put both the alphabet soup and the tomato sauce in the basket"),
])
def test_run_eval_gives_the_instruction_and_records_the_setting(tmp_path, flags, setting, text):
    done, calls = run_eval(tmp_path, *flags, "--log-dir", str(tmp_path / "log"))
    assert done.returncode == 0, done.stderr
    assert "--original-language" not in calls[0]  # ours, not lerobot's
    (row,) = rows_of(tmp_path / "log" / "episodes.jsonl")
    assert (row["instruction"], row["original_language"], row["clean_language"]) == (text, setting, True)
    assert ("base instruction" in one(done.stdout, "clean-language:")) is setting


# --- language_check.sbatch -----------------------------------------------------------------------

# As STUB_ENV in test_t1_hook_check.py, for this job's scripts. FAIL names the step that exits 1.
JOB_STUB = """
python() (
echo "$*" >> "$STUB_LOG"
case "$1" in
  scripts/language_ids.py)
    n=0; seed=0
    while [ $# -gt 0 ]; do case "$1" in --n) n=$2;; --seed) seed=$2;; esac; shift; done
    [ $((n % 10)) = 0 ] || { echo "N=$n is not a positive multiple of 10" >&2; exit 1; }
    ids=""; for ((i = 0; i < n - ${SHORT:-0}; i++)); do ids="$ids,$((seed * 1000 + i))"; done; echo "[${ids#,}]";;
  scripts/hpc/run_eval.py)
    arm=reworded; case "$*" in *--original-language*) arm=original;; esac
    echo "clean-language: rewrote 7 instructions"
    echo "red-queen logging: {}"
    [ "$FAIL" = $arm ] && exit 1;;
  scripts/check_logs.py)
    echo "checked 60 of 60 episodes in 1 episodes.jsonl"
    case "$2" in */"${FAIL#check-}") echo "FAILED"; echo "  no VLM features captured"; exit 1;; esac
    echo "OK: logs carry chunks, features and state";;
  scripts/compare_language.py) echo "REPORT LINE"; [ "$FAIL" = compare ] && exit 1;;
esac
exit 0
)
""" + STUB_ENV[STUB_ENV.index("git() ("):]


def run_job(tmp_path, **env):
    (tmp_path / "scripts" / "hpc").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scripts" / "hpc" / "env.sh").write_text(JOB_STUB)
    log = tmp_path / "python.log"
    log.write_text("")
    full = {"PATH": "/usr/bin:/bin", "STUB_LOG": str(log), "FAIL": "", "HOME": str(tmp_path),
            "RQ_OUT": str(tmp_path / "out"), "RQ_SRC": str(tmp_path / "src"), **env}
    done = subprocess.run(["bash", str(JOB)], cwd=tmp_path, env=full, capture_output=True, text=True)
    out_root = tmp_path / "out" / "language_check"
    runs = sorted(out_root.iterdir()) if out_root.exists() else []
    return done.returncode, log.read_text().splitlines(), done.stdout + done.stderr, runs


def test_job_arms_get_the_same_saved_ids_seed_and_flags_except_original_language(tmp_path):
    rc, argv, out, (run,) = run_job(tmp_path, EVAL_SEED="77", SEED="0", K="1", NAS="50")  # stray names ignored
    assert rc == 0, out
    (s1, reworded), (s2, original) = map(split_args, arm_calls(argv))
    ids = (run / "ids.json").read_text().strip()
    assert len(json.loads(ids)) == 60  # default N
    shared = ["--policy.path=HuggingFaceVLA/smolvla_libero", "--policy.n_action_steps=10",
              "--env.type=libero_plus", "--env.task=libero_10", f"--env.task_ids={ids}", "--eval.batch_size=1", "--eval.n_episodes=1",
              "--seed=77"]
    assert s1 == shared and s2 == ["--original-language", *shared]
    for arm, own in (("reworded", reworded), ("original", original)):
        assert own == {"--output_dir": f"{run}/{arm}/lerobot", "--log-dir": f"{run}/{arm}", "--k-samples": "4",
                       "--stable-steps": "10", "--run-tag": run.name}


def test_job_draws_once_records_the_run_and_checks_both_arms_before_the_analysis(tmp_path):
    rc, argv, out, (run,) = run_job(tmp_path, N="10", SAMPLE_SEED="5", TAG="proving")
    assert rc == 0, out
    assert run.name == "proving"
    assert argv[0] == "scripts/language_ids.py --n 10 --seed 5"
    assert [ln.split()[0] for ln in argv] == [
        "scripts/language_ids.py", "scripts/hpc/run_eval.py", "scripts/hpc/run_eval.py", "scripts/check_logs.py",
        "scripts/check_logs.py", "scripts/compare_language.py"]
    assert argv[3:] == [f"scripts/check_logs.py {run}/reworded", f"scripts/check_logs.py {run}/original",
                        f"scripts/compare_language.py {run}"]
    record = (run / "run.txt").read_text().splitlines()
    for line in ("commit: c0ffee1234", "lerobot commit: e581c1dabc", "n requested: 10", "sample seed: 5",
                 "eval seed: 1000", "n_action_steps: 10", "K: 4", "stable steps: 10",
                 f"submit dir: {tmp_path.resolve()}"):
        assert line in record and line in out
    assert json.loads((run / "ids.json").read_text()) == [5000 + i for i in range(10)]
    for line in ("reworded: clean-language: rewrote 7 instructions", "original: red-queen logging: {}",
                 "REPORT LINE", f"job OK: {run}"):
        assert line in out.splitlines()


@pytest.mark.parametrize("env,message", [({"N": "15"}, "multiple of 10"),
                                         ({"N": "20", "SHORT": "1"}, "19 ids, asked for N=20")])
def test_job_refuses_a_bad_draw_before_it_creates_a_run_or_an_episode(tmp_path, env, message):
    rc, argv, out, runs = run_job(tmp_path, **env)
    assert rc != 0 and message in out
    assert not arm_calls(argv) and not runs


def test_job_never_writes_into_an_earlier_run(tmp_path):
    run_job(tmp_path, N="10", TAG="same")
    first = tmp_path / "out" / "language_check" / "same"
    (first / "ids.json").write_text("OLD")
    rc, argv, out, runs = run_job(tmp_path, N="10", TAG="same")
    assert rc == 0, out
    assert len(runs) == 2 and (first / "ids.json").read_text() == "OLD"


@pytest.mark.parametrize("failing", ["check-reworded", "check-original", "compare"])
def test_job_fails_after_the_analysis_when_a_check_or_the_analysis_fails(tmp_path, failing):
    rc, argv, out, (run,) = run_job(tmp_path, N="10", FAIL=failing)
    assert rc != 0 and f"job OK: {run}" not in out
    assert argv[-1] == f"scripts/compare_language.py {run}" and "REPORT LINE" in out
    assert len([ln for ln in argv if ln.startswith("scripts/check_logs.py")]) == 2
    if failing != "compare":
        assert "  no VLM features captured" in out


@pytest.mark.parametrize("failing,arms_run", [("reworded", 1), ("original", 2)])
def test_job_fails_when_an_arm_fails(tmp_path, failing, arms_run):
    rc, argv, out, (run,) = run_job(tmp_path, N="10", FAIL=failing)
    assert rc != 0 and len(arm_calls(argv)) == arms_run
    assert not any(ln.startswith("scripts/compare_language.py") for ln in argv)
    assert (run / "ids.json").exists() and (run / failing / "eval.log").exists()


def test_job_end_to_end_with_the_real_draw_run_eval_hooks_log_check_and_analysis(tmp_path):
    (tmp_path / "scripts" / "hpc").mkdir(parents=True)
    for name in ("language_ids.py", "check_logs.py", "compare_language.py", "hpc/run_eval.py"):
        (tmp_path / "scripts" / name).symlink_to(ROOT / "scripts" / name)
    (tmp_path / "configs").symlink_to(ROOT / "configs")
    git = STUB_ENV[STUB_ENV.index("git() ("):]
    (tmp_path / "scripts" / "hpc" / "env.sh").write_text(f'python() ( "{sys.executable}" "$@" )\n' + git)
    env = {**fake_site(tmp_path), "N": "10", "RQ_OUT": str(tmp_path / "out"), "RQ_SRC": str(tmp_path / "src")}
    done = subprocess.run(["bash", str(JOB)], cwd=tmp_path, env=env, capture_output=True, text=True)
    out = done.stdout
    assert done.returncode == 0, out + done.stderr
    (run,) = (tmp_path / "out" / "language_check").iterdir()
    ids = json.loads((run / "ids.json").read_text())
    assert collections.Counter(base_of(NAME_AT[i]) for i in ids) == dict.fromkeys(BASE_TEXT, 1)
    for arm, setting in (("reworded", False), ("original", True)):
        rows = rows_of(run / arm / "episodes.jsonl")
        assert [r["task_index"] for r in rows] == ids
        assert {r["original_language"] for r in rows} == {setting}
        for r in rows:
            want = BASE_TEXT[base_of(NAME_AT[r["task_index"]])]
            assert r["instruction"] == (want if setting else f"bddl rewording {r['task_index'] + 1}")
    assert lines(out, "checked ") == ["checked 10 of 10 episodes in 1 episodes.jsonl"] * 2
    assert lines(out, "OK:") == ["OK: logs carry chunks, features and state"] * 2
    even = sum(i % 2 == 0 for i in ids)
    assert 0 < even < 10
    stable = section(out, "stable success (the measure):")
    assert stable[0].startswith("reworded: 0/10 ") and stable[1].startswith(f"original: {even}/10 ")
    assert one(out, "text check:").startswith("text check: 10 of 10 pairs have different instructions; 10 of 10 ")
    assert one(out, "PLAN 2.3 rule").startswith("PLAN 2.3 rule (stable success): PIPELINE CHECK, not a verdict")
    assert out.rstrip().endswith(f"job OK: {run}")
