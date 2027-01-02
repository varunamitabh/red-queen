"""T10/10.2: scripts/analyze_starts.py applies D-14's rules (redqueen/oracle.py) to a log and its start map.

Episodes are written by the real EpisodeRecorder on real LIBERO-10 loop-pool scenarios, with object paths and arm
angles chosen by hand. The state is [time, moka pot (position, quaternion), ketchup (position, quaternion), seven
arm angles]; the goal names the moka pot only. The start map rows are written by hand in the format of
scripts/hpc/map_starts.py; one test runs that script on the fakes of tests/test_t10_map_starts.py and feeds its
file to the analysis. Row 0 is the state after the first action (IMPLEMENTATION "Episode log format").
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import random
import re
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from redqueen.language import base_task
from redqueen.oracle import arm_start, dropped_at_start, moved_by_reset, off_its_table, robot_label
from redqueen.originals import ORIGINAL_TASKS, original_numbers
from redqueen.recorder import EpisodeRecorder
from redqueen.splits import DEFECTIVE
from redqueen.stats import wilson_interval
from test_t4_alarm import LANGUAGE, LAYOUT, LIGHT, POOL, ROBOT, ROOT
from test_t5_map import libero  # noqa: F401 - a fixture
from test_t10_map_starts import map_starts, scene, states, world  # noqa: F401 - `world` is a fixture

SCRIPT = ROOT / "scripts" / "analyze_starts.py"
MONITOR = ROOT / "scripts" / "analyze_monitor.py"
TABLE, REST, FLOOR = 0.9, 0.92, 0.1
MOKA, KETCHUP, ARM_COLS, WIDTH = 1, 8, list(range(15, 22)), 22
NUMBER = {base_task(name): i for i, name in enumerate(ORIGINAL_TASKS["libero_10"])}
USABLE = [s for s in POOL if s.key not in DEFECTIVE]  # the 663 E1 ran


# --- the rules ----------------------------------------------------------------------------------------------
# Heights are float64 and start at 0, so that "exactly 5 cm" is exact.

def column(n=20, base=0.0, **at):
    """One object's heights: `base`, with rows given as r<row>=value."""
    z = np.full(n, base)
    for row, value in at.items():
        z[int(row[1:])] = value
    return z[:, None]


def test_the_peak_is_taken_from_rows_0_to_9_and_the_low_from_rows_0_to_19():
    assert dropped_at_start(column(r9=0.06)).tolist() == [True]
    assert dropped_at_start(column(r10=0.06)).tolist() == [False]  # row 10 is past the peak's window
    assert dropped_at_start(column(r19=-0.06)).tolist() == [True]
    assert dropped_at_start(column(21, r20=-0.06)).tolist() == [False]  # row 20 is past the low's window
    assert dropped_at_start(column(r0=0.06)).tolist() == [True]  # already in the air at row 0, then lands


def test_more_than_5_cm_is_a_drop_and_exactly_5_cm_is_not():
    assert dropped_at_start(column(r0=0.05)).tolist() == [False]
    assert dropped_at_start(column(r0=np.nextafter(0.05, 1))).tolist() == [True]


def test_the_drop_rule_as_worded_on_paths_that_rest_rise_late_or_are_lifted():
    rests = column()
    rises_late = column(r12=0.3, r19=0.3)  # thrown or lifted after the first half second
    lifted_early = column(r5=0.3, r6=0.3)  # up within rows 0 to 9: peak - low > 5 cm, whoever moved it (D-14)
    z = np.hstack([rests, rises_late, lifted_early])
    assert dropped_at_start(z).tolist() == [False, False, True]


def test_an_episode_of_19_rows_is_not_judged_on_fewer():
    with pytest.raises(ValueError, match="20 rows"):
        dropped_at_start(column(19, r0=0.3))
    with pytest.raises(ValueError, match="20 rows"):
        off_its_table(column(19, r18=-1.0), np.array([0.0]))


def test_moved_means_more_than_5_cm_sideways_at_row_0():
    stored = np.zeros((4, 2))
    row0 = np.array([[0.05, 0.0], [np.nextafter(0.05, 1), 0.0], [0.0, -0.06], [0.04, 0.04]])
    assert moved_by_reset(row0, stored).tolist() == [False, True, True, True]  # the last is 5.7 cm
    assert moved_by_reset(np.zeros((0, 2)), np.zeros((0, 2))).tolist() == []


def test_off_its_table_is_read_at_row_19_only_against_each_objects_table():
    line = 0.9 - 0.05
    z = np.hstack([column(24, 0.92, r19=line), column(24, 0.92, r19=np.nextafter(line, 0)),
                   column(24, 0.92, r18=0.1), column(24, 0.92, r20=0.1), column(24, 0.40, r19=0.40)])
    tops = np.array([0.9, 0.9, 0.9, 0.9, 0.41])
    assert off_its_table(z, tops).tolist() == [False, True, False, False, False]


def pose(first: float) -> np.ndarray:
    return np.array([first, 0, 0, 0, 0, 0, 0], float)


def test_the_arm_is_read_as_the_nearer_pose():
    reset, load = pose(0), pose(3)
    assert arm_start(pose(2.9), reset, load) == "stored"
    assert arm_start(pose(0.1), reset, load) == "reset"
    assert arm_start(pose(3), reset, load) == "stored"  # exactly on it


def test_the_poses_must_be_exactly_3_times_as_far_apart_or_more():
    reset, load = pose(0), pose(3)
    assert arm_start(pose(1), reset, load) == "reset"  # apart 3, nearer 1: exactly 3 times
    assert arm_start(pose(2), reset, load) == "stored"
    assert arm_start(pose(np.nextafter(1, 2)), reset, load) == "cannot tell"
    assert arm_start(pose(np.nextafter(2, 1)), reset, load) == "cannot tell"
    assert arm_start(pose(-1.01), reset, load) == "cannot tell"  # outside the segment: apart 3, nearer 1.01


def test_the_distance_is_over_all_seven_joints():
    reset, load = np.zeros(7), np.full(7, 1.0)
    row0 = load.copy()
    row0[6] = 0.2  # 0.8 from the stored pose, poses sqrt(7) = 2.646 apart: 3 x 0.8 = 2.4
    assert arm_start(row0, reset, load) == "stored"
    row0[5] = 0.2  # now 1.13 from it
    assert arm_start(row0, reset, load) == "cannot tell"


def test_identical_poses_and_ties_cannot_be_told():
    assert arm_start(pose(1), pose(1), pose(1)) == "cannot tell"  # 0 >= 3 x 0, never "stored"
    assert arm_start(pose(2), pose(1), pose(1)) == "cannot tell"
    assert arm_start(pose(1.5), pose(0), pose(3)) == "cannot tell"  # equidistant


def test_the_robot_label_needs_150_judged_and_95_percent():
    assert robot_label(150, 0) == "false"
    assert robot_label(149, 0) == "not settled"  # 149 judged
    assert robot_label(0, 150) == "holds"
    assert robot_label(0, 149) == "not settled"
    assert robot_label(190, 10) == "false"  # exactly 95% of 200
    assert robot_label(189, 11) == "not settled"
    assert robot_label(10, 190) == "holds"
    assert robot_label(11, 189) == "not settled"
    assert robot_label(143, 7) == "false"  # 95.3% of 150
    assert robot_label(142, 8) == "not settled"  # 94.7%
    assert robot_label(0, 0) == "not settled"


def test_base_tasks_have_the_original_libero_10_numbers():
    numbers = original_numbers()
    assert len(numbers) == 10
    assert numbers["put both the alphabet soup and the tomato sauce in the basket"] == 0
    assert numbers["put both the cream cheese box and the butter in the basket"] == 1
    assert numbers["put both the alphabet soup and the cream cheese box in the basket"] == 7
    # Every name in the usable pool is one of the ten; PLAN T10 counts 53, 52 and 55 variants of tasks 0, 1, 7.
    counts = [sum(numbers[base_task(s.name)] == n for s in USABLE) for n in (0, 1, 7)]
    assert counts == [53, 52, 55]


# --- hand-made logs -----------------------------------------------------------------------------------------

def chooser():
    used = set()

    def pick(number, family):
        s = next(s for s in POOL if s.family == family and NUMBER[base_task(s.name)] == number and s not in used)
        used.add(s)
        return s

    return pick


def path(n=60, z0=REST, **spans):
    """n heights at z0; spans as name=(first, last, value), both rows included."""
    z = np.full(n, z0)
    for first, last, value in spans.values():
        z[first:last + 1] = value
    return z


def spec(scen, success=False, n=60, arm="same", apart=0.001, moka=None, ketchup=None, shift=(0.0, 0.0),
         slide=(0.0, 0.0), level=1, later=1, drift=0.0, replan=0.0, **meta):
    """One episode. arm: where row 0 is - "stored", "reset", "between" (equidistant) or "same" (a control, whose
    two poses are 1 mrad apart and row 0 is 10 mrad off). The ketchup is `shift` sideways of its stored position
    at row 0 only, and `slide` sideways of it from row 1 on. level and later set the disagreement of the two policy
    calls, drift the feature drift, and replan how far the executed plan moves at the second call (inconsistency).
    """
    return {"scen": scen, "success": success, "n": n, "arm": arm, "apart": apart, "shift": shift, "slide": slide,
            "moka": path(n) if moka is None else moka, "ketchup": path(n) if ketchup is None else ketchup,
            "levels": (level, later), "drift": drift, "replan": replan, "meta": meta}


def places(scen):
    """Stored (x, y) of the two objects and the reset pose of the arm: different for every scenario, so that a
    map row read for another scenario shows.
    """
    k = scen.registry_index
    return (np.array([k * 0.1, 0.2]), np.array([k * 0.1 + 0.05, -0.2])), np.linspace(0, 1, 7) + 0.01 * k


def arm_rows(e, reset):
    """(pose after the load, row 0)."""
    load = reset.copy()
    if e["arm"] == "same":
        load[0] += 0.001
        return load, load + np.array([0, 0.01, 0, 0, 0, 0, 0])
    load[0] += e["apart"]
    where = {"stored": load + 0.002, "reset": reset + 0.002, "between": (reset + load) / 2}
    return load, where[e["arm"]]


def write_run(root, episodes, experiment="E1", log="log", **run_meta):
    """Writes the log under root/log and returns (log dir, start map rows)."""
    meta = {} if experiment is None else {"experiment": experiment}
    rec = EpisodeRecorder(root / log, meta | run_meta, hold=3)
    rows = []
    for e in episodes:
        scen, n = e["scen"], e["n"]
        (moka_xy, ketchup_xy), reset = places(scen)
        load, row0 = arm_rows(e, reset)
        ident = {"suite": scen.suite, "task_index": scen.registry_index, "task_name": scen.name}
        rec.start(ident | {"init_state_id": 0, "eval_seed": 1000} | e["meta"], success_at_reset=False,
                  state0=np.zeros(WIDTH))
        for t in range(n):
            if t in (0, 10):
                chunks = np.zeros((2, 40, 7))
                chunks[:] = (t > 0) * e["replan"]
                chunks[1] += 2 * e["levels"][t > 0]
                rec.add_chunk(chunks, np.ones(6) + (t > 0) * e["drift"] * np.arange(6))
            state = np.zeros(WIDTH)
            state[0] = t / 20
            state[MOKA:MOKA + 3] = *moka_xy, e["moka"][t]
            state[KETCHUP:KETCHUP + 3] = *(ketchup_xy + e["shift" if t == 0 else "slide"]), e["ketchup"][t]
            state[ARM_COLS] = row0 if t == 0 else 0.0
            rec.add_step(np.zeros(7), state, e["success"] and t >= n - 3)
        row = rec.finish()
        objects = [{"name": "moka_pot_1", "column": MOKA, "table_top": TABLE, "in_goal": True,
                    "stored_position": [*moka_xy, REST]},
                   {"name": "ketchup_1", "column": KETCHUP, "table_top": TABLE, "in_goal": False,
                    "stored_position": [*ketchup_xy, REST]}]
        rows.append({**ident, "init_state_id": row["init_state_id"], "reset_seed": 1000, "state_width": WIDTH,
                     "mujoco_version": "3.8.1", "objects": objects, "not_free": [],
                     "arm_joints": [f"robot0_joint{i}" for i in range(1, 8)], "arm_columns": ARM_COLS,
                     "arm_after_reset": reset.tolist(), "arm_after_load": load.tolist()})
    return root / log, rows


def write_map(file, rows):
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return file


def run_script(script, *args):
    out, err, code = io.StringIO(), "", 0
    argv, sys.argv = sys.argv, [str(script), *map(str, args)]
    sys.path.insert(0, str(script.parent))  # what `python scripts/x.py` does by itself
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        if e.code:
            code, err = 1, str(e.code)
    finally:
        sys.argv = argv
        sys.path.remove(str(script.parent))
    return SimpleNamespace(returncode=code, stdout=out.getvalue(), stderr=err)


def analyze(tmp_path, episodes, **kwargs):
    log, rows = write_run(tmp_path, episodes, **kwargs)
    return run_script(SCRIPT, log, "--map", write_map(tmp_path / "starts.jsonl", rows))


def report(tmp_path, episodes, **kwargs):
    r = analyze(tmp_path, episodes, **kwargs)
    assert r.returncode == 0, r.stderr + r.stdout
    return r.stdout


def cell(label, k, n):
    lo, hi = wilson_interval(k, n)
    return f"{label} {k}/{n} {100 * k / n:.0f}% ({100 * lo:.0f}..{100 * hi:.0f}%)"


def lines(out):
    return [ln.strip() for ln in out.splitlines()]


def section(out, title):
    """The stripped lines from the one that starts with `title` to the next blank line."""
    all_lines = out.splitlines()
    start = next((i for i, ln in enumerate(all_lines) if ln.startswith(title)), None)
    assert start is not None, f"no line starts with {title!r} in:\n{out}"
    end = next((i for i in range(start, len(all_lines)) if not all_lines[i]), len(all_lines))
    return [ln.strip() for ln in all_lines[start:end]]


def name(s):
    return f"libero_10 task_index {s.registry_index}"


def hand():
    """Nine scenarios of base tasks 0 and 2. Affected: a0, a2, a4 (ketchup, which no goal names) and b0 (moka)."""
    pick = chooser()
    s = {"a0": pick(0, LANGUAGE), "a1": pick(0, LANGUAGE), "a2": pick(0, ROBOT), "a3": pick(0, ROBOT),
         "a4": pick(0, LIGHT), "b0": pick(2, LAYOUT), "b1": pick(2, LAYOUT), "b2": pick(2, ROBOT),
         "b3": pick(2, LANGUAGE)}
    eps = {
        "a0": spec(s["a0"], ketchup=path(start=(0, 4, 1.2))),  # in the air at row 0, lands
        "a1": spec(s["a1"], success=True),
        "a2": spec(s["a2"], arm="stored", apart=0.5, ketchup=path(fall=(15, 59, FLOOR))),
        "a3": spec(s["a3"], arm="reset", apart=0.6),
        "a4": spec(s["a4"], success=True, ketchup=path(start=(3, 8, 1.05))),
        "b0": spec(s["b0"], moka=path(start=(0, 2, 1.1)), shift=(0.0, 0.08)),
        "b1": spec(s["b1"], success=True),
        "b2": spec(s["b2"], success=True, arm="between", apart=0.7),
        # Rises and slides sideways only after the rows that count for it: neither affected nor moved.
        "b3": spec(s["b3"], ketchup=path(late=(10, 59, 1.2)), slide=(0.3, 0.0)),
    }
    return s, list(eps.values())


@pytest.fixture(scope="module")
def hand_run(tmp_path_factory):
    s, episodes = hand()
    root = tmp_path_factory.mktemp("hand")
    log, rows = write_run(root, episodes)
    r = run_script(SCRIPT, log, "--map", write_map(root / "starts.jsonl", rows))
    assert r.returncode == 0, r.stderr + r.stdout
    return SimpleNamespace(s=s, out=r.stdout, log=log, rows=rows, root=root)


def test_the_sample_and_the_map_are_named(hand_run):
    out = lines(hand_run.out)
    assert "9 valid episodes: 5 failed, 4 succeeded" in out
    assert "invalid episodes, excluded: 0" in out
    assert "episodes shorter than 20 rows, not judged for a drop or for being off the table: 0" in out
    assert "map rows with no valid episode in this log, not analysed: 0" in out
    assert any(ln.startswith("MuJoCo of the map run: 3.8.1") and "not the episodes'" in ln for ln in out)


def test_affected_scenarios_by_base_task_and_family_include_an_object_no_goal_names(hand_run):
    got = section(hand_run.out, "Dropped at the start")
    assert got[0] == (f"{cell('Dropped at the start (affected):', 4, 9)} of the judged scenarios; "
                      f"{cell('failures among them:', 3, 4)}")
    assert (cell("task 0:", 3, 5) + " | Language Instructions 1/2, Light Conditions 1/1, Robot Initial States 1/2 "
            "| put both the alphabet soup and the tomato sauce in the basket") in got
    assert (cell("task 2:", 1, 4) + " | Language Instructions 0/1, Objects Layout 1/2, Robot Initial States 0/1 "
            "| turn on the stove and put the moka pot on it") in got
    for family, k, n in ((LANGUAGE, 1, 3), (LIGHT, 1, 1), (LAYOUT, 1, 2), (ROBOT, 1, 3)):
        assert cell(f"{family}:", k, n) in got


def test_each_affected_object_is_listed_with_its_height_at_rows_0_and_19(hand_run):
    s, got = hand_run.s, section(hand_run.out, "Each affected scenario")
    heads = [ln for ln in got if ln.startswith("libero_10")]
    assert heads == sorted(heads, key=lambda ln: int(ln.split()[2])) and len(heads) == 4

    def entry(key):
        i = next(i for i, ln in enumerate(got) if ln.startswith(name(s[key]) + " |"))
        return got[i:i + 2]

    assert entry("a0") == [f"{name(s['a0'])} | task 0 | {LANGUAGE} | failed | goal object among them: no",
                           "ketchup_1 (not named by the goal): height 1.200 m at row 0, 0.920 m at row 19"]
    assert entry("a2")[1] == "ketchup_1 (not named by the goal): height 0.920 m at row 0, 0.100 m at row 19"
    assert entry("b0") == [f"{name(s['b0'])} | task 2 | {LAYOUT} | failed | goal object among them: yes",
                           "moka_pot_1 (named by the goal): height 1.100 m at row 0, 0.920 m at row 19"]
    assert entry("a4")[0].endswith("| succeeded | goal object among them: no")


def test_moved_and_off_table_objects_are_listed_apart_from_the_drops(hand_run):
    s = hand_run.s
    moved = section(hand_run.out, "Moved by the reset")
    assert moved[1] == cell("scenarios with one:", 1, 9)
    assert moved[2:] == [f"{name(s['b0'])} | task 2 | ketchup_1 (not named by the goal): 8.0 cm"]
    off = section(hand_run.out, "Off its table")
    assert off[1] == cell("scenarios with one:", 1, 9)
    assert off[2:] == [f"{name(s['a2'])} | task 0 | ketchup_1 (not named by the goal): height 0.100 m at row 19, "
                       "table top 0.900 m"]


def test_success_is_compared_within_each_base_task(hand_run):
    got = section(hand_run.out, "Stable success within each base task")
    assert f"task 0: {cell('affected', 1, 3)} | {cell('unaffected', 1, 2)}" in got
    assert f"task 2: {cell('affected', 0, 1)} | {cell('unaffected', 2, 3)}" in got
    assert not re.search(r"\b(because|causes?d?|due to|effect of)\b", " ".join(got[1:]))


def test_the_arm_is_counted_per_family_with_the_distance_between_the_poses(hand_run):
    got = section(hand_run.out, "Arm pose at row 0")
    row = f"{ROBOT}: {cell('nearest stored', 1, 3)}; {cell('nearest reset', 1, 3)}; {cell('cannot tell', 1, 3)}"
    assert got[got.index(row) + 1] == "distance between the two poses, rad: min 0.5000, median 0.6000, max 0.7000"
    row = (f"{LANGUAGE}: {cell('nearest stored', 0, 3)}; {cell('nearest reset', 0, 3)}; "
           f"{cell('cannot tell', 3, 3)}")
    assert got[got.index(row) + 1] == "distance between the two poses, rad: min 0.0010, median 0.0010, max 0.0010"


def test_a_log_that_is_not_the_full_e1_run_gets_counts_and_no_label_verdict(hand_run):
    got = section(hand_run.out, "Arm pose at row 0")
    assert any(ln.startswith("no label verdict: this is not the full E1 run: it holds 9 of the 663") for ln in got)
    assert "FALSE" not in hand_run.out and "label holds" not in hand_run.out


def test_the_instrument_check_counts_language_and_light_variants_of_tasks_0_1_and_7(hand_run):
    got = section(hand_run.out, "INSTRUMENT CHECK")
    assert cell("affected:", 2, 3) in got  # a0 and a4 of a0, a1, a4; b3 is a variant of task 2
    assert "WRONG" not in hand_run.out


def test_shuffled_map_rows_change_nothing(hand_run, tmp_path):
    rows = list(hand_run.rows)
    random.Random(3).shuffle(rows)
    assert rows != hand_run.rows and "Dropped at the start" in hand_run.out
    r = run_script(SCRIPT, hand_run.log, "--map", write_map(tmp_path / "starts.jsonl", rows))
    assert r.stdout.replace(str(tmp_path), str(hand_run.root)) == hand_run.out


def test_a_map_row_is_found_by_suite_and_index_not_by_place(hand_run, tmp_path):
    """A map that also holds rows this log did not run, sorted in among the others."""
    pick = chooser()
    extra = [spec(pick(1, ROBOT)), spec(pick(3, LAYOUT))]
    _, extra_rows = write_run(tmp_path, extra)
    rows = sorted(hand_run.rows + extra_rows, key=lambda r: r["task_index"])
    other = dict(rows[0], suite="libero_goal")  # the same index in another suite is another scenario
    other["arm_after_load"] = other["arm_after_reset"]
    r = run_script(SCRIPT, hand_run.log, "--map", write_map(tmp_path / "starts.jsonl", [other, *rows]))
    assert r.returncode == 0, r.stderr
    assert "map rows with no valid episode in this log, not analysed: 3" in lines(r.stdout)
    body = "Dropped at the start"
    assert r.stdout[r.stdout.index(body):] == hand_run.out[hand_run.out.index(body):]


def test_a_short_episode_is_counted_and_named_and_not_judged_for_a_drop(tmp_path):
    pick = chooser()
    short, other = pick(0, LANGUAGE), pick(0, LIGHT)
    eps = [spec(short, n=19, success=True, ketchup=path(19, start=(0, 2, 1.2)), shift=(0.09, 0.0)),
           spec(other, n=20, ketchup=path(20, start=(0, 2, 1.2)))]
    out = report(tmp_path, eps)
    got = section(out, "episodes shorter than 20 rows")
    assert got[0].endswith(": 1")
    assert got[1] == f"{name(short)}: 19 rows"
    assert cell("Dropped at the start (affected):", 1, 1) in out  # of the one judged
    assert name(short) not in "\n".join(section(out, "Each affected scenario"))
    assert f"{name(short)} | task 0 | ketchup_1" in "\n".join(section(out, "Moved by the reset"))  # row 0 only
    assert f"task 0: {cell('affected', 0, 1)} | unaffected no estimate (n=0)" in lines(out)
    arm = section(out, "Arm pose at row 0")
    assert any(ln.startswith(f"{LANGUAGE}: ") and "cannot tell 1/1" in ln for ln in arm)


def test_nothing_affected_is_said_and_both_groups_are_still_printed(tmp_path):
    pick = chooser()
    out = report(tmp_path, [spec(pick(2, LAYOUT)), spec(pick(2, ROBOT), success=True)])
    assert cell("Dropped at the start (affected):", 0, 2) in out
    assert section(out, "Each affected scenario")[1:] == ["none"]
    assert f"task 2: affected no estimate (n=0) | {cell('unaffected', 1, 2)}" in lines(out)


def test_invalid_rows_are_counted_and_need_no_map_row(tmp_path):
    pick = chooser()
    log, rows = write_run(tmp_path, [spec(pick(2, LAYOUT)), spec(pick(2, ROBOT), solved=True)])
    jl = log / "episodes.jsonl"
    all_rows = [json.loads(line) for line in jl.read_text().splitlines()]
    all_rows[1] |= {"valid": False, "invalid_reasons": ["solved before the policy acted"]}
    write_map(jl, all_rows)
    r = run_script(SCRIPT, log, "--map", write_map(tmp_path / "starts.jsonl", rows[:1]))
    assert r.returncode == 0, r.stderr
    assert "invalid episodes, excluded: 1 (1 x solved before the policy acted)" in lines(r.stdout)
    assert "1 valid episodes: 1 failed, 0 succeeded" in lines(r.stdout)


# --- the instrument check (P1) ------------------------------------------------------------------------------

def quiet(pick):
    return [spec(pick(0, LANGUAGE)), spec(pick(7, LIGHT), success=True), spec(pick(2, LAYOUT))]


def test_an_e1_log_with_no_affected_variant_of_those_tasks_fails_after_printing(tmp_path):
    pick = chooser()
    # A drop elsewhere (a Robot variant of task 0, a Language variant of task 2) does not satisfy it.
    eps = quiet(pick) + [spec(pick(0, ROBOT), ketchup=path(start=(0, 2, 1.2))),
                         spec(pick(2, LANGUAGE), ketchup=path(start=(0, 2, 1.2)))]
    r = analyze(tmp_path, eps)
    assert r.returncode == 1
    assert cell("affected:", 0, 2) in section(r.stdout, "INSTRUMENT CHECK")
    for title in ("Dropped at the start", "Arm pose at row 0", "E1 with and without"):
        section(r.stdout, title)  # printed before it stops
    last = r.stdout.rstrip().splitlines()[-1]
    assert "the rule, the map or the assumed MuJoCo version is WRONG" in last
    assert "no label verdict: the instrument check failed" in r.stdout


@pytest.mark.parametrize("experiment", ["E2", None])
def test_only_an_e1_log_fails_the_instrument_check(tmp_path, experiment):
    r = analyze(tmp_path, quiet(chooser()), experiment=experiment)
    assert r.returncode == 0, r.stderr
    assert cell("affected:", 0, 2) in section(r.stdout, "INSTRUMENT CHECK")
    assert "WRONG" not in r.stdout


def test_without_such_variants_the_check_says_it_cannot_run(tmp_path):
    out = report(tmp_path, [spec(chooser()(2, LAYOUT))])
    assert "affected: no estimate (n=0)" in section(out, "INSTRUMENT CHECK")
    assert any("cannot run" in ln for ln in section(out, "INSTRUMENT CHECK"))


# --- E1 without the affected scenarios ----------------------------------------------------------------------

def scored():
    """Two base tasks x two families, each with successes and failures whose three scores differ. Four of the 24
    are affected, a success and a failure among them.
    """
    pick, rng = chooser(), np.random.default_rng(5)
    eps = []
    for number, family in ((0, LANGUAGE), (0, LAYOUT), (2, LANGUAGE), (2, LAYOUT)):
        for i in range(6):
            success = i < 3
            level = int(rng.integers(1, 5)) + (0 if success else 2)
            eps.append(spec(pick(number, family), success=success, level=level, later=int(rng.integers(1, 9)),
                            drift=float(rng.random()), replan=float(rng.random())))
    for i in (0, 3, 4, 7):
        eps[i]["ketchup"] = path(start=(0, 2, 1.2))
    return eps


def monitor_numbers(out):
    """{score or timestep baseline: (headline, p, tasks interval)} and the verdict lines of analyze_monitor.py."""
    all_lines = out.splitlines()
    start = next(i for i, ln in enumerate(all_lines) if ln.startswith("  score "))
    got = {}
    for score in ("disagreement", "inconsistency", "feature_drift", "timestep"):
        fields = next(ln for ln in all_lines[start:] if ln.startswith(f"  {score:<16}")).split(maxsplit=4)
        got[score] = (fields[1], fields[2], fields[4])
    verdict = next(i for i, ln in enumerate(all_lines) if ln.startswith("VERDICT"))
    return got, [ln.strip() for ln in all_lines[verdict + 1:] if ln.strip()]


def starts_numbers(out, label):
    got = section(out, "E1 with and without")
    rows = {}
    for ln in got:
        match = re.fullmatch(rf"(\w+)\s+{label}\s+(\S+)\s+(\S+)\s+(.+)", ln)
        if match:
            rows[match[1]] = match.groups()[1:]
    i = got.index(f"{label}:", got.index("What E1's verdict code says of each set (description only):"))
    verdict = []
    for ln in got[i + 1:]:
        if ln in ("all scenarios:", "without the affected:") or ln.startswith("The gate"):
            break
        verdict.append(ln)
    return rows, verdict


def monitor(tmp_path, episodes, log):
    path_, _ = write_run(tmp_path, episodes, log=log)
    r = run_script(MONITOR, path_)
    assert r.returncode == 0, r.stderr
    return monitor_numbers(r.stdout)


def test_with_nothing_affected_the_numbers_are_analyze_monitors(tmp_path):
    eps = [e | {"ketchup": path()} for e in scored()]
    eps[0]["ketchup"] = path()
    r = analyze(tmp_path, eps)
    want = monitor(tmp_path, eps, "monitor")
    assert len(set(want[0].values())) == 4  # no two rows alike (three scores and the baseline): a mix-up shows
    assert want[0]["timestep"][0] == "0.500"  # the clock carries nothing at a matched step
    for label in ("all scenarios", "without the affected"):
        assert starts_numbers(r.stdout, label) == want, r.stdout


def test_without_the_affected_the_numbers_are_those_of_a_log_that_never_had_them(tmp_path):
    eps = scored()
    out = report(tmp_path, eps)
    everything = monitor(tmp_path, eps, "everything")
    rest = monitor(tmp_path, [e for i, e in enumerate(eps) if i not in (0, 3, 4, 7)], "rest")
    assert everything[0] != rest[0]
    assert starts_numbers(out, "all scenarios") == everything
    assert starts_numbers(out, "without the affected") == rest
    got = " ".join(section(out, "E1 with and without"))
    assert "D-11's verdict is not replaced" in got and "less power" in got
    assert "20 episodes" in got and "24 episodes" in got


def test_every_scenario_affected_leaves_what_the_existing_code_reports(tmp_path):
    pick = chooser()
    drop = path(start=(0, 2, 1.2))
    out = report(tmp_path, [spec(pick(0, LANGUAGE), ketchup=drop), spec(pick(0, LIGHT), ketchup=drop)])
    rows, verdict = starts_numbers(out, "without the affected")
    assert set(rows.values()) == {("--", "--", "no estimate")}
    assert verdict[0].startswith("pipeline check, not a verdict: 0 valid episodes")


# --- E2 -----------------------------------------------------------------------------------------------------

def test_an_e2_arm_gets_affected_and_failures_and_no_lift(tmp_path):
    _, episodes = hand()
    out = report(tmp_path, episodes, experiment="E2", arm="adversary")
    got = section(out, "E2 arm")
    assert got[0] == (f"E2 arm adversary: {cell('affected scenarios:', 4, 9)}; "
                      f"{cell('failures among them:', 3, 4)}")
    assert got[1].startswith("No lift is computed") and "chose its next batch from these outcomes" in got[1]
    assert "E1 with and without" not in out and "headline" not in out


def test_two_arms_under_one_directory_stop(tmp_path):
    pick = chooser()
    log, rows = write_run(tmp_path / "s", [spec(pick(0, LANGUAGE))], experiment="E2", log="adversary",
                          arm="adversary")
    _, more = write_run(tmp_path / "s", [spec(pick(2, LAYOUT))], experiment="E2", log="uniform", arm="uniform")
    r = run_script(SCRIPT, tmp_path / "s", "--map", write_map(tmp_path / "starts.jsonl", rows + more))
    assert r.returncode == 1 and "adversary, uniform" in r.stderr and r.stdout == ""


# --- stops --------------------------------------------------------------------------------------------------

def edit_state(log, row, col, value):
    file = sorted((log / "episodes").glob("*.npz"))[0]
    with np.load(file) as z:
        arrays = dict(z)
    arrays["state"][row, col] = value
    np.savez(file, **arrays)


def short_state(log):
    file = sorted((log / "episodes").glob("*.npz"))[0]
    with np.load(file) as z:
        arrays = dict(z)
    arrays["state"] = arrays["state"][:-1]
    np.savez(file, **arrays)


@pytest.mark.parametrize(("change", "message"), [
    (lambda rows: rows.pop(0), "1 logged scenario.*not in the map"),
    (lambda rows: rows[0].update(task_name=rows[1]["task_name"]), "another task name"),
    (lambda rows: rows[0].update(state_width=WIDTH + 1), f"says {WIDTH + 1}"),
    (lambda rows: rows[0].update(init_state_id=1), "init_state_id"),
    (lambda rows: rows[0].update(reset_seed=999), "seed"),
    (lambda rows: rows.append(dict(rows[0])), "appears twice"),
    (lambda rows: rows[0].pop("arm_after_load"), "not a start map"),
    (lambda rows: rows[1]["objects"][1].update(stored_position=[0.0, float("nan"), 0.0]), "ketchup_1"),
    (lambda rows: rows[1]["objects"][0].update(table_top=float("nan")), "moka_pot_1"),
    (lambda rows: rows[1]["arm_after_reset"].__setitem__(3, float("nan")), "arm"),
    (lambda rows: rows[1].update(arm_after_load=rows[1]["arm_after_load"][:6]), "arm"),
])
def test_a_map_that_does_not_fit_the_log_stops_before_any_output(tmp_path, change, message):
    pick = chooser()
    log, rows = write_run(tmp_path, [spec(pick(0, LANGUAGE)), spec(pick(2, LAYOUT))])
    change(rows)
    r = run_script(SCRIPT, log, "--map", write_map(tmp_path / "starts.jsonl", rows))
    assert r.returncode == 1 and r.stdout == ""
    assert re.search(message, r.stderr), r.stderr


@pytest.mark.parametrize(("change", "message"), [
    (lambda log: edit_state(log, 19, KETCHUP + 2, np.nan), "non-finite position of ketchup_1 at row 19"),
    (lambda log: edit_state(log, 0, MOKA, np.inf), "non-finite position of moka_pot_1 at row 0"),
    (lambda log: edit_state(log, 0, ARM_COLS[4], np.nan), "non-finite arm angle at row 0"),
    (short_state, "need one per step"),
])
def test_a_log_that_cannot_be_read_stops_before_any_output(tmp_path, change, message):
    log, rows = write_run(tmp_path, [spec(chooser()(0, LANGUAGE))])
    change(log)
    r = run_script(SCRIPT, log, "--map", write_map(tmp_path / "starts.jsonl", rows))
    assert r.returncode == 1 and r.stdout == ""
    assert message in r.stderr, r.stderr


def test_no_valid_episode_and_another_suite_stop(tmp_path):
    log, rows = write_run(tmp_path, [spec(chooser()(0, LANGUAGE))])
    jl = log / "episodes.jsonl"
    row = json.loads(jl.read_text())
    write_map(jl, [row | {"valid": False, "invalid_reasons": ["crashed: x"]}])
    map_file = write_map(tmp_path / "starts.jsonl", rows)
    assert "no valid episode" in run_script(SCRIPT, log, "--map", map_file).stderr
    write_map(jl, [row | {"suite": "libero_goal"}])
    assert "LIBERO-10 only" in run_script(SCRIPT, log, "--map", map_file).stderr


# --- the full E1 run ----------------------------------------------------------------------------------------

@pytest.fixture
def script():
    sys.path.insert(0, str(SCRIPT.parent))
    loaded = importlib.util.spec_from_file_location("analyze_starts", SCRIPT)
    module = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(module)
    yield module
    sys.path.remove(str(SCRIPT.parent))


def pool_rows(experiment="E1"):
    return [{"suite": s.suite, "task_index": s.registry_index, "experiment": experiment} for s in USABLE]


def test_the_full_e1_run_is_every_usable_loop_pool_scenario_marked_e1(script):
    rows = pool_rows()
    assert len(rows) == 663
    assert script.not_full_e1(rows) is None
    assert "662 of the 663" in script.not_full_e1(rows[1:])
    assert "E2" in script.not_full_e1(pool_rows("E2"))
    assert "None" in script.not_full_e1(rows[1:] + [{k: v for k, v in rows[0].items() if k != "experiment"}])
    other = rows + [{"suite": "libero_10", "task_index": 1400, "experiment": "E1"}]  # a defective id ran
    assert "1 other" in script.not_full_e1(other)


def test_on_the_full_e1_run_the_label_is_read(tmp_path):
    """All 663 usable scenarios. Every Robot variant starts in the stored pose; the Language variants of tasks
    0, 1 and 7 drop the ketchup.
    """
    drop = path(20, start=(0, 2, 1.2))
    eps = [spec(s, n=20, arm="stored" if s.family == ROBOT else "same", apart=0.5,
                ketchup=drop[:] if s.family == LANGUAGE and NUMBER[base_task(s.name)] in (0, 1, 7)
                else path(20), success=i % 7 == 0)
           for i, s in enumerate(USABLE)]
    out = report(tmp_path, eps)
    assert "663 valid episodes" in out
    got = section(out, "Arm pose at row 0")
    assert any(ln.startswith("Robot Initial States label: FALSE") and cell("nearest stored:", 208, 208) in ln
               and "unperturbed arm start" in ln for ln in got), got
    assert "judged 208 of the 208 Robot Initial States scenarios (at least 150 are needed)" in got


@pytest.mark.parametrize(("stored", "reset", "tell", "starts_with"), [
    (10, 190, 8, "Robot Initial States label: HOLDS"),
    (189, 11, 8, "Robot Initial States label: NOT SETTLED (neither pose has 95% of the judged)"),
    (149, 0, 59, "Robot Initial States label: NOT SETTLED (fewer than 150 judged)"),
])
def test_the_other_readings_of_the_label(script, capsys, stored, reset, tell, starts_with):
    arms = ["stored"] * stored + ["reset"] * reset + ["cannot tell"] * tell
    records = [{"key": ("libero_10", i), "no": 4, "family": ROBOT, "arm": arm, "apart": 0.5, "to_stored": 0.1 + i,
                "to_reset": 0.2 + i} for i, arm in enumerate(arms)]
    script.print_arm(records, None)
    out = capsys.readouterr().out
    if "HOLDS" in starts_with:
        assert cell("nearest reset:", reset, stored + reset) in out
    assert any(ln.startswith(starts_with) for ln in lines(out)), out
    listed = [ln for ln in lines(out) if ln.startswith("libero_10 task_index")]
    assert len(listed) == (len(arms) if "NOT SETTLED" in starts_with else 0)  # "back to the user with the list"
    if listed:
        assert listed[2] == ("libero_10 task_index 2 | task 4 | " + arms[2] + " | poses 0.5000 rad apart, row 0 "
                             "is 2.1000 from the stored and 2.2000 from the reset one")


# --- the map map_starts.py writes -----------------------------------------------------------------------------

def test_the_file_map_starts_writes_is_read(tmp_path, world):  # noqa: F811 - the imported fixture
    """map_starts.py on the fakes, then the analysis on its file: ketchup, which no goal names, falls."""
    s = chooser()(0, LANGUAGE)
    sc = scene()
    world.add(s.registry_index, sc, name=s.name)
    logged = states(sc, 24, seed=7)
    logged[:, 19] = REST
    logged[:3, 19] = 1.2  # the ketchup's height (column 17 + 2) in the first three rows
    rec = EpisodeRecorder(tmp_path / "log", {"experiment": "E1"}, hold=3)
    rec.start({"suite": "libero_10", "task_index": s.registry_index, "task_name": s.name, "init_state_id": 1,
               "eval_seed": 1000}, success_at_reset=False, state0=None)
    for t in range(24):
        if t == 0:
            rec.add_chunk(np.zeros((2, 40, 7)), np.ones(6))
        rec.add_step(np.zeros(7), logged[t], False)
    rec.finish()
    out_file = tmp_path / "starts.jsonl"
    assert map_starts.main([str(tmp_path / "log"), "--out", str(out_file)]) == 0

    r = run_script(SCRIPT, tmp_path / "log", "--map", out_file)

    assert r.returncode == 0, r.stderr
    assert "ketchup_1 (not named by the goal): height 1.200 m at row 0, 0.920 m at row 19" in lines(r.stdout)
