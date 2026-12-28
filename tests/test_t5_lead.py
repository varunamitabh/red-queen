"""T5/5.4, D-12: scripts/analyze_lead.py and the rules it reads from redqueen/oracle.py.

Episodes are written by the real EpisodeRecorder on real LIBERO-10 loop-pool scenarios, with scores and object
heights chosen by hand. The state is [time, moka pot (x, y, z, quaternion), plate (x, y, z, quaternion)], so
the pot's height is column 3 and the plate's column 10; the map rows have the format map_objects.py writes. A
call of level v holds 2 chunks, all 0 and all 2v, so its disagreement is v*v; inconsistency and feature drift
are 0 everywhere. A success holds the predicate on its last 3 steps (hold 3), so an episode of n steps first
touches the goal at n - 3 and is stable at n - 1. `touch` holds the predicate for too short a time to count.

In the hand-made log the 18 successes last 100 steps at level 2: every disagreement threshold is 4 and every
timestep threshold 100/520, so a level-5 call at step a alarms at a, and the timestep baseline at step 100.
"""
import contextlib
import io
import json
import random
import runpy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from redqueen.oracle import back_above, irrecoverable_step, lifts, recoveries
from redqueen.recorder import EpisodeRecorder
from redqueen.stats import wilson_interval
from test_t4_alarm import LANGUAGE, LAYOUT, LIGHT, ROBOT, ROOT, A, B, C, D, picker

SCRIPT = ROOT / "scripts" / "analyze_lead.py"
TABLE, ON_TABLE, FLOOR = 0.9, 0.95, 0.1  # the line is at 0.8
POT_Z, PLATE_Z, WIDTH = 3, 10, 15
HOLD = 3  # steps in a row the predicate must hold, so that touching the goal and succeeding differ


# --- the rules ----------------------------------------------------------------------------------------------
# Heights are float64 here, so that "exactly 10 cm" and "exactly 3 cm" are exact.

def heights(*columns):
    return np.array(columns, dtype=float).T


def test_the_rule_fires_at_the_first_step_more_than_10_cm_below_the_table_top():
    line = 0.9 - 0.10
    assert irrecoverable_step(heights([0.95, 0.85, line]), np.array([0.9])) is None  # exactly 10 cm: not yet
    assert irrecoverable_step(heights([0.95, line, np.nextafter(line, 0)]), np.array([0.9])) == 2
    assert irrecoverable_step(heights([0.95, 0.84, 0.81]), np.array([0.9])) is None  # 5 cm is not the rule
    assert irrecoverable_step(heights([0.86, 0.85]), np.array([0.96])) == 1  # 10 cm, then 11 cm below 0.96


def test_the_rule_fires_at_step_0_and_returns_0_not_nothing():
    assert irrecoverable_step(heights([0.1, 0.95]), np.array([0.9])) == 0


def test_any_goal_object_fires_the_rule_against_its_own_table_top():
    z = heights([0.95, 0.95, 0.95, 0.1], [0.43, 0.2, 0.2, 0.2])  # the second object stands on a 0.41 table
    assert irrecoverable_step(z, np.array([0.9, 0.41])) == 1
    assert irrecoverable_step(np.zeros((3, 0)), np.zeros(0)) is None  # no movable goal object


def test_back_above_reports_one_objects_fall_and_return():
    assert back_above(np.array([0.95, 0.1, 0.1, 0.9 - 0.10, 0.1]), 0.9) == (1, 3)  # the line counts as back
    assert back_above(np.array([0.95, 0.1, 0.1]), 0.9) is None
    assert back_above(np.array([0.95, 0.85, 0.95]), 0.9) is None  # never below the line
    assert back_above(np.array([0.95, 0.1, 0.95, 0.1, 0.95]), 0.9) == (1, 2)  # the first return, of two


def path(n, *raised, z0=0.0, by=0.1):
    """n heights at z0, raised by `by` over each (first, last) span, both steps included."""
    z = np.full(n, z0)
    for first, last in raised:
        z[first:last + 1] = z0 + by
    return z


def test_a_lift_takes_10_steps_in_a_row_3_cm_above_the_first_height():
    assert lifts(path(40, (5, 13))) == []  # 9 steps
    assert lifts(path(40, (5, 14))) == [(5, 14)]  # 10
    assert lifts(path(40, (5, 14), by=0.03)) == [(5, 14)]  # exactly 3 cm
    assert lifts(path(40, (5, 14), by=np.nextafter(0.03, 0))) == []
    assert lifts(path(40, (5, 14), by=0.02)) == []
    assert lifts(path(40, (30, 39), z0=0.5)) == [(30, 39)]  # relative to step 0, and still going at the end
    assert lifts(path(40, (31, 39))) == []
    assert lifts(path(40, (5, 9), (11, 15))) == []  # not in a row
    assert lifts(path(40, (5, 39))) == [(5, 39)]  # relative to step 0, also when raised most of the episode


def test_an_object_that_first_goes_lower_is_still_measured_from_its_step_0_height():
    z = np.full(60, 0.5)
    z[5:15] = 0.45  # 5 cm lower, then back where it was: that is not a lift
    assert lifts(z) == []
    z[30:40] = 0.54
    assert lifts(z) == [(30, 39)]


def test_a_lift_is_measured_from_step_0_not_from_step_1():
    z = path(40, (5, 14), by=0.04)
    z[1] = 0.02  # 4 cm above step 0, but only 2 cm above step 1
    assert lifts(z) == [(5, 14)]
    z = path(40, (5, 14), by=0.04)
    z[0] = 0.02  # 2 cm above step 0, but 4 cm above step 1
    assert lifts(z) == []


def test_a_recovery_is_the_steps_between_two_lifts_of_one_object():
    assert recoveries(path(60, (10, 19), (30, 44))) == [(20, 29)]  # 10 steps between them
    assert recoveries(path(60, (10, 19))) == []  # one lift, ended
    assert recoveries(path(60, (10, 19), (30, 38))) == []  # the second is 9 steps: no lift follows
    assert recoveries(path(60, (10, 19), (50, 59))) == [(20, 49)]  # the second still going at the end
    assert recoveries(path(60, (10, 19), (22, 26), (30, 44))) == [(20, 29)]  # a short rise is part of the gap
    assert recoveries(path(80, (10, 19), (21, 30), (50, 60))) == [(20, 20), (31, 49)]


# --- hand-made logs -----------------------------------------------------------------------------------------

def spans(n, base=ON_TABLE, **changes):
    """Heights of one object: `base`, then {value: [(first, last), ...]} overrides given as low=, high=."""
    z = np.full(n, base)
    for name, value in (("low", FLOOR), ("high", 1.1)):
        for first, last in changes.get(name, []):
            z[first:last + 1] = value
    return z


def ep(part, family, n=200, success=False, calls=(), pot=None, plate=None, off=False, table=TABLE,
       touch=None):
    """One episode: `calls` are (step, level) pairs on top of a level-2 call at step 0. `touch` is a
    (first, last) span, shorter than the hold, over which the predicate is also true.
    """
    assert touch is None or touch[1] - touch[0] + 1 < HOLD
    return {"part": part, "family": family, "n": n, "success": success, "calls": {0: 2, **dict(calls)},
            "pot": spans(n) if pot is None else pot, "plate": spans(n) if plate is None else plate,
            "off": off, "table": table, "touch": touch}


def alarm(step):
    return ((step, 5),)


def fall(n, at):
    return spans(n, low=[(at, n - 1)])


def successes(part=A, family=LAYOUT, count=9, **extra):
    return [ep(part, family, n=100, success=True, **extra) for _ in range(count)]


def hand_plan(early=12, silent=15, one=True):
    """31 irrecoverable failures with the defaults. Disagreement warns the `early` ones (leads 120, 118, ...)
    and the `one` (lead 1); same-step and later alarms and the plate's fall come too late; the silent ones
    have none.
    """
    out = successes(A, LAYOUT) + successes(B, ROBOT)
    out += [ep(A, ROBOT, calls=alarm(30 + 2 * i), pot=fall(200, 150)) for i in range(early)]
    out += [ep(B, LAYOUT, calls=alarm(150), pot=fall(200, 150)),
            ep(B, LAYOUT, calls=alarm(160), pot=fall(200, 150))]
    if one:
        out += [ep(B, LAYOUT, calls=alarm(149), pot=fall(200, 150))]
    out += [ep(C, ROBOT, pot=fall(200, 60 + i)) for i in range(silent)]
    out += [ep(C, LAYOUT, calls=alarm(40), pot=fall(200, 170), plate=fall(200, 30))]  # the plate falls first
    out += [ep(C, LAYOUT, calls=alarm(10)), ep(A, ROBOT), ep(B, LAYOUT)]  # never shown irrecoverable
    return out


def write_run(root, episodes):
    """Writes the log under root/log and the map beside it; returns (log dir, map path, map rows)."""
    rec = EpisodeRecorder(root / "log", {"run_tag": "t"}, hold=HOLD)
    pick, rows = picker(), []
    for e in episodes:
        scen = pick(e["part"], e["family"])
        meta = {"suite": scen.suite, "task_index": scen.registry_index, "task_name": scen.name}
        rec.start(meta, success_at_reset=False, state0=np.zeros(WIDTH))
        for t in range(e["n"]):
            if t in e["calls"]:
                chunks = np.zeros((2, 400, 7))
                chunks[1] = 2 * e["calls"][t]
                rec.add_chunk(chunks, np.ones(6))
            state = np.zeros(WIDTH)
            state[0], state[POT_Z], state[PLATE_Z] = t / 20, e["pot"][t], e["plate"][t]
            touched = e["touch"] is not None and e["touch"][0] <= t <= e["touch"][1]
            rec.add_step(np.zeros(7), state, touched or (e["success"] and t >= e["n"] - HOLD))
        rec.finish()
        objects = [{"name": name, "column": column, "table_top": e["table"], "off_at_start": e["off"]}
                   for name, column in (("moka_pot_1", POT_Z - 2), ("plate_1", PLATE_Z - 2))]
        rows.append({**meta, "state_width": WIDTH, "goal": [["On", "moka_pot_1", "plate_1"]],
                     "objects": objects})
    write_map(root / "map.jsonl", rows)
    return root / "log", root / "map.jsonl", rows


def write_map(file, rows):
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run(log, map_path):
    out, err, code = io.StringIO(), "", 0
    argv, sys.argv = sys.argv, [str(SCRIPT), str(log), "--map", str(map_path)]
    sys.path.insert(0, str(SCRIPT.parent))  # what `python scripts/analyze_lead.py` does by itself
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(SCRIPT), run_name="__main__")
    except SystemExit as e:
        if e.code:
            code, err = 1, str(e.code)
    finally:
        sys.argv = argv
        sys.path.remove(str(SCRIPT.parent))
    return SimpleNamespace(returncode=code, stdout=out.getvalue(), stderr=err)


def report(root, episodes):
    log, map_path, _ = write_run(root, episodes)
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.fixture(scope="module")
def hand_run(tmp_path_factory):
    log, map_path, rows = write_run(tmp_path_factory.mktemp("hand"), hand_plan())
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    return SimpleNamespace(log=log, map=map_path, rows=rows, out=r.stdout)


def cell(label, k, n):
    lo, hi = wilson_interval(k, n)
    return f"{label} {k}/{n} {100 * k / n:.0f}% ({100 * lo:.0f}..{100 * hi:.0f}%)"


def block(out, title, name, count=6):
    """The `count` stripped lines under `name` in the section whose first line starts with `title`."""
    lines = out.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith(title)), None)
    assert start is not None, f"no line starts with {title!r} in:\n{out}"
    i = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == name)
    return [ln.strip() for ln in lines[i + 1:i + 1 + count]]


def under(out, title, count):
    lines = out.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith(title)), None)
    assert start is not None, f"no line starts with {title!r} in:\n{out}"
    return [ln.strip() for ln in lines[start + 1:start + 1 + count]]


def lead_block(warned, late, never, not_judged, n, lead, false_alarms, successes_n, not_judged_ok=0):
    return [cell("warned before it:", warned, n), cell("warned too late:", late, n),
            cell("never warned:", never, n), cell("not judged (no threshold):", not_judged, n), lead,
            f"{cell('false alarms:', false_alarms, successes_n)}; successes not judged: {not_judged_ok}"]


@pytest.mark.parametrize("row", ["unseen task", "seen task"])
def test_lead_times_match_the_hand_count(hand_run, row):
    title = f"Lead time, {row}"
    # 13 leads: 1 and 98, 100, ..., 120.
    assert block(hand_run.out, title, "disagreement") == lead_block(
        13, 3, 15, 0, 31, "lead in steps, among those warned: median 108 (1..120)", 0, 18)
    # The baseline alarms at step 100: before the falls at step 150 (15 of them), after those at 30, 60..74.
    assert block(hand_run.out, title, "timestep") == lead_block(
        15, 16, 0, 0, 31, "lead in steps, among those warned: median 50 (50..50)", 0, 18)
    for name in ("inconsistency", "feature_drift"):  # 0 everywhere: nothing is ever above the threshold
        assert block(hand_run.out, title, name) == lead_block(
            0, 0, 31, 0, 31, "no median lead: 0 warned, fewer than 10", 0, 18)


def rows_differ_plan():
    """A: 9 successes, 2 of them peaking at 36. B: 30 successes, one peaking at 9. Failures: 15 of B warned at
    step 40 (level 5, disagreement 25), 15 of C at step 20; all fall at step 150.

    Unseen task: B's threshold is A's (36), so B's failures are never warned; C's and A's are 4. Seen task:
    each fold is calibrated on at least 35 of the 39 successes, so its threshold is 4 or 9 however they are
    dealt, and
    4 where the success peaking at 9 is held out. Every failure is warned.
    """
    out = successes(A, LAYOUT, count=7) + successes(A, LAYOUT, count=2, calls=((5, 6),))
    out += successes(B, LAYOUT, count=17) + successes(B, LAYOUT, count=1, calls=((5, 3),))
    out += successes(B, ROBOT, count=12)
    out += [ep(B, family, calls=alarm(40), pot=fall(200, 150))
            for family, count in ((ROBOT, 5), (LANGUAGE, 10)) for _ in range(count)]
    return out + [ep(C, ROBOT, calls=alarm(20), pot=fall(200, 150)) for _ in range(15)]


def test_each_row_prints_its_own_alarms(tmp_path):
    out = report(tmp_path, rows_differ_plan())
    assert block(out, "Lead time, unseen task", "disagreement") == lead_block(
        15, 0, 15, 0, 30, "lead in steps, among those warned: median 130 (130..130)", 2, 39)
    assert block(out, "Lead time, seen task", "disagreement") == lead_block(
        30, 0, 0, 0, 30, "lead in steps, among those warned: median 120 (110..130)", 3, 39)


def test_medians_of_an_even_count_keep_their_half(tmp_path):
    fails = [ep(A, ROBOT, calls=alarm(30 + i), pot=fall(200, 150)) for i in range(10)]  # leads 120..111
    fails += [ep(C, ROBOT, pot=fall(200, 60 + i)) for i in range(10)]
    fails += [ep(C, LANGUAGE, pot=fall(200, 100 + i)) for i in range(10)]
    out = report(tmp_path, successes(A) + successes(B, ROBOT) + fails)
    assert block(out, "Lead time, unseen task", "disagreement")[4] == (
        "lead in steps, among those warned: median 115.5 (111..120)")
    assert f"{cell('Language Instructions:', 10, 10)}; step median 104.5 (100..109)" in out
    assert f"{cell('Robot Initial States:', 20, 20)}; step median 109.5 (60..150)" in out


def test_the_unseen_task_table_comes_first_and_the_counts_before_it(hand_run):
    out = hand_run.out
    order = [out.index(s) for s in ("Validity of the rule", "Failures with an irrecoverable step: ",
                                    "Lead time, unseen task", "Lead time, seen task",
                                    "Irrecoverable failures by family", "Recovery time")]
    assert order == sorted(order)
    assert cell("Failures with an irrecoverable step:", 31, 34) in out
    assert cell("never shown irrecoverable, no lead time:", 3, 34) in out
    assert "out of reach, toppled or wedged" in out and "doors, drawers and knobs" in out
    assert "that succeeded after the rule fired: 0\n" in out


def test_irrecoverable_failures_by_family_and_base_task_with_their_steps(hand_run):
    # Layout: B's three falls at 150 and C's plate at 30, of 6 failures; Robot: 12 at 150, 15 at 60..74, of
    # 28.
    # C's base task: the plate at 30 and the 15 at 60..74, an even count with a median of 66.5.
    assert under(hand_run.out, "Irrecoverable failures by family", 8) == [
        "by family",
        f"{cell('Objects Layout:', 4, 6)}; step median 150 (30..150)",
        f"{cell('Robot Initial States:', 27, 28)}; step median 73 (60..150)",
        "by base task",
        f"{cell('put both moka pots on the stove:', 3, 4)}; step median 150 (150..150)",
        cell("put the yellow and white mug in the microwave and close it:", 16, 17)
        + "; step median 66.5 (30..74)",
        f"{cell('turn on the stove and put the moka pot on it:', 12, 13)}; step median 150 (150..150)",
        ""]


def test_the_left_out_count_is_printed_when_it_is_zero(hand_run):
    assert ("left out, a goal object off at the start (D-12): 0 of 52 valid episodes "
            "(0 failed, 0 succeeded)\n") in hand_run.out
    assert "map rows with no valid episode in this log, not analysed: 0\n" in hand_run.out


def test_shuffling_the_maps_rows_changes_nothing(hand_run, tmp_path):
    rows = list(hand_run.rows)
    random.Random(0).shuffle(rows)
    assert rows != hand_run.rows
    write_map(tmp_path / "map.jsonl", rows)
    r = run(hand_run.log, tmp_path / "map.jsonl")
    assert r.returncode == 0, r.stderr
    assert r.stdout.replace(str(tmp_path / "map.jsonl"), str(hand_run.map)) == hand_run.out


# --- scenarios off at the start -----------------------------------------------------------------------------

def off_pair(failure=(C, LIGHT), success=(A, LIGHT)):
    """A failure whose pot lies on the floor and a success likewise, each with two lifts from there. Kept
    in, the failure would add an irrecoverable step at 0 and a recovery, and the success would break the
    validity rule.
    """
    def pot(n):
        return spans(n, base=FLOOR, high=[(20, 39), (60, 89)])

    return [ep(*failure, calls=alarm(20), pot=pot(200), off=True),
            ep(*success, n=100, success=True, pot=pot(100), off=True)]


def left_out_indices(rows):
    return sorted(r["task_index"] for r in rows if r["objects"][0]["off_at_start"])


# Where the left-out two sort among hand_plan's scenarios by registry index, the order the script reads them
# in. Sorting first or in the middle, they shift every later episode's place among the kept ones against its
# place among all of them; sorting last, they shift none.
PLACES = {"first": ((A, ROBOT), (A, ROBOT)), "middle": ((B, ROBOT), (B, ROBOT)),
          "last": ((C, LIGHT), (A, LIGHT))}


@pytest.mark.parametrize("place", PLACES)
def test_off_at_start_episodes_change_no_figure_and_are_named(hand_run, tmp_path, place):
    pair = off_pair(*PLACES[place])
    # Listed first, so that each takes the lowest free index of its task and family.
    log, map_path, rows = write_run(tmp_path, pair + hand_plan())
    off, rest = left_out_indices(rows), sorted(r["task_index"] for r in rows[2:])
    before = [sum(i < j for i in rest) for j in off]  # kept scenarios that sort before each left-out one
    assert {"first": before == [0, 0], "middle": all(0 < b < len(rest) for b in before),
            "last": before == [len(rest)] * 2}[place], (off, rest)
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    out = r.stdout

    def figures(text):
        return text[text.index("analysed below:"):]

    assert figures(out) == figures(hand_run.out)
    assert "54 valid episodes: 35 failed, 19 succeeded\n" in out
    assert "map rows with no valid episode in this log, not analysed: 0\n" in out  # left out is not unused
    assert ("left out, a goal object off at the start (D-12): 2 of 54 valid episodes "
            "(1 failed, 1 succeeded)\n") in out
    assert "analysed below: 52 episodes: 34 failed, 18 succeeded\n" in out
    named = under(out, "left out, a goal object off at the start", 2)
    assert all(ln.startswith("left out: libero_10 task_index ") and ln.endswith(": moka_pot_1, plate_1")
               for ln in named)
    assert [int(ln.split("task_index ")[1].split()[0]) for ln in named] == off
    for word in ("(failed)", "(succeeded)"):
        assert sorted(word in ln for ln in named) == [False, True]


def mixed_plan():
    """Thresholds, alarms, tasks, families and fall steps that differ along the index order, the left-out two
    first.

    In index order: the left-out two (D, Robot); 10 failures of A (Robot); 10 of B and then B's 5 successes
    (Robot); 7 failures of C (Robot); 10 of B (Language); A's 9 successes (Layout). The successes that are not
    judged, A's, sort last and the judged ones well before them.

    Unseen-task disagreement thresholds. A's is fitted on B's 5 successes and D's left-out one, too few: A is
    not judged. B's is 4, from A's 9 and D's one. C's is 25, from those 15, where B's two level-5 peaks are
    the top 2.
    """
    off = off_pair((D, ROBOT), (D, ROBOT))
    a = [ep(A, ROBOT, calls=alarm(10), pot=fall(200, 100 + i)) for i in range(10)]  # not judged
    b = [ep(B, ROBOT, calls=alarm(30 + 2 * i), pot=fall(200, 150)) for i in range(10)]  # leads 120, ..., 102
    c = [ep(C, ROBOT, calls=((20, 6),), pot=fall(200, 120)) for _ in range(3)]  # 36 > 25: warned, lead 100
    c += [ep(C, ROBOT, calls=alarm(20), pot=fall(200, 130)) for _ in range(2)]  # 25 is not above 25: never
    c += [ep(C, ROBOT, calls=((20, 6),)) for _ in range(2)]  # alarmed, never shown irrecoverable
    b += [ep(B, LANGUAGE, calls=alarm(170), pot=fall(200, 160 + i)) for i in range(4)]  # too late
    b += [ep(B, LANGUAGE, pot=fall(200, 164 + i)) for i in range(6)]  # never
    ok = successes(A, LAYOUT) + successes(B, ROBOT, count=2, calls=alarm(5)) + successes(B, ROBOT, count=3)
    return off + a + b + c + ok


def test_a_left_out_scenario_that_sorts_first_moves_no_episodes_threshold_alarm_or_group(tmp_path):
    log, map_path, rows = write_run(tmp_path, mixed_plan())
    assert left_out_indices(rows) == sorted(r["task_index"] for r in rows)[:2]
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert cell("Failures with an irrecoverable step:", 35, 37) in out
    # 35 = 10 not judged; 13 warned (leads 100 x3, 102..120 in twos); 4 too late; 8 never. False alarms: B's
    # 2 of its 5 successes; A's 9 are not judged.
    assert block(out, "Lead time, unseen task", "disagreement") == lead_block(
        13, 4, 8, 10, 35, "lead in steps, among those warned: median 108 (100..120)", 2, 5, 9)
    assert under(out, "Irrecoverable failures by family", 7) == [
        "by family",
        f"{cell('Language Instructions:', 10, 10)}; step median 164.5 (160..169)",
        f"{cell('Robot Initial States:', 25, 27)}; step median 120 (100..150)",
        "by base task",
        f"{cell('put both moka pots on the stove:', 20, 20)}; step median 155 (150..169)",
        cell("put the yellow and white mug in the microwave and close it:", 5, 7)
        + "; step median 120 (120..130)",
        f"{cell('turn on the stove and put the moka pot on it:', 10, 10)}; step median 104.5 (100..109)"]


def test_a_goal_touched_but_not_held_is_a_failure(tmp_path):
    """The predicate is true for 2 steps, one short of the hold: not a success, also after the rule fired."""
    fell = ep(C, ROBOT, calls=alarm(20), pot=fall(200, 150), touch=(160, 161))
    plan = successes(A) + successes(B, ROBOT) + [fell, ep(C, ROBOT, touch=(50, 51))]
    log, map_path, _ = write_run(tmp_path, plan)
    logged = [json.loads(ln) for ln in (log / "episodes.jsonl").read_text().splitlines()[-2:]]
    assert [(ln["success"], ln["first_success_step"], ln["stable_step"]) for ln in logged] == [
        (False, 160, None), (False, 50, None)]
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    assert "20 valid episodes: 2 failed, 18 succeeded\n" in r.stdout
    assert "that succeeded after the rule fired: 0\n" in r.stdout
    assert cell("Failures with an irrecoverable step:", 1, 2) in r.stdout
    assert under(r.stdout, "  successes, n=18", 1) == [cell("with at least one recovery:", 0, 18)]
    assert under(r.stdout, "  failures, n=2", 1) == [cell("with at least one recovery:", 0, 2)]


def test_one_flagged_object_leaves_the_whole_scenario_out(tmp_path):
    log, map_path, rows = write_run(tmp_path, hand_plan())
    rows[18]["objects"][1]["off_at_start"] = True  # the plate only, of the first early failure
    write_map(map_path, rows)
    out = run(log, map_path).stdout
    assert "(D-12): 1 of 52 valid episodes (1 failed, 0 succeeded)" in out
    assert f"task_index {rows[18]['task_index']} (failed) {rows[18]['task_name']}: plate_1\n" in out
    assert cell("Failures with an irrecoverable step:", 30, 33) in out


def fit_plan(off=False, tenth=None):
    """A's 9 successes set B's unseen-task threshold at 4; one more, peaking at 36, moves it to 36. `off` says
    whether that tenth success is off at the start; `tenth` is another episode to put in its place.
    """
    peaking = tenth or ep(A, LAYOUT, n=100, success=True, calls=((5, 6),), off=off)
    fails = [ep(B, family, calls=alarm(20), pot=fall(200, 150))
             for family, count in ((ROBOT, 15), (LANGUAGE, 10), (LAYOUT, 5)) for _ in range(count)]
    return successes() + [peaking] + fails + successes(B, LAYOUT)


def test_a_left_out_success_stays_in_the_alarm_fit(tmp_path):
    out = report(tmp_path, fit_plan(off=True))
    assert block(out, "Lead time, unseen task", "disagreement")[:3] == [
        cell("warned before it:", 0, 30), cell("warned too late:", 0, 30), cell("never warned:", 30, 30)]
    # ... and is not among the false alarms: 0 of the 18 other successes, the threshold of A's being 4.
    assert block(out, "Lead time, unseen task", "disagreement")[5].startswith(cell("false alarms:", 0, 18))


@pytest.fixture
def alarms(monkeypatch):
    """analyze_monitor, with every result of its held_out_results that a script asks for kept in `seen`."""
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        import analyze_monitor
    finally:
        sys.path.remove(str(SCRIPT.parent))
    real, seen = analyze_monitor.held_out_results, []

    def spy(*args):
        seen.append(real(*args))
        return seen[-1]

    monkeypatch.setattr(analyze_monitor, "held_out_results", spy)
    return SimpleNamespace(module=analyze_monitor, real=real, seen=seen)


def assert_same_alarms(*results):
    assert all(r.keys() == results[0].keys() for r in results)
    for key, arrays in results[0].items():
        for other in results[1:]:
            for first, second in zip(arrays, other[key], strict=True):
                np.testing.assert_array_equal(first, second)


def test_the_alarms_are_those_of_analyze_monitor_with_or_without_the_exclusion(tmp_path, alarms):
    log, map_path, rows = write_run(tmp_path, fit_plan(off=True))
    assert run(log, map_path).returncode == 0
    for row in rows:
        for o in row["objects"]:
            o["off_at_start"] = False
    write_map(map_path, rows)
    assert run(log, map_path).returncode == 0
    monitor = alarms.module
    episodes = monitor.load_run(log)[0]
    failed = np.array([not e["row"]["success"] for e in episodes])
    direct = alarms.real(episodes, failed, monitor.tasks_and_families(episodes)[0], 0.1)
    assert len(alarms.seen) == 2
    assert_same_alarms(direct, *alarms.seen)


def test_the_monitor_never_sees_the_state(tmp_path, alarms):
    """The same chunks with every height changed give the same alarms: only the rule reads the state."""
    changed = hand_plan()
    for e in changed:
        e["pot"] = e["plate"] = np.full(e["n"], 1.3)
    for name, episodes in (("as planned", hand_plan()), ("changed", changed)):
        (tmp_path / name).mkdir()
        out = report(tmp_path / name, episodes)
    assert cell("Failures with an irrecoverable step:", 0, 34) in out
    assert len(alarms.seen) == 2
    assert_same_alarms(*alarms.seen)


def test_a_touched_only_failure_is_not_among_the_successes_the_threshold_is_fitted_on(tmp_path, alarms):
    """A's tenth episode peaks at 36 and holds the goal for 2 steps, one short of the hold. It is a failure, so
    every unseen-task threshold is that of 9 successes at level 2. Taken as a success for having touched the
    goal, it would raise B's to 36, and B's 30 failures, alarmed at level 5, would never be warned.
    """
    touched = ep(A, LAYOUT, calls=((5, 6),), touch=(50, 51))
    log, map_path, _ = write_run(tmp_path, fit_plan(tenth=touched))
    logged = json.loads((log / "episodes.jsonl").read_text().splitlines()[9])
    assert (logged["success"], logged["first_success_step"], logged["stable_step"]) == (False, 50, None)
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    thr, n_cal, _ = alarms.seen[0][("disagreement", "unseen task")]
    assert set(n_cal) == {9} and set(thr) == {4.0}  # A is fitted on B's 9 successes, B on A's 9
    for row in ("unseen task", "seen task"):
        for name, lead in (("disagreement", 130), ("timestep", 50)):
            assert block(r.stdout, f"Lead time, {row}", name) == lead_block(
                30, 0, 0, 0, 30, f"lead in steps, among those warned: median {lead} ({lead}..{lead})", 0, 18)
    assert "49 valid episodes: 31 failed, 18 succeeded\n" in r.stdout


# --- not judged, and the limits of 5.5 ----------------------------------------------------------------------

def test_not_judged_is_kept_apart_from_never_warned(tmp_path):
    fails = [ep(A, ROBOT, pot=fall(200, 150)) for _ in range(10)]  # no success outside A: no threshold
    fails += [ep(B, family, pot=fall(200, 150)) for family in (ROBOT, LANGUAGE) for _ in range(10)]  # A's 9
    out = report(tmp_path, successes() + fails)
    assert block(out, "Lead time, unseen task", "disagreement") == [
        cell("warned before it:", 0, 30), cell("warned too late:", 0, 30), cell("never warned:", 20, 30),
        cell("not judged (no threshold):", 10, 30), "no median lead: 0 warned, fewer than 10",
        "false alarms: no estimate (n=0); successes not judged: 9"]


@pytest.mark.parametrize("silent, total", [(13, 29), (14, 30)])
def test_fewer_than_30_irrecoverable_failures_is_too_few_to_judge(tmp_path, silent, total):
    out = report(tmp_path, hand_plan(silent=silent))
    assert cell("Failures with an irrecoverable step:", total, total + 3) in out
    assert ("TOO FEW TO JUDGE (PLAN 5.5)" in out) == (total == 29)
    assert ("have an irrecoverable step (29)." in out) == (total == 29)
    assert ("Lead time, unseen task" in out) == (total == 30)
    assert ("warned before it:" in out) == (total == 30)
    assert "Irrecoverable failures by family" in out and "Recovery time" in out


@pytest.mark.parametrize("early, line", [(9, "no median lead: 9 warned, fewer than 10"),
                                         (10, "lead in steps, among those warned: median 111 (102..120)")])
def test_a_median_lead_needs_10_warned_failures(tmp_path, early, line):
    out = report(tmp_path, hand_plan(early=early, silent=18, one=False))
    assert block(out, "Lead time, unseen task", "disagreement")[4] == line


def test_no_irrecoverable_failure_at_all(tmp_path):
    out = report(tmp_path, successes(A) + successes(B, ROBOT) + [ep(C, ROBOT, calls=alarm(20))])
    assert cell("Failures with an irrecoverable step:", 0, 1) in out
    assert "TOO FEW TO JUDGE" in out and "warned before it" not in out
    assert f"{cell('Robot Initial States:', 0, 1)}; step: none" in out


def violating(kind):
    n = 200 if kind == "back" else 100
    if kind == "success":  # the pot is below from step 40 on, and the episode still ends in stable success
        return ep(A, LIGHT, n=n, success=True, pot=fall(n, 40))
    if kind == "success_at_0":  # below from step 0 on
        return ep(A, LIGHT, n=n, success=True, pot=fall(n, 0))
    # back at the line (z 0.8 as float32 is not below it) at step 50
    z = spans(n, low=[(40, 49)])
    z[50] = TABLE - 0.10
    z[51:] = FLOOR
    return ep(C, LIGHT, pot=z)


@pytest.mark.parametrize("kind, line", [
    ("back", "(failed) {name}: moka_pot_1 below the line at step 40, back above it at step 50"),
    ("success",
     "(succeeded) {name}: the rule fired at step 40, and the episode reached stable success at step 99"),
    ("success_at_0",
     "(succeeded) {name}: the rule fired at step 0, and the episode reached stable success at step 99")])
def test_a_broken_rule_names_the_episode_and_reports_no_lead_time(tmp_path, kind, line):
    log, map_path, rows = write_run(tmp_path, hand_plan() + [violating(kind)])
    out = run(log, map_path).stdout
    assert "that succeeded after the rule fired: 1\n" in out
    assert (f"libero_10 task_index {rows[-1]['task_index']} "
            + line.format(name=rows[-1]["task_name"]) + "\n") in out
    assert "NO LEAD TIME IS REPORTED: the rule is wrong (PLAN 5.5)." in out
    for withheld in ("Lead time, ", "warned before it", "lead in steps", "irrecoverable step:", "TOO FEW",
                     "Irrecoverable failures by family", "false alarms"):
        assert withheld not in out, withheld
    assert "Recovery time" in out  # it does not rest on the rule


def test_every_return_of_every_goal_object_is_listed_and_episodes_are_counted(tmp_path):
    plate_only = ep(C, LIGHT, plate=spans(200, base=0.45, low=[(70, 79)]))  # on its own table, at 0.41
    both = ep(C, LIGHT, pot=spans(200, low=[(40, 49)]), plate=spans(200, low=[(60, 64)]))
    log, map_path, rows = write_run(tmp_path, hand_plan() + [plate_only, both, violating("success")])
    rows[-3]["objects"][1]["table_top"] = 0.41  # against the pot's table the plate would never come back
    write_map(map_path, rows)
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    assert "that succeeded after the rule fired: 3\n" in r.stdout

    def line(row, outcome, what):
        return f"libero_10 task_index {row['task_index']} ({outcome}) {row['task_name']}: {what}"

    listed = under(r.stdout, "Validity of the rule", 5)
    assert sorted(listed[:4]) == sorted([
        line(rows[-3], "failed", "plate_1 below the line at step 70, back above it at step 80"),
        line(rows[-2], "failed", "moka_pot_1 below the line at step 40, back above it at step 50"),
        line(rows[-2], "failed", "plate_1 below the line at step 60, back above it at step 65"),
        line(rows[-1], "succeeded",
             "the rule fired at step 40, and the episode reached stable success at step 99")])
    assert listed[4].startswith("NO LEAD TIME IS REPORTED")


# --- recovery -----------------------------------------------------------------------------------------------

def test_recovery_time_of_successes_and_failures(tmp_path):
    plain = successes(B, ROBOT, count=7)
    one = ep(A, LAYOUT, n=100, success=True, pot=spans(100, high=[(10, 19), (30, 44)]))  # 10 steps between
    both = ep(A, LAYOUT, n=100, success=True,  # gaps 20..39 and 25..34, the second inside the first
              pot=spans(100, high=[(10, 19), (40, 49)]), plate=spans(100, high=[(15, 24), (35, 60)]))
    nine = ep(A, LAYOUT, n=100, success=True, pot=spans(100, high=[(10, 18), (30, 44)]))
    twice = ep(C, ROBOT, pot=spans(200, high=[(10, 19), (30, 39), (80, 99)]))  # gaps of 10 and 40
    out = report(tmp_path, plain + [one, both, nine, twice, ep(C, ROBOT)])
    assert under(out, "  successes, n=10", 4) == [
        cell("with at least one recovery:", 2, 10),
        "recoveries: 3, mean 0.30 per episode (0..2)",
        "length in steps: median 10 (10..20)",
        "share of the steps to success spent between lifts: 30 of 1000 steps, 3.0%"]
    assert under(out, "  failures, n=2", 3) == [
        cell("with at least one recovery:", 1, 2),
        "recoveries: 2, mean 1.00 per episode (0..2)",
        "length in steps: median 25 (10..40)"]


def test_recovery_of_successes_of_unequal_length_that_all_recovered(tmp_path):
    short = ep(A, LAYOUT, n=100, success=True,  # gaps of 10 and 11 steps: 21 of 100
               pot=spans(100, high=[(10, 19), (30, 44), (56, 69)]))
    longer = ep(A, LAYOUT, success=True, pot=spans(200, high=[(10, 19), (50, 69), (90, 99)]))  # 30, 20 of 200
    out = report(tmp_path, [short, longer])
    assert under(out, "  successes, n=2", 4) == [
        cell("with at least one recovery:", 2, 2),
        "recoveries: 4, mean 2.00 per episode (2..2)",
        "length in steps: median 15.5 (10..30)",
        "share of the steps to success spent between lifts: 71 of 300 steps, 23.7%"]  # pooled, not a mean
    assert under(out, "  failures, n=0", 1) == ["no failure to describe"]


def test_recovery_with_nothing_to_count(tmp_path):
    out = report(tmp_path, [ep(C, ROBOT), ep(C, ROBOT)])
    assert under(out, "  successes, n=0", 1) == ["no success to describe"]
    assert under(out, "  failures, n=2", 3) == [
        cell("with at least one recovery:", 0, 2), "recoveries: 0, mean 0.00 per episode (0..0)",
        "length in steps: none"]


def test_an_off_at_start_episode_counts_in_no_recovery_figure(tmp_path):
    lifted = spans(200, base=FLOOR, high=[(20, 39), (60, 89)])
    out = report(tmp_path, [ep(C, ROBOT), ep(C, ROBOT, pot=lifted, off=True)])
    assert under(out, "  failures, n=1", 2)[1] == "recoveries: 0, mean 0.00 per episode (0..0)"


def test_the_table_top_is_read_per_scenario_from_the_map(tmp_path):
    low_table = ep(C, ROBOT, table=0.41, pot=spans(200, base=0.45, low=[(120, 199)]),
                   plate=spans(200, base=0.43))
    out = report(tmp_path, [low_table])
    assert f"{cell('Robot Initial States:', 1, 1)}; step median 120 (120..120)" in out


# --- map rows and stops -------------------------------------------------------------------------------------

@pytest.fixture
def small(tmp_path):
    return write_run(tmp_path, successes() + [ep(B, ROBOT, pot=fall(200, 150)), ep(C, ROBOT)])


def stopped(log, map_path, *parts):
    r = run(log, map_path)
    assert r.returncode == 1 and r.stdout == "", r.stdout
    for part in parts:
        assert str(part) in r.stderr, r.stderr
    return r.stderr


def test_a_logged_scenario_missing_from_the_map_stops_it(small):
    log, map_path, rows = small
    write_map(map_path, rows[:9] + rows[10:])
    stopped(log, map_path, "1 logged scenario", "not in the map",
            f"libero_10 task_index {rows[9]['task_index']}")


def test_the_join_is_by_suite_and_index_never_by_position(small):
    log, map_path, rows = small
    rows[9] = {**rows[9], "suite": "libero_90"}  # same index, same position, another suite
    write_map(map_path, rows)
    stopped(log, map_path, "not in the map", f"libero_10 task_index {rows[9]['task_index']}")


def test_map_rows_without_a_logged_episode_are_counted_and_named(small):
    log, map_path, rows = small
    write_map(map_path, rows + [{**rows[0], "task_index": 999999}])
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    assert ("map rows with no valid episode in this log, not analysed: 1\n  libero_10 task_index 999999\n"
            in r.stdout)


@pytest.mark.parametrize("change, words", [
    (lambda rows: rows.append(dict(rows[2])), "appears twice"),
    (lambda rows: rows[2].update(state_width=WIDTH + 7), "columns"),
    (lambda rows: rows[2].update(state_width=WIDTH - 1), "columns"),  # a state wider than the row says
    (lambda rows: rows[2].update(task_name=rows[3]["task_name"]), "another task name"),
    (lambda rows: rows[2]["objects"][1].pop("off_at_start"), "off_at_start"),
    (lambda rows: rows[2]["objects"][1].update(off_at_start="false"), "off_at_start"),
    (lambda rows: rows[2]["objects"][0].update(table_top=float("nan")), "table_top"),
    (lambda rows: rows[2]["objects"][1].update(table_top=float("nan")), "table_top")])
def test_a_bad_map_row_stops_it(small, change, words):
    log, map_path, rows = small
    change(rows)
    write_map(map_path, rows)
    stopped(log, map_path, words, f"task_index {rows[2]['task_index']}")


def test_a_map_row_without_a_logged_episode_still_needs_off_at_start(small):
    log, map_path, rows = small
    extra = {**rows[0], "task_index": 999999,
             "objects": [{"name": "moka_pot_1", "column": 1, "table_top": 0.9}]}
    write_map(map_path, rows + [extra])
    stopped(log, map_path, "off_at_start", "task_index 999999")


def edit_npz(log, index, change):
    row = json.loads((log / "episodes.jsonl").read_text().splitlines()[index])
    with np.load(log / row["file"]) as z:
        arrays = dict(z)
    change(arrays)
    np.savez_compressed(log / row["file"], **arrays)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_non_finite_height_stops_it(small, value):
    log, map_path, _ = small

    def spoil(arrays):
        arrays["state"][77, PLATE_Z] = value

    edit_npz(log, 9, spoil)
    stopped(log, map_path, "non-finite", "plate_1", "step 77")


def test_a_log_without_one_state_per_step_stops_it(small):
    log, map_path, _ = small
    edit_npz(log, 9, lambda arrays: arrays.update(state=arrays["state"][:-1]))
    stopped(log, map_path, "199 states for 200 steps")


def test_a_goal_without_a_movable_object_is_counted(small):
    log, map_path, rows = small
    unused = {**rows[0], "task_index": 999999, "objects": []}  # no episode: not among the analysed
    rows[0]["objects"] = []  # a success
    rows[9]["objects"] = []  # a failure
    write_map(map_path, rows + [unused])
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    assert "goal names no movable object (they can never meet the rule or be lifted): 2\n" in r.stdout
    assert cell("Failures with an irrecoverable step:", 0, 2) in r.stdout


def test_the_script_imports_no_simulator(hand_run):
    code = ("import runpy, sys\n"
            f"sys.argv = [{str(SCRIPT)!r}, {str(hand_run.log)!r}, '--map', {str(hand_run.map)!r}]\n"
            f"sys.path.insert(0, {str(SCRIPT.parent)!r})\n"
            "try:\n"
            f"    runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
            "except SystemExit as e:\n"
            "    assert not e.code, e.code\n"
            "names = {'libero', 'lerobot', 'mujoco', 'robosuite', 'torch'}\n"
            "print('IMPORTED', sorted(names & {m.split('.')[0] for m in sys.modules}))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[-1] == "IMPORTED []"


def test_an_invalid_episode_is_counted_and_its_map_row_is_not_analysed(small):
    log, map_path, rows = small
    jl = log / "episodes.jsonl"
    lines = [json.loads(ln) for ln in jl.read_text().splitlines()]
    lines[9].update(valid=False, invalid_reasons=["solved before the policy acted"])  # the fall at step 150
    jl.write_text("".join(json.dumps(ln) + "\n" for ln in lines))
    r = run(log, map_path)
    assert r.returncode == 0, r.stderr
    assert "invalid episodes, excluded: 1 (1 x solved before the policy acted)\n" in r.stdout
    assert f"not analysed: 1\n  libero_10 task_index {rows[9]['task_index']}\n" in r.stdout
    assert cell("Failures with an irrecoverable step:", 0, 1) in r.stdout


@pytest.mark.parametrize("change, words", [
    (lambda ln: ln.update(suite="libero_90"), "LIBERO-10 only; the valid episodes under"),
    (lambda ln: ln.update(valid=False), "no valid episode")])
def test_a_log_without_the_held_out_alarm_stops_it(small, change, words):
    log, map_path, _ = small
    jl = log / "episodes.jsonl"
    lines = [json.loads(ln) for ln in jl.read_text().splitlines()]
    for line in lines:
        change(line)
    jl.write_text("".join(json.dumps(ln) + "\n" for ln in lines))
    stopped(log, map_path, words)


def test_a_fall_at_step_0_is_counted_and_comes_too_late(tmp_path):
    """Only a map that does not flag it leaves such a scenario in; step 0 must still not read as "never"."""
    out = report(tmp_path, hand_plan(silent=14) + [ep(B, ROBOT, calls=((0, 5),), pot=fall(200, 0))])
    assert cell("Failures with an irrecoverable step:", 31, 34) in out
    assert cell("never shown irrecoverable, no lead time:", 3, 34) in out
    assert block(out, "Lead time, unseen task", "disagreement")[:3] == [
        cell("warned before it:", 13, 31), cell("warned too late:", 4, 31), cell("never warned:", 14, 31)]
    assert f"{cell('put both moka pots on the stove:', 4, 5)}; step median 150 (0..150)" in out


def test_an_alarm_at_step_0_is_a_warning_not_a_missing_alarm(tmp_path):
    out = report(tmp_path, hand_plan() + [ep(B, ROBOT, calls=((0, 5),), pot=fall(200, 150))])
    assert block(out, "Lead time, unseen task", "disagreement") == lead_block(
        14, 3, 15, 0, 32, "lead in steps, among those warned: median 109 (1..150)", 0, 18)
