"""T10: did the logged episodes start from the scenes their labels claim? (PLAN T10, step 10.2, D-14)

  python scripts/analyze_starts.py <rollout dir> --map <start map>

The dir is an E1 log or one arm of an E2 search; the map is the file scripts/hpc/map_starts.py wrote for those
scenarios (e1_full's holds every scenario E2 could draw). Both are only read, and no simulator is needed. The
rules are those of redqueen/oracle.py. Rows are 0-based and row 0 is the state after the first action.

It prints, in this order: the instrument check of PLAN 10.3; the scenarios in which any movable object dropped at
the start ("affected"), by base task (the original LIBERO-10 number) and family; objects moved by the reset and
off their table, listed apart; stable success of affected and unaffected scenarios within each base task; which
pose each scenario's arm starts in, per family, with the Robot Initial States reading on the full E1 run only;
then, for an E1 log, D-11's headline, interval and p with and without the affected scenarios (description only,
from analyze_monitor.py's code), and for an E2 arm the affected scenarios and failures among them, without a
lift. An episode shorter than 20 rows is counted, named and not judged for a drop or for being off the table.

It exits non-zero before any output on: what analyze_monitor.py's loading stops on (for an E2 arm, only its row
reading: no score is computed), no valid episode, a log that is not all LIBERO-10, two E2 arms under the
directory, a file that is not a start map or has a non-finite value or a scenario twice, a logged scenario
missing from the map, another task name, state width, init_state_id or reset seed than the map's, a log without
one state per step, and a non-finite logged position or arm angle in the rows read. It exits non-zero after the
report if an E1 log holds Language or Light variants of original tasks 0, 1 and 7 and none is affected. Every
other finding exits 0.
"""
import argparse
from pathlib import Path

import numpy as np
from analyze_lead import check_mapped, check_task_name, label, load_state, map_rows
from analyze_monitor import (N_PERM, REGISTRY, VERDICT_ALPHA, count_cell, invalid_line, load_run, matched_time,
                             number, print_strata, read_rows, score_headlines, tasks_and_families,
                             unmatched_reason, valid_rows, verdict_lines)

from redqueen.oracle import (ARM_MIN_JUDGED, START_ROWS, arm_start, dropped_at_start, moved_by_reset,
                             off_its_table, robot_label)
from redqueen.originals import original_numbers
from redqueen.scores import SCORES
from redqueen.splits import MANIFEST, drop_defective, load_split

ROOT = Path(__file__).resolve().parent.parent
SUITE = "libero_10"  # D-14 names its base tasks and its Robot count
N_ARM = 7
ROBOT = "Robot Initial States"
# T9 saw ketchup_1 in the air after the waiting steps in these original tasks, under MuJoCo 3.8.1 (PLAN 10.3).
INSTRUMENT_TASKS = (0, 1, 7)
INSTRUMENT_FAMILIES = ("Language Instructions", "Light Conditions")
BESIDE = [*SCORES, "timestep"]  # the baseline that knows only the clock stands beside the three scores
READINGS = (("nearest stored", "stored"), ("nearest reset", "reset"), ("cannot tell", "cannot tell"))


def load_starts(path: Path) -> dict[tuple[str, int], dict]:
    """The start map's rows by (suite, 0-based index). Every row is checked, logged or not: nan would read as
    "not moved" or as a pose.
    """
    rows = {}
    for key, row in map_rows(path):
        if "arm_after_load" not in row:
            raise SystemExit(f"{path}: {label(key)} has no arm_after_load: this is not a start map "
                             "(scripts/hpc/map_starts.py writes one)")
        poses = (row["arm_after_reset"], row["arm_after_load"])
        if any(len(v) != N_ARM for v in (row["arm_columns"], *poses)) or not np.isfinite(poses).all():
            raise SystemExit(f"{path}: {label(key)}: the arm needs {N_ARM} columns and two poses of {N_ARM} "
                             "finite angles")
        for o in row["objects"]:
            values = [o["table_top"], *o["stored_position"]]
            if len(values) != 4 or not np.isfinite(values).all():
                raise SystemExit(f"{path}: {label(key)}: {o['name']} needs a finite table_top and three finite "
                                 "stored coordinates")
        rows[key] = row
    return rows


def start_of(path: Path, row: dict, entry: dict) -> dict:
    """D-14's readings of one episode. "dropped" and "off" are None if it has fewer than 20 rows."""
    state = load_state(path, entry, row["steps"])
    objects = entry["objects"]
    index = np.array([[o["column"] + i for i in range(3)] for o in objects], dtype=int).reshape(-1, 3)
    positions = state[:START_ROWS][:, index].astype(np.float64)  # (rows, objects, x y z)
    bad = np.argwhere(~np.isfinite(positions))
    if len(bad):
        t, i = bad[0][:2]
        raise SystemExit(f"{path}: non-finite position of {objects[i]['name']} at row {t}")
    row0 = state[0, entry["arm_columns"]].astype(np.float64)
    if not np.isfinite(row0).all():
        raise SystemExit(f"{path}: non-finite arm angle at row 0")

    stored = np.array([o["stored_position"] for o in objects], dtype=float).reshape(-1, 3)
    z, tops = positions[:, :, 2], np.array([o["table_top"] for o in objects], dtype=float)
    moved = moved_by_reset(positions[0, :, :2], stored[:, :2])
    distance = np.linalg.norm(positions[0, :, :2] - stored[:, :2], axis=1)
    out = {"rows": len(state), "dropped": None, "off": None,
           "moved": [(o, d) for o, d, hit in zip(objects, distance, moved, strict=True) if hit]}
    if len(state) >= START_ROWS:
        out["dropped"] = [(o, z[0, i], z[START_ROWS - 1, i])
                          for i, (o, hit) in enumerate(zip(objects, dropped_at_start(z), strict=True)) if hit]
        out["off"] = [(o, z[START_ROWS - 1, i])
                      for i, (o, hit) in enumerate(zip(objects, off_its_table(z, tops), strict=True)) if hit]
    reset, load = np.array(entry["arm_after_reset"]), np.array(entry["arm_after_load"])
    out |= {"arm": arm_start(row0, reset, load), "apart": float(np.linalg.norm(reset - load)),
            "to_stored": float(np.linalg.norm(row0 - load)), "to_reset": float(np.linalg.norm(row0 - reset))}
    return out


def read_records(valid: list[tuple[Path, dict, Path]], entries: dict) -> list[dict]:
    """One record per valid episode, in (suite, index) order, its map row matched by that key (I5)."""
    valid = sorted(valid, key=lambda v: (v[1]["suite"], v[1]["task_index"]))
    tasks, families = tasks_and_families([{"row": row} for _, row, _ in valid])
    numbers = original_numbers(SUITE)
    check_mapped([(row["suite"], row["task_index"]) for _, row, _ in valid], entries)
    records = []
    for (_, row, path), task, family in zip(valid, tasks, families, strict=True):
        key = (row["suite"], row["task_index"])
        entry = entries[key]
        check_task_name(key, row, entry)
        if row["init_state_id"] != entry["init_state_id"]:
            raise SystemExit(f"{label(key)}: the log ran init_state_id {row['init_state_id']}, and the map's "
                             f"stored start state is {entry['init_state_id']}")
        if row.get("eval_seed") != entry["reset_seed"]:
            raise SystemExit(f"{label(key)}: the log's eval_seed is {row.get('eval_seed')}, and the map made its "
                             f"reset with seed {entry['reset_seed']}")
        records.append({"key": key, "task": str(task), "no": numbers[str(task)], "family": str(family),
                        "failed": not row["success"]} | start_of(path, row, entry))
    return records


def not_full_e1(rows: list[dict]) -> str | None:
    """Why these rows, invalid ones included, are not the full E1 run, or None. The full run is every usable
    LIBERO-10 loop-pool scenario, each row marked E1.
    """
    experiments = sorted({str(row.get("experiment")) for row in rows})
    if experiments != ["E1"]:
        return f"its rows' experiment is {', '.join(experiments)}, not E1"
    pool = [s for s in load_split("loop_pool", ROOT / MANIFEST, REGISTRY) if s.suite == SUITE]
    usable = {(s.suite, s.registry_index) for s in drop_defective(pool, SUITE, "loop_pool")[0]}
    logged = {(row["suite"], row["task_index"]) for row in rows}
    if logged == usable:
        return None
    return (f"it holds {len(logged & usable)} of the {len(usable)} usable loop-pool scenarios and "
            f"{len(logged - usable)} other(s)")


def affected(record: dict) -> bool:
    """Any movable object dropped at the start. A short episode is not judged, so it is not affected."""
    return bool(record["dropped"])


def row_label(record: dict) -> str:
    return f"{label(record['key'])} | task {record['no']}"


def named(o: dict) -> str:
    return f"{o['name']} ({'named' if o['in_goal'] else 'not named'} by the goal)"


def print_header(records: list[dict], entries: dict, map_path: Path, invalid: str) -> None:
    failed = sum(r["failed"] for r in records)
    print(f"{len(records)} valid episodes: {failed} failed, {len(records) - failed} succeeded")
    print(invalid)
    versions = sorted({entries[r["key"]]["mujoco_version"] for r in records})
    print(f"MuJoCo of the map run: {', '.join(versions)} (the map run's, not the episodes': the log does not "
          "record which MuJoCo wrote it)")
    print(f"map {map_path}")
    unused = len(entries.keys() - {r["key"] for r in records})
    print(f"map rows with no valid episode in this log, not analysed: {unused}")
    short = [r for r in records if r["dropped"] is None]
    print(f"\nepisodes shorter than {START_ROWS} rows, not judged for a drop or for being off the table: "
          f"{len(short)}")
    for r in short:
        print(f"  {label(r['key'])}: {r['rows']} rows")


def check_instrument(records: list[dict]) -> bool:
    """Prints how many variants that must show a drop do, and returns whether there are such and none does."""
    members = [r for r in records if r["dropped"] is not None and r["no"] in INSTRUMENT_TASKS
               and r["family"] in INSTRUMENT_FAMILIES]
    hit = sum(map(affected, members))
    print(f"\nINSTRUMENT CHECK (PLAN 10.3): {' and '.join(INSTRUMENT_FAMILIES)} variants of original tasks "
          f"{', '.join(map(str, INSTRUMENT_TASKS))}, where T9 saw ketchup_1 in the air")
    print(f"  {count_cell('affected:', hit, len(members))}")
    if not members:
        print("  the check cannot run: no such variant is judged in this log")
    return bool(members) and not hit


def print_dropped(records: list[dict]) -> None:
    judged = [r for r in records if r["dropped"] is not None]
    hit = [r for r in judged if affected(r)]
    print(f"\n{count_cell('Dropped at the start (affected):', len(hit), len(judged))} of the judged scenarios; "
          f"{count_cell('failures among them:', sum(r['failed'] for r in hit), len(hit))}")
    print(f"  A movable object's highest point in rows 0 to 9 is more than 5 cm above its lowest in rows 0 to "
          f"{START_ROWS - 1}. An object raised by more within rows 0 to 9 counts too.")
    print("  by base task (number of the original LIBERO-10 task): affected | by family | task")
    for no in sorted({r["no"] for r in judged}):
        group = [r for r in judged if r["no"] == no]
        of_family = {f: [affected(r) for r in group if r["family"] == f] for f in {r["family"] for r in group}}
        families = ", ".join(f"{f} {sum(hits)}/{len(hits)}" for f, hits in sorted(of_family.items()))
        print(f"    {count_cell(f'task {no}:', sum(map(affected, group)), len(group))} | {families} | "
              f"{group[0]['task']}")
    print("  by family")
    for family in sorted({r["family"] for r in judged}):
        group = [r for r in judged if r["family"] == family]
        print(f"    {count_cell(f'{family}:', sum(map(affected, group)), len(group))}")

    print("\nEach affected scenario, and each object that dropped in it")
    for r in hit:
        in_goal = "yes" if any(o["in_goal"] for o, *_ in r["dropped"]) else "no"
        print(f"  {row_label(r)} | {r['family']} | {'failed' if r['failed'] else 'succeeded'} | "
              f"goal object among them: {in_goal}")
        for o, z0, z19 in r["dropped"]:
            print(f"    {named(o)}: height {z0:.3f} m at row 0, {z19:.3f} m at row {START_ROWS - 1}")
    if not hit:
        print("  none")


def print_moved_and_off(records: list[dict]) -> None:
    judged = [r for r in records if r["off"] is not None]
    print("\nMoved by the reset (more than 5 cm sideways from the stored position at row 0), listed separately")
    print(f"  {count_cell('scenarios with one:', sum(bool(r['moved']) for r in records), len(records))}")
    for r in records:
        for o, distance in r["moved"]:
            print(f"  {row_label(r)} | {named(o)}: {100 * distance:.1f} cm")
    print(f"\nOff its table (more than 5 cm below the table top at row {START_ROWS - 1}), listed separately")
    print(f"  {count_cell('scenarios with one:', sum(bool(r['off']) for r in judged), len(judged))}")
    for r in judged:
        for o, z19 in r["off"]:
            print(f"  {row_label(r)} | {named(o)}: height {z19:.3f} m at row {START_ROWS - 1}, table top "
                  f"{o['table_top']:.3f} m")


def print_success(records: list[dict]) -> None:
    judged = [r for r in records if r["dropped"] is not None]
    print("\nStable success within each base task, affected and unaffected scenarios (95% Wilson)")
    print("  Description only: the two groups also differ in family and in what else is in the scene.")
    for no in sorted({r["no"] for r in judged}):
        cells = []
        for title, want in (("affected", True), ("unaffected", False)):
            group = [r for r in judged if r["no"] == no and affected(r) == want]
            cells.append(count_cell(title, sum(not r["failed"] for r in group), len(group)))
        print(f"  task {no}: {' | '.join(cells)}")


def print_label(robots: list[dict], why_not: str | None) -> None:
    """D-14's reading of the Robot Initial States label, or why none is given."""
    stored, reset = (sum(r["arm"] == arm for r in robots) for arm in ("stored", "reset"))
    judged = stored + reset
    print(f"  judged {judged} of the {len(robots)} {ROBOT} scenarios (at least {ARM_MIN_JUDGED} are needed)")
    if why_not:
        print(f"  no label verdict: {why_not}")
        return
    reading = robot_label(stored, reset)
    if reading == "false":
        print(f"  {ROBOT} label: FALSE. At least 95% of the judged start nearest the stored pose "
              f"({count_cell('nearest stored:', stored, judged)}): the release calls the family 'unperturbed arm "
              "start' in E1 and E2.")
    elif reading == "holds":
        print(f"  {ROBOT} label: HOLDS. At least 95% of the judged start nearest the reset pose "
              f"({count_cell('nearest reset:', reset, judged)}).")
    else:
        why = (f"fewer than {ARM_MIN_JUDGED} judged" if judged < ARM_MIN_JUDGED
               else "neither pose has 95% of the judged")
        print(f"  {ROBOT} label: NOT SETTLED ({why}): {stored} nearest the stored pose, {reset} nearest the reset "
              "pose. Back to the user with this list:")
        for r in robots:
            print(f"    {row_label(r)} | {r['arm']} | poses {r['apart']:.4f} rad apart, row 0 is "
                  f"{r['to_stored']:.4f} from the stored and {r['to_reset']:.4f} from the reset one")


def print_arm(records: list[dict], why_not: str | None) -> None:
    print("\nArm pose at row 0 against the pose after the environment's reset and after the stored state was "
          "loaded (D-14)")
    print("  Judged only if those two are at least 3 times as far apart as row 0 is from the nearer one.")
    for family in sorted({r["family"] for r in records}):
        group = [r for r in records if r["family"] == family]
        counts = "; ".join(count_cell(title, sum(r["arm"] == arm for r in group), len(group))
                           for title, arm in READINGS)
        apart = [r["apart"] for r in group]
        print(f"  {family}: {counts}")
        print(f"    distance between the two poses, rad: min {min(apart):.4f}, median {np.median(apart):.4f}, "
              f"max {max(apart):.4f}")
    robots = [r for r in records if r["family"] == ROBOT]
    print_label(robots, why_not)


def headline_of(episodes: list[dict], failed: np.ndarray, tasks: np.ndarray, families: np.ndarray) -> dict:
    """D-11's numbers on one set of episodes, by analyze_monitor.py's own steps, in the form its verdict takes."""
    lengths = np.array([len(e["series"]["timestep"]) for e in episodes])
    t = matched_time(lengths, failed)
    out = {"t": t, "why": "", "n_with": 0, "n_tasks": len(np.unique(tasks))}
    print(f"  {len(failed)} episodes ({int(failed.sum())} failed, {int(np.sum(~failed))} succeeded)")
    if t is None:
        out["why"] = unmatched_reason(int(np.sum(~failed)))
        print(f"  matched time: none: {out['why']}")
    else:
        print(f"  matched time: step {t}")
        out["n_with"], out["n_tasks"] = print_strata(episodes, failed, tasks, families, t)
    results = score_headlines(episodes, failed, tasks, families, t, BESIDE)
    out["scores"] = {name: result[:3] for name, result in results.items()}
    return out


def print_without(episodes: list[dict], records: list[dict]) -> None:
    """episodes are analyze_monitor.py's; the affected ones are found in them by (suite, index) (I5)."""
    failed = np.array([not e["row"]["success"] for e in episodes], dtype=bool)
    tasks, families = tasks_and_families(episodes)
    hit = {r["key"] for r in records if affected(r)}
    keep = np.array([(e["row"]["suite"], e["row"]["task_index"]) not in hit for e in episodes], dtype=bool)
    print("\nE1 with and without the affected scenarios (D-11's headline, interval and p, by analyze_monitor.py)")
    print("  Description only: D-11's verdict is not replaced. Fewer scenarios mean less power, so a verdict lost "
          "without them is not proof that the drops caused it.")
    heads = {}
    for title, mask in (("all scenarios", np.ones(len(episodes), bool)), ("without the affected", keep)):
        print(f"  -- {title} --")
        subset = [e for e, k in zip(episodes, mask, strict=True) if k]
        heads[title] = (failed[mask], tasks[mask], headline_of(subset, failed[mask], tasks[mask], families[mask]))
    print(f"  p: two-sided, {N_PERM} shuffles within family and base task; E1's threshold is "
          f"{VERDICT_ALPHA:.5f}.")
    print(f"  {'score':<16}{'set':<22}{'headline':>8}{'p':>10}  tasks 95% (empty draws)")
    for name in BESIDE:
        for title, (*_, h) in heads.items():
            value, p, (low, high, empty) = h["scores"][name]
            span = f"{number(low)}..{number(high)} ({empty})" if np.isfinite(low) else "no estimate"
            print(f"  {name:<16}{title:<22}{number(value):>8}{number(p, 5):>10}  {span}")
    print("  What E1's verdict code says of each set (description only):")
    for title, (f, t, h) in heads.items():
        print(f"  {title}:")
        for line in verdict_lines(f, t, h):
            print(f"    {line}")
    if not keep.all():
        print("  The gate of that code counts the episodes left after the affected ones are taken out; they are "
              "not missing from the log.")


def print_e2(records: list[dict], arm: str) -> None:
    judged = [r for r in records if r["dropped"] is not None]
    hit = [r for r in judged if affected(r)]
    print(f"\nE2 arm {arm}: {count_cell('affected scenarios:', len(hit), len(judged))}; "
          f"{count_cell('failures among them:', sum(r['failed'] for r in hit), len(hit))}")
    print("  No lift is computed here: the adversary chose its next batch from these outcomes, so dropping "
          "scenarios afterwards gives no valid lift.")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("--map", required=True, type=Path, help="map_starts.py's file for these scenarios")
    a = p.parse_args()

    # Everything is read and checked before the first line, so that a refused input leaves no table behind.
    valid, reasons, n_invalid = valid_rows(a.dir)
    if not valid:
        raise SystemExit(f"no valid episode under {a.dir}; {invalid_line(n_invalid, reasons)}")
    rows = [row for _, row in read_rows(a.dir)]  # invalid ones included: they show which run this is
    suites = sorted({row["suite"] for row in rows})
    if suites != [SUITE]:
        raise SystemExit(f"the start-scene rules are read on LIBERO-10 only; {a.dir} holds: {', '.join(suites)}")
    experiments = {row.get("experiment") for row in rows}
    arms = sorted({str(row.get("arm")) for row in rows})
    if experiments == {"E2"} and len(arms) > 1:
        raise SystemExit(f"{a.dir} holds the arms {', '.join(arms)}: give one arm's directory at a time")
    entries = load_starts(a.map)
    records = read_records(valid, entries)
    episodes = load_run(a.dir)[0] if experiments == {"E1"} else []  # scores from the policy's outputs only

    print_header(records, entries, a.map, invalid_line(n_invalid, reasons))
    silent = check_instrument(records)
    failed_check = silent and experiments == {"E1"}
    print_dropped(records)
    print_moved_and_off(records)
    print_success(records)
    why_not = not_full_e1(rows)
    if failed_check:
        why_not = "the instrument check failed"
    elif why_not:
        why_not = f"this is not the full E1 run: {why_not}"
    print_arm(records, why_not)
    if experiments == {"E1"}:
        print_without(episodes, records)
    elif experiments == {"E2"}:
        print_e2(records, arms[0])
    else:
        print("\nNo E1 or E2 section: the rows are not marked as either.")
    if failed_check:
        print("\nINSTRUMENT CHECK FAILED: no such variant is affected, so the rule, the map or the assumed MuJoCo "
              "version is WRONG. Report nothing above until that is explained.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
