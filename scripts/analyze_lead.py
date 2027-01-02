"""E1: was there a warning before a failure was past saving, and how long do recoveries take? (PLAN T5, D-12)

  python scripts/analyze_lead.py <rollout dir> --map <map file>

The map is the file scripts/hpc/map_objects.py wrote for this log. Both are only read, and no simulator is
needed.

The alarms are analyze_monitor.py's own held-out alarms at its default alpha, fitted on every valid episode,
so they are E1's. The state is read by the rules in redqueen/oracle.py only; no score sees it.

A scenario with any goal object off_at_start in the map is left out of every lead-time and recovery figure,
and is named. Lead time = irrecoverable step - first-alarm step; 0 or less is no warning in time. It is judged
by PLAN 5.5, the first case that applies: if an object comes back above the line after going below it, or an
episode succeeds after the rule fired, the rule is wrong and no lead time is printed; with fewer than 30
failures that have an irrecoverable step, only their count; otherwise the table, with a median lead only for a
score that warned at least 10 failures. There is no pass mark. Recovery time is description only. Every
verdict exits 0.

It exits non-zero, before any output, on: everything analyze_monitor.py's loading stops on, a log that is not
all LIBERO-10, a scenario that appears twice in the map, a map object without off_at_start or with a
non-finite table top, a logged scenario missing from the map, another task name or state width than the
map's, a log without one state per step, or a non-finite goal object height.
"""
import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from analyze_monitor import (ALPHA, count_cell, held_out_results, invalid_line, load_run, rate_cell,
                             tasks_and_families, valid_rows)

from redqueen.conformal import lead_time
from redqueen.oracle import back_above, irrecoverable_step, recoveries

MIN_FAILURES, MIN_WARNED = 30, 10  # PLAN 5.5, fixed before the run
ROWS = ("unseen task", "seen task")


def label(key: tuple[str, int]) -> str:
    return f"{key[0]} task_index {key[1]}"


def map_rows(path: Path) -> Iterator[tuple[tuple[str, int], dict]]:
    """A map file's rows with their (suite, 0-based index). A scenario twice stops."""
    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (row["suite"], row["task_index"])
        if key in seen:
            raise SystemExit(f"{path}: {label(key)} appears twice")
        seen.add(key)
        yield key, row


def load_map(path: Path) -> dict[tuple[str, int], dict]:
    """The map's rows by (suite, 0-based index). Every row is checked, logged or not."""
    rows = {}
    for key, row in map_rows(path):
        for o in row["objects"]:
            if not isinstance(o.get("off_at_start"), bool):
                raise SystemExit(f"{path}: {label(key)}: {o['name']} has no off_at_start that is true or "
                                 "false; a map written before that field has to be built again")
            if not np.isfinite(o["table_top"]):
                raise SystemExit(f"{path}: {label(key)}: {o['name']} has a non-finite table_top")
        rows[key] = row
    return rows


def load_state(path: Path, entry: dict, n_steps: int) -> np.ndarray:
    """The episode's logged state, one row per step, of the width the map's row for its scenario says."""
    with np.load(path) as z:
        state = z["state"]
    if state.ndim != 2 or len(state) != n_steps:  # a state read that failed would shift every later row
        raise SystemExit(f"{path}: {len(state)} states for {n_steps} steps; need one per step")
    if state.shape[1] != entry["state_width"]:
        raise SystemExit(f"{path}: the logged state has {state.shape[1]} columns and the map's row for "
                         f"{label((entry['suite'], entry['task_index']))} says {entry['state_width']}")
    return state


def load_heights(path: Path, entry: dict, n_steps: int) -> np.ndarray:
    """(steps, goal objects): each goal object's logged height after every step."""
    state = load_state(path, entry, n_steps)
    heights = state[:, [o["column"] + 2 for o in entry["objects"]]].astype(np.float64)
    bad = np.argwhere(~np.isfinite(heights))
    if len(bad):
        step, i = bad[0]
        raise SystemExit(f"{path}: non-finite height of {entry['objects'][i]['name']} at step {step}")
    return heights


def check_mapped(keys: list[tuple[str, int]], entries: dict) -> None:
    missing = [label(k) for k in keys if k not in entries]
    if missing:
        raise SystemExit(f"{len(missing)} logged scenario(s) not in the map: {', '.join(missing)}")


def check_task_name(key: tuple[str, int], row: dict, entry: dict) -> None:
    if row["task_name"] != entry["task_name"]:
        raise SystemExit(f"{label(key)}: the map has another task name ({entry['task_name']!r}) than "
                         f"the log ({row['task_name']!r})")


def join(root: Path, episodes: list[dict], entries: dict) -> list[dict]:
    """One record per episode, in the order of `episodes`, its map row matched by (suite, index) (I5)."""
    paths = {(row["suite"], row["task_index"]): path for _, row, path in valid_rows(root)[0]}
    keys = [(e["row"]["suite"], e["row"]["task_index"]) for e in episodes]
    check_mapped(keys, entries)
    records = []
    for i, (key, e) in enumerate(zip(keys, episodes, strict=True)):
        row, entry = e["row"], entries[key]
        check_task_name(key, row, entry)
        heights = load_heights(paths[key], entry, len(e["series"]["timestep"]))
        tops = np.array([o["table_top"] for o in entry["objects"]], dtype=float)
        records.append({"i": i, "key": key, "name": row["task_name"], "failed": not row["success"],
                        "stable_step": row["stable_step"], "objects": [o["name"] for o in entry["objects"]],
                        "off": [o["name"] for o in entry["objects"] if o["off_at_start"]],
                        "heights": heights, "tops": tops, "fired": irrecoverable_step(heights, tops)})
    return records


def outcome(r: dict) -> str:
    return "failed" if r["failed"] else "succeeded"


def outcome_counts(records: list[dict]) -> str:
    n_failed = sum(r["failed"] for r in records)
    return f"{n_failed} failed, {len(records) - n_failed} succeeded"


def print_sample(records: list[dict], unused: list[tuple[str, int]]) -> None:
    """Who is analysed, and everyone who is not, by name."""
    print(f"map rows with no valid episode in this log, not analysed: {len(unused)}")
    for key in unused:
        print(f"  {label(key)}")
    off = [r for r in records if r["off"]]
    print(f"left out, a goal object off at the start (D-12): {len(off)} of {len(records)} valid episodes "
          f"({outcome_counts(off)})")
    for r in off:
        print(f"  left out: {label(r['key'])} ({outcome(r)}) {r['name']}: {', '.join(r['off'])}")
    kept = [r for r in records if not r["off"]]
    print(f"analysed below: {len(kept)} episodes: {outcome_counts(kept)}")
    print("goal names no movable object (they can never meet the rule or be lifted): "
          f"{sum(not r['objects'] for r in kept)}")


def broken(r: dict) -> list[str]:
    """What in this episode shows the rule to be wrong (PLAN 5.5)."""
    found = []
    for name, z, top in zip(r["objects"], r["heights"].T, r["tops"], strict=True):
        back = back_above(z, top)
        if back:
            found.append(f"{name} below the line at step {back[0]}, back above it at step {back[1]}")
    if r["fired"] is not None and not r["failed"]:
        found.append(f"the rule fired at step {r['fired']}, and the episode reached stable success at step "
                     f"{r['stable_step']}")
    return [f"  {label(r['key'])} ({outcome(r)}) {r['name']}: {what}" for what in found]


def lead_lines(kept: list[dict], thr: np.ndarray, first: np.ndarray) -> list[str]:
    """One score in one row: the failures with an irrecoverable step by when warned, and the false alarms.

    thr and first are over all valid episodes; a record's "i" is its place in them.
    """
    hit = [r for r in kept if r["failed"] and r["fired"] is not None]
    leads, late, never, unjudged = [], 0, 0, 0
    for r in hit:
        i = r["i"]
        if not np.isfinite(thr[i]):
            unjudged += 1
        elif np.isnan(first[i]):
            never += 1
        elif (lead := lead_time(int(first[i]), r["fired"])) > 0:
            leads.append(lead)
        else:
            late += 1
    successes = np.zeros(len(thr), dtype=bool)
    successes[[r["i"] for r in kept if not r["failed"]]] = True
    n = len(hit)
    median = (f"lead in steps, among those warned: median {np.median(leads):g} "
              f"({min(leads)}..{max(leads)})" if len(leads) >= MIN_WARNED
              else f"no median lead: {len(leads)} warned, fewer than {MIN_WARNED}")
    return [count_cell("warned before it:", len(leads), n), count_cell("warned too late:", late, n),
            count_cell("never warned:", never, n), count_cell("not judged (no threshold):", unjudged, n),
            median,
            f"{rate_cell('false alarms:', successes & np.isfinite(thr), first)}; successes not judged: "
            f"{np.sum(successes & ~np.isfinite(thr))}"]


def print_table(kept: list[dict], alarms: dict) -> None:
    for row in ROWS:
        print(f"\nLead time, {row}: the failures with an irrecoverable step, "
              "and false alarms on the successes")
        for (name, of_row), (thr, _, first) in alarms.items():
            if of_row == row:
                print(f"  {name}")
                for line in lead_lines(kept, thr, first):
                    print(f"    {line}")


def step_cell(name: str, failures: list[dict]) -> str:
    """How many of these failures have an irrecoverable step, and at which steps."""
    steps = [r["fired"] for r in failures if r["fired"] is not None]
    when = f"step median {np.median(steps):g} ({min(steps)}..{max(steps)})" if steps else "step: none"
    return f"{count_cell(f'{name}:', len(steps), len(failures))}; {when}"


def print_groups(failures: list[dict], families: np.ndarray, tasks: np.ndarray) -> None:
    print("\nIrrecoverable failures by family and base task, with the step (0-based) at which the rule fires")
    for title, group in (("family", families), ("base task", tasks)):
        print(f"  by {title}")
        member = np.array([group[r["i"]] for r in failures])
        for value in np.unique(member):
            print(f"    {step_cell(value, [r for r, m in zip(failures, member, strict=True) if m == value])}")


def print_lead(kept: list[dict], alarms: dict, families: np.ndarray, tasks: np.ndarray) -> None:
    lines = [broken(r) for r in kept]
    print("\nValidity of the rule (PLAN 5.5), episodes where an object came back above the line after going "
          f"below it, or that succeeded after the rule fired: {sum(map(bool, lines))}")
    if any(lines):
        print("\n".join(line for episode in lines for line in episode))
        print("NO LEAD TIME IS REPORTED: the rule is wrong (PLAN 5.5). Bring these episodes to the user.")
        return
    failures = [r for r in kept if r["failed"]]
    n_hit = sum(r["fired"] is not None for r in failures)
    print(count_cell("Failures with an irrecoverable step:", n_hit, len(failures)))
    print("  " + count_cell("never shown irrecoverable, no lead time:", len(failures) - n_hit, len(failures)))
    if n_hit < MIN_FAILURES:
        print(f"TOO FEW TO JUDGE (PLAN 5.5): fewer than {MIN_FAILURES} failures have an irrecoverable step "
              f"({n_hit}). The count is the finding; no warned share and no lead time is reported.")
    else:
        print_table(kept, alarms)
    print_groups(failures, families, tasks)


def recovery_lines(group: list[dict], to_success: bool) -> list[str]:
    """Recovery figures of one outcome. A recovery is counted per object; a step inside two is spent once."""
    gaps = [[g for z in r["heights"].T for g in recoveries(z)] for r in group]
    counts = [len(g) for g in gaps]
    lengths = [last - first + 1 for episode in gaps for first, last in episode]
    median = f"median {np.median(lengths):g} ({min(lengths)}..{max(lengths)})" if lengths else "none"
    lines = [count_cell("with at least one recovery:", sum(c > 0 for c in counts), len(group)),
             f"recoveries: {sum(counts)}, mean {np.mean(counts):.2f} per episode "
             f"({min(counts)}..{max(counts)})",
             f"length in steps: {median}"]
    if to_success:
        spent = sum(len({t for first, last in episode for t in range(first, last + 1)}) for episode in gaps)
        total = sum(r["stable_step"] + 1 for r in group)  # steps 0 to the step success became stable
        lines.append(f"share of the steps to success spent between lifts: {spent} of {total} steps, "
                     f"{100 * spent / total:.1f}%")
    return lines


def print_recovery(kept: list[dict]) -> None:
    print("\nRecovery time, description only. A lift: a goal object 3 cm or more above its height at step 0 "
          "for at least 10 steps in a row.\nA recovery: a lift that ends and is followed by another lift of "
          "the same object; its length is the steps between them.\nIt misses failed grasps that never lifted "
          "the object, and drops onto something 3 cm high or more.")
    for title, one, failed in (("successes", "success", False), ("failures", "failure", True)):
        group = [r for r in kept if r["failed"] == failed]
        print(f"  {title}, n={len(group)}")
        for line in recovery_lines(group, not failed) if group else [f"no {one} to describe"]:
            print(f"    {line}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("--map", required=True, type=Path, help="map_objects.py's file for this log")
    a = p.parse_args()

    # Everything is read and checked before the first line, so that a refused input leaves no table behind.
    episodes, reasons, n_invalid = load_run(a.dir)
    if not episodes:
        raise SystemExit(f"no valid episode under {a.dir}; {invalid_line(n_invalid, reasons)}")
    suites = sorted({e["row"]["suite"] for e in episodes})
    if suites != ["libero_10"]:
        raise SystemExit("lead time needs the held-out alarm, defined over LIBERO-10 only; the valid "
                         f"episodes under {a.dir} are from: {', '.join(suites)}")
    tasks, families = tasks_and_families(episodes)
    entries = load_map(a.map)
    records = join(a.dir, episodes, entries)
    failed = np.array([r["failed"] for r in records], dtype=bool)  # records are in the order of episodes
    alarms = held_out_results(episodes, failed, tasks, ALPHA)  # on every valid episode, as E1 did

    print(f"{len(records)} valid episodes: {outcome_counts(records)}")
    print(invalid_line(n_invalid, reasons))
    print_sample(records, sorted(entries.keys() - {r["key"] for r in records}))
    print("\nRule (D-12): the irrecoverable step is the first step at which any goal object's logged height "
          "is more than 10 cm below its table top.\nLead = irrecoverable step - first-alarm step, both "
          "0-based. The alarm at step t precedes action t and the height at step t follows it,\nso a lead of "
          "0 or less is no warning in time. Running out of time is never irrecoverable. The rule is a lower "
          "bound.\n"
          "Not covered: an object on the table but out of reach, toppled or wedged; anything about doors, "
          "drawers and knobs.\n"
          f"Alarms: analyze_monitor.py's held-out alarm at alpha={ALPHA}, fitted as for E1 on every valid "
          "episode, the left-out ones included.\nIntervals after a rate are 95% Wilson.")
    kept = [r for r in records if not r["off"]]
    print_lead(kept, alarms, families, tasks)
    print_recovery(kept)


if __name__ == "__main__":
    main()
