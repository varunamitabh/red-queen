"""E1, description only: how failures look, how early the alarm came before an episode was overdue, and how
long episodes took in real time. Nothing here enters a verdict or a monitor score, and none of it is a lead time.

  python scripts/analyze_time.py <rollout dir>

A script of its own, not part of analyze_monitor.py, because that one refuses a K=1 log and the time table has
to run on the K=1 log alone. The held-out alarm is analyze_monitor.py's own, imported, at its default alpha.

A broken log (see load) stops the script before any table. What a log cannot support is said in place of its
table: no warning time on K=1 or outside LIBERO-10, no elapsed time on a log that did not record think times.
"""
import argparse
from pathlib import Path

import numpy as np
from analyze_monitor import (ALPHA, count_cell, held_out_results, invalid_line, load_run, rate_cell,
                             tasks_and_families, valid_rows)

# A step is still if the commanded arm translation is at most STILL_NORM; STALL_STEPS of them in a row stall.
STILL_NORM, STALL_STEPS = 0.1, 50
# 0-based, the first overdue step. One for every task, fixed from T1 and T3 before the E1 run.
OVERDUE_STEP = 350
DEADLINES_S = (20, 30, 40, 60)


def load_episode(row: dict, path: Path) -> dict:
    """The arrays of one valid episode that these tables read. think_s is None if nothing was timed."""
    with np.load(path) as z:
        actions, calls = z["actions"], z["chunk_step"]
        think = z["think_s"].astype(float) if "think_s" in z.files else np.zeros(0)
    if actions.ndim != 2 or not len(actions) or actions.shape[1] < 3 or not np.isfinite(actions).all():
        raise SystemExit(f"{path}: actions must be finite, (steps, 3 or more values); got {actions.shape}")
    if not len(calls):
        raise SystemExit(f"{path}: no policy call was logged")
    if think.size and not (think.shape == (len(actions),) and np.isfinite(think).all() and (think >= 0).all()):
        raise SystemExit(f"{path}: think_s must be one finite, non-negative time for each of {len(actions)} "
                         f"steps; got shape {think.shape}")
    return {"row": row, "actions": actions, "calls": calls, "think": think if think.size else None}


def longest_run(mask: np.ndarray) -> int:
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(int)))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def print_stalled(episodes: list[dict]) -> None:
    still = [np.linalg.norm(e["actions"][:, :3], axis=1) <= STILL_NORM for e in episodes]
    failed = [not e["row"]["success"] for e in episodes]
    stalled = [longest_run(s) >= STALL_STEPS for s in still]
    n_fail, n_ok = sum(failed), len(failed) - sum(failed)
    k = sum(a and b for a, b in zip(stalled, failed, strict=True))
    print(f"\nStalled: at least {STALL_STEPS} steps in a row with a commanded arm translation (norm of the first "
          f"three action values)\n  of at most {STILL_NORM}; other failures are active. This is the motion the "
          "policy asked for, not whether the arm moved.")
    print("  " + count_cell("stalled failures:", k, n_fail))
    print("  " + count_cell("active failures:", n_fail - k, n_fail))
    print("  " + count_cell("successes with such a stretch:", sum(stalled) - k, n_ok))
    for label, outcome in (("failure", True), ("success", False)):
        share = [100 * s.mean() for s, f in zip(still, failed, strict=True) if f == outcome]
        value = f"median {np.median(share):.0f}% ({min(share):.0f}..{max(share):.0f}%)" if share else \
            "no estimate (n=0)"
        print(f"  still steps per {label}: {value}")


def held_out(root: Path, rows: list[dict]) -> tuple[np.ndarray, dict] | str:
    """(failed, analyze_monitor's held-out alarms) for this log, or why it has none."""
    k1 = sum(row["k_samples"] == 1 for row in rows)
    if k1:
        return (f"{k1} of {len(rows)} valid episodes have K=1, and one sample per policy call gives the monitor "
                "no scores")
    suites = sorted({row["suite"] for row in rows})
    if suites != ["libero_10"]:
        return "D-10 is defined over LIBERO-10's base tasks, and this log holds " + ", ".join(suites)
    episodes = load_run(root)[0]
    failed = np.array([not e["row"]["success"] for e in episodes], dtype=bool)
    return failed, held_out_results(episodes, failed, tasks_and_families(episodes)[0], ALPHA)


def print_warning(failed: np.ndarray, thr: np.ndarray, first: np.ndarray) -> None:
    """One score's warnings before OVERDUE_STEP, over the episodes that had a threshold."""
    judged = np.isfinite(thr)
    in_time = np.where(first < OVERDUE_STEP, first, np.nan)
    left = OVERDUE_STEP - first[judged & failed & (first < OVERDUE_STEP)]
    steps = f"median {np.median(left):g} ({left.min():g}..{left.max():g})" if left.size else "none"
    print(f"    {rate_cell('warned', judged & failed, in_time)} of judged failures; steps left: {steps}")
    print(f"    not warned: {np.sum(judged & failed & (first >= OVERDUE_STEP))} first alarm at step "
          f"{OVERDUE_STEP} or later, {np.sum(judged & failed & np.isnan(first))} no alarm; not judged (no "
          f"threshold): {np.sum(~judged & failed)} failures, {np.sum(~judged & ~failed)} successes")
    print("    " + rate_cell(f"false alarms before step {OVERDUE_STEP}:", judged & ~failed, in_time))


def print_overdue(rows: list[dict], alarm: tuple[np.ndarray, dict] | str) -> None:
    late = sum(row["success"] and row["stable_step"] >= OVERDUE_STEP for row in rows)
    print(f"\nOverdue: steps are 0-based and the first overdue step is {OVERDUE_STEP}. "
          "One cut-off for every task, fixed from T1 and T3.")
    print("  " + count_cell(f"successes that came later (not stable by step {OVERDUE_STEP - 1}):", late,
                            sum(row["success"] for row in rows)))
    if isinstance(alarm, str):
        print(f"  No warning time: {alarm}.")
        return
    failed, results = alarm
    print(f"  Warning time, from analyze_monitor.py's held-out alarms at alpha={ALPHA}: a failure is warned if\n"
          f"  its first alarm is at step {OVERDUE_STEP - 1} or earlier, with {OVERDUE_STEP} minus that step left. "
          "An alarm on a success is a\n  false alarm, not a warning. The timestep baseline knows only the clock: "
          "read each score against it.")
    for (name, row), (thr, _, first) in results.items():
        print(f"  {name}, {row}")
        print_warning(failed, thr, first)


def seconds(e: dict, last: int) -> tuple[float, float]:
    """(simulated, on policy calls) seconds of steps 0..last. think_s of the other steps is not the policy's."""
    calls = e["calls"][e["calls"] <= last]
    return (last + 1) / e["row"]["control_freq"], float(e["think"][calls].sum())


def print_group(group: list[dict]) -> None:
    wins = [e for e in group if e["row"]["success"]]
    to_success = [seconds(e, e["row"]["stable_step"]) for e in wins]
    total = [a + b for a, b in to_success]
    if wins:
        sim, policy = zip(*to_success, strict=True)
        print(f"  time to success, successes only: median {np.median(total):.4g} s "
              f"({min(total):.4g}..{max(total):.4g})")
        print(f"    of which simulated: median {np.median(sim):.4g} s; on policy calls: median "
              f"{np.median(policy):.4g} s")
    else:
        print("  time to success, successes only: none")
    whole = [seconds(e, len(e["actions"]) - 1) for e in group]
    share = sum(b for _, b in whole) / sum(a + b for a, b in whole)
    print(f"  share of elapsed time on policy calls, all valid episodes: {100 * share:.0f}%")
    for deadline in DEADLINES_S:
        print("  " + count_cell(f"success within {deadline} s:", sum(t <= deadline for t in total), len(group)))
    print("  " + count_cell("success at any time:", len(wins), len(group)))
    between = np.concatenate([np.delete(e["think"], e["calls"]) for e in group])
    per_step = f"median {np.median(between):.3g} s per step between calls" if between.size else "no such step"
    print(f"  harness overhead, not in the times above: {per_step}; {between.sum():.4g} s over these episodes")


def print_time(episodes: list[dict]) -> None:
    lacking = sum(e["think"] is None or "control_freq" not in e["row"] or "gpu" not in e["row"]
                  for e in episodes)
    if lacking:
        print(f"\nElapsed time: REFUSED. {lacking} of {len(episodes)} valid episodes lack think_s, control_freq "
              "or gpu (logs written before these were recorded lack them), so no time is reported.")
        return
    print("\nReal elapsed time: environment steps / control_freq, plus think_s of the steps with a policy call.\n"
          "  The scene is assumed to stay put while the policy computes: the simulator stood still.\n"
          "  A policy-call step's think_s is the whole gap before it, so it also holds one step's worth of the "
          "harness overhead below.\n"
          "  K>1 draws K chunks per policy call for the monitor, so K=4 includes the monitor's extra samples.\n"
          "  think_s on the other steps is harness overhead (LeRobot's loop, logging, any video rendering), not "
          "the policy.\n"
          "  Time to success is over successes only, to the step where success became stable (the hold "
          "included);\n  it says nothing about failures. Success within a deadline (at most that long) is over "
          "all valid episodes.")
    groups: dict = {}
    for e in episodes:
        row = e["row"]
        groups.setdefault((row["gpu"], row["k_samples"], row["control_freq"]), []).append(e)
    for (gpu, k, hz), group in sorted(groups.items()):
        print(f"\n{gpu}, K={k}, {hz:g} Hz: {len(group)} valid episodes, "
              f"{sum(e['row']['success'] for e in group)} succeeded")
        print_group(group)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    root = Path(p.parse_args().dir)

    valid, reasons, n_invalid = valid_rows(root)
    if not valid:
        raise SystemExit(f"no episodes to analyse under {root}; {invalid_line(n_invalid, reasons)}")
    episodes = [load_episode(row, path) for _, row, path in valid]
    rows = [e["row"] for e in episodes]
    alarm = held_out(root, rows)  # before any output, so that a log it refuses leaves no table behind
    n_ok = sum(row["success"] for row in rows)
    print(f"{len(rows)} valid episodes: {len(rows) - n_ok} failed, {n_ok} succeeded")
    print(invalid_line(n_invalid, reasons))
    print("Description only: none of it enters the verdict or a monitor score. None of this is a lead time.\n"
          "Intervals after a rate are 95% Wilson.")
    print_stalled(episodes)
    print_overdue(rows, alarm)
    print_time(episodes)


if __name__ == "__main__":
    main()
