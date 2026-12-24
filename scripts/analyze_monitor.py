"""E1: can a runtime monitor tell a failing episode from a succeeding one, without cheating?

  python scripts/analyze_monitor.py <rollout dir> [--alpha 0.1]

Reports, for each score and for the timestep baseline:
  naive AUROC        over each episode's final running-max score. Inflated: failed
                     episodes run to the time limit, so elapsed time alone scores well.
  time-matched AUROC at fixed steps, among episodes still running then. The timestep
                     baseline scores 0.5 here by construction, so anything above 0.5 is
                     information the clock does not carry.
A score that beats the baseline naively but not time-matched has learned the clock.

Then the conformal alarm (D-10), judged only on episodes its threshold never saw: with each
base task's threshold fitted on the other tasks' successes (unseen task), and in seeded folds
over episodes (seen task). The held-out alarm is defined for LIBERO-10 logs only.

Exits non-zero, before any table, rather than let the sample change without saying so: a valid row
that names a missing .npz, a scenario that appears twice, chunks or features that would make a score
silently 0 or nan, a row that does not match the registry, or an unknown suite (no 520-step default).
Rows the validity gate rejected are left out, counted and printed with their reasons.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from redqueen.conformal import conformal_threshold, first_alarm
from redqueen.language import base_task
from redqueen.monitor import running_max, time_matched_auroc, timestep_baseline
from redqueen.scenarios import load_scenarios
from redqueen.scores import SCORES, episode_scores
from redqueen.splits import CLASSIFICATION, by_registry_index
from redqueen.stats import auroc, task_bootstrap_ci, wilson_interval

# LIBERO-plus step limits per suite, from its task registry.
SUITE_MAX_STEPS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300,
                   "libero_90": 400, "libero_10": 520}
REGISTRY = Path(__file__).resolve().parent.parent / CLASSIFICATION
NAMES = (*SCORES, "timestep")
N_FOLDS, FOLD_SEED, N_BOOT = 10, 0, 10000
ALPHA = 0.1  # the alarm's allowed false-alarm rate unless --alpha says otherwise


def read_rows(root: Path) -> list[tuple[Path, dict]]:
    """Every row under root with the log it came from. One scenario twice means runs were mixed."""
    rows, seen = [], {}
    for jl in sorted(root.rglob("episodes.jsonl")):
        for line in open(jl):
            row = json.loads(line)
            key = (row["suite"], row["task_index"])
            if key in seen:
                raise SystemExit(f"{key[0]} task_index {key[1]} appears twice, in {seen[key]} and {jl}: "
                                 "two runs are mixed under this directory; nothing was scored")
            seen[key] = jl
            rows.append((jl, row))
    return rows


def load_series(path: Path) -> dict[str, np.ndarray]:
    """The score series of one episode. episode_scores would return zeros for most of what is refused here."""
    with np.load(path) as z:
        chunks, features, n_calls = z["chunks"], z["features"], len(z["chunk_step"])
        if chunks.ndim != 4 or len(chunks) != n_calls or chunks.shape[1] < 2:
            raise SystemExit(f"{path}: chunks have shape {chunks.shape} over {n_calls} policy calls; "
                             "need (calls, K >= 2, horizon, action dim)")
        if features.ndim != 2 or len(features) != n_calls or not features.shape[1]:
            raise SystemExit(f"{path}: features have shape {features.shape} over {n_calls} policy calls; "
                             "need one non-empty vector per call")
        if not (np.isfinite(chunks).all() and np.isfinite(features).all()):
            raise SystemExit(f"{path}: chunks or features are not finite")
        return episode_scores(z)


def valid_rows(root: Path) -> tuple[list[tuple[Path, dict, Path]], Counter, int]:
    """((log, row, .npz) of every valid row, invalid reasons, number of invalid rows). A valid row
    without its .npz stops here.
    """
    valid, missing, reasons, n_invalid = [], [], Counter(), 0
    for jl, row in read_rows(root):
        if not row["valid"]:
            n_invalid += 1
            reasons.update(row.get("invalid_reasons") or ["no reason recorded"])
            continue
        path = jl.parent / row["file"]  # each row resolves against its own episodes.jsonl (P12)
        if not path.exists():
            missing.append(path)
        valid.append((jl, row, path))
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(valid)} valid episodes have no .npz file, so the sample would silently "
            "change; nothing was scored. Missing:\n"
            + "\n".join(f"  {m.relative_to(root) if m.is_relative_to(root) else m}" for m in missing))
    return valid, reasons, n_invalid


def invalid_line(n_invalid: int, reasons: Counter) -> str:
    why = "; ".join(f"{n} x {reason}" for reason, n in sorted(reasons.items()))
    return f"invalid episodes, excluded: {n_invalid}" + (f" ({why})" if why else "")


def load_run(root: Path) -> tuple[list[dict], Counter, int]:
    """(valid episodes in (suite, task index) order, invalid reasons, number of invalid rows)."""
    episodes = []
    valid, reasons, n_invalid = valid_rows(root)
    for jl, row, path in valid:
        if row["suite"] not in SUITE_MAX_STEPS:
            raise ValueError(f"unknown suite {row['suite']!r} in {jl} (file {row['file']}): "
                             f"no step limit for the timestep baseline; known: {sorted(SUITE_MAX_STEPS)}")
        series = load_series(path)
        # The baseline must be normalized by the SUITE's step limit, not the episode's own
        # length: dividing by its own length ends every episode at 1.0 and hides the leak
        # this baseline exists to expose.
        series["timestep"] = timestep_baseline(len(series[SCORES[0]]), SUITE_MAX_STEPS[row["suite"]])
        episodes.append({"row": row, "series": series})
    episodes.sort(key=lambda e: (e["row"]["suite"], e["row"]["task_index"]))
    return episodes, reasons, n_invalid


def tasks_and_families(episodes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Base task and perturbation family of each episode, matched by (suite, registry index) (I5)."""
    registry = by_registry_index(load_scenarios(REGISTRY)[0])
    tasks, families = [], []
    for e in episodes:
        row = e["row"]
        s = registry.get((row["suite"], int(row["task_index"])))
        if s is None or base_task(s.name) != base_task(row["task_name"]):
            raise SystemExit(f"{row['suite']} task_index {row['task_index']} (task_name {row['task_name']!r}) "
                             f"does not match the registry in {REGISTRY}; nothing was scored")
        tasks.append(base_task(s.name))
        families.append(s.family)
    return np.array(tasks), np.array(families)


def seeded_folds(tasks: np.ndarray, failed: np.ndarray, seed: int) -> np.ndarray:
    """A fold per episode. Successes and failures are each spread evenly over the folds, both over all
    episodes and within every task, so each fold is calibrated on about nine tenths of the successes.
    """
    rng = np.random.default_rng(seed)
    order = []
    for outcome in (False, True):
        for t in np.unique(tasks):
            order.extend(rng.permutation(np.flatnonzero((tasks == t) & (failed == outcome))))
    folds = np.empty(len(tasks), dtype=int)
    folds[order] = np.arange(len(tasks)) % N_FOLDS  # dealt in turn, one (outcome, task) block after another
    return folds


def held_out_alarm(series: list[np.ndarray], failed: np.ndarray, groups: np.ndarray,
                   alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Judges each episode with a threshold fitted on the successful episodes outside its group.

    Returns per episode (threshold, number of calibration successes, first-alarm step or nan). An infinite
    threshold means too few calibration successes for alpha: the episode is not judged.
    """
    peak = np.array([running_max(s)[-1] for s in series])
    thr, n_cal = np.full(len(series), np.inf), np.zeros(len(series), dtype=int)
    for g in np.unique(groups):
        cal = peak[(groups != g) & ~failed]
        n_cal[groups == g] = len(cal)
        if len(cal):
            thr[groups == g] = conformal_threshold(cal, alpha)
    first = [first_alarm(running_max(s), t) for s, t in zip(series, thr, strict=True)]
    return thr, n_cal, np.array([np.nan if step is None else step for step in first])


def pooled_line(label: str, mask: np.ndarray, first: np.ndarray, tasks: np.ndarray) -> str:
    """Alarm rate over the judged episodes in `mask`, with both intervals and the first-alarm steps."""
    alarmed = mask & ~np.isnan(first)
    k, n = int(alarmed.sum()), int(mask.sum())
    if not n:
        return f"    {label} no estimate (n=0)"
    names = np.unique(tasks)
    low, high, empty = task_bootstrap_ci([np.sum(alarmed & (tasks == t)) for t in names],
                                         [np.sum(mask & (tasks == t)) for t in names], n_boot=N_BOOT)
    by_task = "no estimate" if np.isnan(low) else f"{100 * low:.0f}..{100 * high:.0f}%, {empty} empty draws"
    lo, hi = wilson_interval(k, n)
    steps = first[alarmed]
    when = f"median {np.median(steps):g} ({steps.min():g}..{steps.max():g})" if k else "none"
    return (f"    {label} {k}/{n} {100 * k / n:.0f}% (Wilson {100 * lo:.0f}..{100 * hi:.0f}%; "
            f"tasks {by_task}); first alarm step: {when}")


def count_cell(label: str, k: int, n: int) -> str:
    if not n:
        return f"{label} no estimate (n=0)"
    lo, hi = wilson_interval(k, n)
    return f"{label} {k}/{n} {100 * k / n:.0f}% ({100 * lo:.0f}..{100 * hi:.0f}%)"


def rate_cell(label: str, mask: np.ndarray, first: np.ndarray) -> str:
    """Alarmed episodes of the ones in `mask`."""
    return count_cell(label, int(np.sum(mask & ~np.isnan(first))), int(mask.sum()))


def group_line(member: np.ndarray, failed: np.ndarray, thr: np.ndarray, first: np.ndarray) -> str:
    """Caught, false alarms and first alarm of one task's or family's judged episodes, and any not judged."""
    judged = member & np.isfinite(thr)
    caught = first[judged & failed]
    caught = caught[~np.isnan(caught)]
    step = f"{np.median(caught):g}" if caught.size else "-"
    line = (f"    {rate_cell('caught', judged & failed, first):<34} | "
            f"{rate_cell('false alarms', judged & ~failed, first):<40} | first alarm step {step:<6}")
    skipped = member & ~judged
    if skipped.any():
        line += f" | not judged {np.sum(skipped & failed)} failures, {np.sum(skipped & ~failed)} successes"
    return line


def print_pooled(results: dict, failed: np.ndarray, tasks: np.ndarray) -> None:
    print("\nPooled")
    for (name, row), (thr, n_cal, first) in results.items():
        judged = np.isfinite(thr)
        span = f"{thr[judged].min():.4g}..{thr[judged].max():.4g}" if judged.any() else "none"
        print(f"  {name}, {row}: threshold {span} from {n_cal.min()}..{n_cal.max()} successes")
        print(pooled_line("caught", judged & failed, first, tasks))
        print(pooled_line("false alarms", judged & ~failed, first, tasks))
        if not judged.all():
            print(f"    not judged (no threshold): {np.sum(~judged & failed)} failures, "
                  f"{np.sum(~judged & ~failed)} successes")


def held_out_results(episodes: list[dict], failed: np.ndarray, tasks: np.ndarray, alpha: float) -> dict:
    """held_out_alarm of every score and the timestep baseline, keyed (name, "unseen task" | "seen task")."""
    rows = {"unseen task": tasks, "seen task": seeded_folds(tasks, failed, FOLD_SEED)}
    return {(name, row): held_out_alarm([e["series"][name] for e in episodes], failed, groups, alpha)
            for name in NAMES for row, groups in rows.items()}


def print_alarm(episodes: list[dict], failed: np.ndarray, tasks: np.ndarray, families: np.ndarray,
                alpha: float) -> None:
    results = held_out_results(episodes, failed, tasks, alpha)
    print(f"\nHeld-out conformal alarm at alpha={alpha} (threshold from successful episodes only, "
          "never from the judged one)\n"
          "  unseen task: fitted on the successes of the other base tasks\n"
          f"  seen task:   fitted on the successes outside the episode's fold ({N_FOLDS} folds, "
          f"seed {FOLD_SEED})\n"
          f"  Wilson: 95%. tasks: 95%, resampling whole base tasks ({N_BOOT} draws, thresholds not refitted);\n"
          "  empty draws held no such episode. A rate of 0% or 100% gives a zero-width tasks interval, which "
          "is not certainty.\n"
          "  First alarm: the first 0-based step at which the score is above the threshold (by task and family: "
          "median over the caught failures).")
    print_pooled(results, failed, tasks)
    print("\nBy base task")
    for (name, row), (thr, n_cal, first) in results.items():
        print(f"  {name}, {row}")
        for t in np.unique(tasks):
            line = group_line(tasks == t, failed, thr, first)
            if row == "unseen task":  # one threshold per task; in the seen row it differs by fold
                i = np.flatnonzero(tasks == t)[0]
                value = f"{thr[i]:.4g}" if np.isfinite(thr[i]) else "none"
                line += f" | threshold {value} from {n_cal[i]}"
            print(f"{line} | {t}")
    print("\nBy family")
    for (name, row), (thr, _, first) in results.items():
        print(f"  {name}, {row}")
        for f in np.unique(families):
            print(f"{group_line(families == f, failed, thr, first)} | {f}")


def print_auroc(episodes: list[dict], failed: np.ndarray, at: list[int]) -> None:
    header = f"{'score':<16}{'naive':>8}" + "".join(f"{'t=' + str(t):>8}" for t in at)
    print("\n" + header)
    print("-" * len(header))
    for name in NAMES:
        series = [e["series"][name] for e in episodes]
        finals = np.array([running_max(s)[-1] for s in series])
        row = f"{name:<16}{auroc(finals, failed):>8.3f}"
        for t in at:
            v = time_matched_auroc(series, failed, t)
            alive = sum(len(s) > t for s in series)
            row += f"{v:>8.3f}" if alive >= 4 and np.isfinite(v) else f"{'--':>8}"
        print(row)
    print("\nepisodes alive at each step: " + ", ".join(
        f"t={t}: {sum(len(e['series']['timestep']) > t for e in episodes)}" for t in at))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--alpha", type=float, default=ALPHA, help="allowed false-alarm rate")
    p.add_argument("--at", nargs="+", type=int, default=[50, 100, 150, 200, 300])
    a = p.parse_args()

    episodes, reasons, n_invalid = load_run(Path(a.dir))
    suites = sorted({e["row"]["suite"] for e in episodes})
    # Matched before anything is printed, so that a row that cannot be matched leaves no table behind.
    grouping = tasks_and_families(episodes) if suites == ["libero_10"] else None
    failed = np.array([not e["row"]["success"] for e in episodes], dtype=bool)
    n_fail, n_ok = int(failed.sum()), int((~failed).sum())
    print(f"{len(episodes)} valid episodes: {n_fail} failed, {n_ok} succeeded")
    print(invalid_line(n_invalid, reasons))
    if n_fail == 0 or n_ok == 0:
        raise SystemExit("AUROC needs both failures and successes; run more variants")

    print_auroc(episodes, failed, a.at)
    if grouping is None:
        print("\nNo held-out alarm: D-10 is defined over LIBERO-10's base tasks, and this log holds "
              + ", ".join(suites))
    else:
        print_alarm(episodes, failed, *grouping, a.alpha)
    print("\nLead time needs an irrecoverable-failure rule, which does not exist yet: "
          "a first-alarm step is not a lead time.")


if __name__ == "__main__":
    main()
