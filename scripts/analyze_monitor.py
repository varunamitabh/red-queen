"""E1: can a runtime monitor tell a failing episode from a succeeding one, without cheating?

  python scripts/analyze_monitor.py <rollout dir> [--alpha 0.1]

Reports, for each score and for the baselines (timestep, perturbation family, action norm):
  naive AUROC        over each episode's final running-max score. Inflated: failed
                     episodes run to the time limit, so elapsed time alone scores well.
  time-matched AUROC at fixed steps, among episodes still running then. The timestep
                     baseline scores 0.5 here by construction, so anything above 0.5 is
                     information the clock does not carry.
  AUPRC              the same two ways, with failures as the positive class, beside the failure rate.
A score that beats the baseline naively but not time-matched has learned the clock.

E1's headline (D-11) is the time-matched AUROC within each perturbation family and base task, averaged over these
strata by success-failure pairs, at one matched step that episode lengths and outcomes choose. It comes with a
permutation p and, for the three scores only, a verdict. Family baseline, headline and verdict need LIBERO-10.

Then the conformal alarm (D-10), judged only on episodes its threshold never saw: with each
base task's threshold fitted on the other tasks' successes (unseen task), and in seeded folds
over episodes (seen task). The held-out alarm is defined for LIBERO-10 logs only.

Exits non-zero, before any table, rather than let the sample change without saying so: a valid row
that names a missing .npz, a scenario that appears twice, chunks or features that would make a score
silently 0 or nan, non-finite actions, no valid episode, a row that does not match the registry, or an unknown suite (no 520-step default).
Rows the validity gate rejected are left out, counted and printed with their reasons. A log with only one outcome
is not an error: what cannot be computed is printed as "--". Every verdict exits 0.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from redqueen.conformal import conformal_threshold, first_alarm
from redqueen.language import base_task
from redqueen.monitor import running_max, timestep_baseline, values_at
from redqueen.originals import refuse_original_tasks
from redqueen.scenarios import load_scenarios
from redqueen.scores import SCORES, action_norm, episode_scores
from redqueen.splits import CLASSIFICATION, by_registry_index
from redqueen.stats import (auroc, average_precision, stratified_auroc, stratified_permutation_p,
                            stratum_counts, task_bootstrap_ci, wilson_interval)

# LIBERO-plus step limits per suite, from its task registry.
SUITE_MAX_STEPS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300,
                   "libero_90": 400, "libero_10": 520}
REGISTRY = Path(__file__).resolve().parent.parent / CLASSIFICATION
NAMES = (*SCORES, "timestep")  # what the alarm is run on
BASELINES = ("timestep", "family", "action_norm")  # printed like the scores, never given a verdict
N_FOLDS, FOLD_SEED, N_BOOT = 10, 0, 10000
ALPHA = 0.1  # the alarm's allowed false-alarm rate unless --alpha says otherwise

# E1's verdict (PLAN T4 4.4, D-11), fixed before the run.
MATCH_STEPS = (50, 100, 150, 200, 300)
N_PERM, PERM_SEED = 20000, 0
VERDICT_ALPHA = 0.05 / len(SCORES)
MIN_VALID, MIN_SUCCESSES, MIN_SUCCESS_TASKS = 597, 60, 6  # 597 is 90% of the 663 scenarios run


def read_rows(root: Path) -> list[tuple[Path, dict]]:
    """Every row under root with the log it came from. One scenario twice means runs were mixed."""
    rows, seen = [], {}
    for jl in sorted(root.rglob("episodes.jsonl")):
        for line in open(jl):
            row = json.loads(line)
            refuse_original_tasks([row], jl)  # before the next check: their tasks repeat by design
            key = (row["suite"], row["task_index"])
            if key in seen:
                raise SystemExit(f"{key[0]} task_index {key[1]} appears twice, in {seen[key]} and {jl}: "
                                 "two runs are mixed under this directory; nothing was scored")
            seen[key] = jl
            rows.append((jl, row))
    return rows


def load_series(path: Path) -> dict[str, np.ndarray]:
    """The score series of one episode, and its action norm. episode_scores would return zeros for most of what
    is refused here.
    """
    with np.load(path) as z:
        chunks, features, n_calls, actions = z["chunks"], z["features"], len(z["chunk_step"]), z["actions"]
        if chunks.ndim != 4 or len(chunks) != n_calls or chunks.shape[1] < 2:
            raise SystemExit(f"{path}: chunks have shape {chunks.shape} over {n_calls} policy calls; "
                             "need (calls, K >= 2, horizon, action dim)")
        if features.ndim != 2 or len(features) != n_calls or not features.shape[1]:
            raise SystemExit(f"{path}: features have shape {features.shape} over {n_calls} policy calls; "
                             "need one non-empty vector per call")
        if not (np.isfinite(chunks).all() and np.isfinite(features).all()):
            raise SystemExit(f"{path}: chunks or features are not finite")
        if actions.ndim != 2 or not np.isfinite(actions).all():
            raise SystemExit(f"{path}: actions have shape {actions.shape} or are not finite; "
                             "need (steps, action dim)")
        return {**episode_scores(z), "action_norm": action_norm(actions)}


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


def number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if np.isfinite(value) else "--"


def print_table(corner: str, metric, episodes: list[dict], failed: np.ndarray, at: list[int],
                names: list[str]) -> None:
    """`metric` over the final running maximum (naive) and at each step of `at` (time-matched)."""
    header = f"{corner:<16}{'naive':>8}" + "".join(f"{'t=' + str(t):>8}" for t in at)
    print("\n" + header)
    print("-" * len(header))
    for name in names:
        series = [e["series"][name] for e in episodes]
        finals = np.array([running_max(s)[-1] for s in series])
        row = f"{name:<16}{number(metric(finals, failed)):>8}"
        for t in at:
            alive, values = values_at(series, t)
            row += f"{number(metric(values, failed[alive])) if alive.sum() >= 4 else '--':>8}"
        print(row)


def print_auc_tables(episodes: list[dict], failed: np.ndarray, at: list[int]) -> None:
    names = [n for n in (*SCORES, *BASELINES) if n in episodes[0]["series"]]
    print_table("score", auroc, episodes, failed, at, names)
    lengths = np.array([len(e["series"]["timestep"]) for e in episodes])
    print("\nepisodes alive at each step: " + ", ".join(f"t={t}: {np.sum(lengths > t)}" for t in at))
    print_table("AUPRC", average_precision, episodes, failed, at, names)
    columns = [("naive", failed)] + [(f"t={t}", failed[lengths > t]) for t in at]
    print(f"{'failure rate':<16}" + "".join(f"{number(f.mean() if f.size else np.nan):>8}" for _, f in columns))
    print("AUPRC takes failures as the positive class. The failure rate is what a random score gets.")
    print("Failure rate with n and 95% Wilson: " + "; ".join(count_cell(c, int(f.sum()), f.size) for c, f in columns))


def add_family_baseline(episodes: list[dict], failed: np.ndarray, families: np.ndarray) -> None:
    """Gives each episode its family's failure rate in this same log, which flatters the baseline."""
    for e, family in zip(episodes, families, strict=True):
        e["series"]["family"] = np.full(len(e["series"]["timestep"]), failed[families == family].mean())


def matched_time(lengths: np.ndarray, failed: np.ndarray) -> int | None:
    """The latest of MATCH_STEPS at which at least 90% of the successes are still running. Reads no score."""
    ok = lengths[~failed]
    steps = [t for t in MATCH_STEPS if ok.size and 10 * np.sum(ok > t) >= 9 * ok.size]
    return max(steps, default=None)


def unmatched_reason(n_ok: int) -> str:
    """Why matched_time found no step, over n_ok valid successes."""
    if not n_ok:
        return "no valid success"
    steps = ", ".join(str(s) for s in MATCH_STEPS)
    return f"no step of {steps} has at least 90% of the {n_ok} valid successes still running"


def step_values(episodes: list[dict], t: int, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(which episodes are still running at step t, their running maxima through t, one row per name)."""
    pairs = [values_at([e["series"][name] for e in episodes], t) for name in names]
    return pairs[0][0], np.array([values for _, values in pairs])


def strata_of(families: np.ndarray, tasks: np.ndarray) -> np.ndarray:
    """The headline's stratum of each episode: perturbation family x base task."""
    return np.array([f"{f} | {t}" for f, t in zip(families, tasks, strict=True)])


def task_sums(values: np.ndarray, failed: np.ndarray, tasks: np.ndarray,
              families: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(concordant pairs, pairs) of each base task, summed over its family strata."""
    sums = [stratum_counts(values[tasks == t], failed[tasks == t], families[tasks == t]).values()
            for t in np.unique(tasks)]
    return (np.array([sum(c for c, _ in s) for s in sums]),
            np.array([sum(n for _, n in s) for s in sums]))


def score_headlines(episodes: list[dict], failed: np.ndarray, tasks: np.ndarray, families: np.ndarray,
                    t: int | None, names: list[str]) -> dict:
    """{name: (headline, p, (task interval low, high, empty draws), within family only)} at step t."""
    nothing = (np.nan, np.nan, (np.nan, np.nan, 0), np.nan)
    if t is None:
        return dict.fromkeys(names, nothing)
    alive, values = step_values(episodes, t, names)
    f, task, family = failed[alive], tasks[alive], families[alive]
    cells = strata_of(family, task)
    p = stratified_permutation_p(values, f, cells, N_PERM, PERM_SEED)
    out = {}
    for name, v, p_value in zip(names, values, p, strict=True):
        hits, n = task_sums(v, f, task, family)
        interval = task_bootstrap_ci(hits, n, n_boot=N_BOOT)
        out[name] = (stratified_auroc(v, f, cells), float(p_value), interval, stratified_auroc(v, f, family))
    return out


def print_strata(episodes: list[dict], failed: np.ndarray, tasks: np.ndarray, families: np.ndarray,
                 t: int) -> tuple[int, int]:
    """Says which episodes, strata and tasks the headline at step t stands on. Returns (tasks with pairs, tasks)."""
    alive = np.array([len(e["series"]["timestep"]) > t for e in episodes])
    f, task, family = failed[alive], tasks[alive], families[alive]
    cells, no_score = strata_of(family, task), np.zeros(len(f))  # pairs depend on outcomes only
    used = stratum_counts(no_score, f, cells)
    pairs = task_sums(no_score, f, task, family)[1]
    without = np.setdiff1d(tasks, np.unique(task)[pairs > 0])
    n_tasks = len(np.unique(tasks))
    print(f"  Score at step t: its running maximum through t, over the valid episodes longer than t: "
          f"{alive.sum()} episodes ({np.sum(alive & failed)} failed, {np.sum(alive & ~failed)} succeeded).")
    print(f"  Strata with both outcomes: {len(used)} of {len(np.unique(cells))}, {pairs.sum()} pairs, "
          f"from {n_tasks - len(without)} of {n_tasks} base tasks.")
    print(f"  Tasks with no pairs ({len(without)}): " + ("; ".join(without) or "none"))
    return n_tasks - len(without), n_tasks


def print_families(episodes: list[dict], failed: np.ndarray, families: np.ndarray, t: int,
                   names: list[str]) -> None:
    alive, values = step_values(episodes, t, names)
    print(f"\n  AUROC within each family at step {t}, over all its tasks:")
    for family in np.unique(families):
        member = families[alive] == family
        labels = failed[alive][member]
        cells = ", ".join(f"{n} {number(auroc(v[member], labels))}" for n, v in zip(names, values, strict=True))
        print(f"    {family} (n={len(labels)}: {labels.sum()} failed, {np.sum(~labels)} succeeded): {cells}")


def print_steps(episodes: list[dict], failed: np.ndarray, tasks: np.ndarray, families: np.ndarray,
                names: list[str]) -> None:
    """The headline at every candidate step, without p."""
    print("\n  Headline at each step (the matched time is the primary one; the rest are secondary, without p):")
    print(f"  {'step':<16}" + "".join(f"{t:>8}" for t in MATCH_STEPS))
    columns = [step_values(episodes, t, names) for t in MATCH_STEPS]
    counts = [task_sums(values[0], failed[alive], tasks[alive], families[alive])[1].sum()
              for alive, values in columns]
    print(f"  {'pairs':<16}" + "".join(f"{int(n):>8}" for n in counts))
    for j, name in enumerate(names):
        row = ""
        for alive, values in columns:
            cells = strata_of(families[alive], tasks[alive])
            row += f"{number(stratified_auroc(values[j], failed[alive], cells)):>8}"
        print(f"  {name:<16}{row}")


def print_headline(episodes: list[dict], failed: np.ndarray, tasks: np.ndarray, families: np.ndarray) -> dict:
    """Prints D-11's headline with what it stands on, and returns what the verdict needs."""
    lengths = np.array([len(e["series"]["timestep"]) for e in episodes])
    t = matched_time(lengths, failed)
    ok = lengths[~failed]
    steps = ", ".join(str(s) for s in MATCH_STEPS)
    names = [*SCORES, *BASELINES]
    head = {"t": t, "why": "", "n_with": 0, "n_tasks": len(np.unique(tasks))}
    print("\nHeadline (D-11): the AUROC at matched time within perturbation family x base task, "
          "averaged by success-failure pairs")
    print("  It covers only tasks the policy sometimes solves: a stratum without both outcomes has no pair.")
    if t is None:
        head["why"] = unmatched_reason(ok.size)
        print(f"  Matched time: none: {head['why']}. The headline, p and interval are undefined.")
    else:
        print(f"  Matched time: step {t} ({np.sum(ok > t)} of {ok.size} valid successes still running, "
              f"{100 * np.mean(ok > t):.0f}%): the latest of steps {steps}\n  with at least 90% of them running. "
              "It is set by episode lengths and outcomes, never by a score.")
        head["n_with"], head["n_tasks"] = print_strata(episodes, failed, tasks, families, t)
    print(f"  p: two-sided about 0.5, outcomes shuffled within strata only ({N_PERM} shuffles, seed {PERM_SEED}).\n"
          f"  tasks 95%: resampling whole base tasks ({N_BOOT} draws); a description, not part of the verdict.\n"
          "  family only: the same average with the family alone as the stratum (diagnostic: clearly above the "
          "headline\n  means the score partly recognises hard tasks).")
    results = score_headlines(episodes, failed, tasks, families, t, names)
    head["scores"] = {name: result[:3] for name, result in results.items()}
    print(f"\n  {'score':<16}{'headline':>8}{'p':>10}{'family only':>13}  tasks 95% (empty draws)")
    for name, (value, p, (low, high, empty), family_only) in results.items():
        span = f"{number(low)}..{number(high)} ({empty})" if np.isfinite(low) else "no estimate"
        print(f"  {name:<16}{number(value):>8}{number(p, 5):>10}{number(family_only):>13}  {span}")
    print("  Baselines, no verdict. timestep: the elapsed steps.\n"
          "  family: the failure rate of the episode's family in this same log, which flatters it.\n"
          "  action_norm: the L2 norm of the action sent to the simulator at the step (higher = failure).")
    if t is not None:
        print_families(episodes, failed, families, t, names)
    print_steps(episodes, failed, tasks, families, names)
    return head


def gate(n_valid: int, n_ok: int, n_ok_tasks: int) -> str | None:
    """Why no score can be judged on this run, by the first two cases of PLAN T4 4.4, or None."""
    if n_valid < MIN_VALID:
        return (f"pipeline check, not a verdict: {n_valid} valid episodes, fewer than {MIN_VALID} (90% of the 663 "
                "scenarios). Explain the missing or invalid episodes first.")
    if n_ok < MIN_SUCCESSES or n_ok_tasks < MIN_SUCCESS_TASKS:
        return (f"too few to judge: {n_ok} successes in {n_ok_tasks} base tasks, and it takes {MIN_SUCCESSES} in "
                f"{MIN_SUCCESS_TASKS}. Report the counts and the alarm table; claim nothing.")
    return None


def score_verdict(name: str, value: float, p: float, interval: tuple, n_with: int, n_tasks: int) -> str:
    """One score's verdict from its headline, by the third case of PLAN T4 4.4."""
    if not np.isfinite(value):
        return f"{name}: no verdict: no stratum holds both outcomes at the matched time"
    if p < VERDICT_ALPHA and value > 0.5:
        return (f"{name}: predicts failure beyond elapsed time, perturbation family and task, on the tasks the "
                f"policy sometimes solves ({n_with} of {n_tasks} base tasks contribute): headline {value:.3f}, "
                f"p = {p:.5f} < {VERDICT_ALPHA:.5f}")
    if p < VERDICT_ALPHA and value < 0.5:
        return (f"{name}: unexpected, REVERSED: headline {value:.3f}, below 0.5, with p = {p:.5f} < "
                f"{VERDICT_ALPHA:.5f}. Claim nothing and investigate; the sign is not flipped.")
    return (f"{name}: inconclusive, claim nothing: headline {value:.3f}, p = {p:.5f} (threshold "
            f"{VERDICT_ALPHA:.5f}), tasks 95% {number(interval[0])}..{number(interval[1])}")


def verdict_lines(failed: np.ndarray, tasks: np.ndarray, head: dict) -> list[str]:
    """PLAN T4 4.4 on one set of episodes, the first case that applies: why no score is judged, or one verdict
    per score.
    """
    reason = gate(len(failed), int(np.sum(~failed)), len(np.unique(tasks[~failed])))
    if reason is None and head["t"] is None:
        reason = f"no verdict: {head['why']}"
    if reason:
        return [reason]
    return [score_verdict(name, *head["scores"][name], head["n_with"], head["n_tasks"]) for name in SCORES]


def print_verdict(failed: np.ndarray, tasks: np.ndarray, head: dict) -> None:
    print("\nVERDICT (PLAN T4, 4.4: the first case that applies)")
    for line in verdict_lines(failed, tasks, head):
        print(f"  {line}")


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
    print(f"{len(episodes)} valid episodes: {failed.sum()} failed, {np.sum(~failed)} succeeded")
    print(invalid_line(n_invalid, reasons))
    if not episodes:
        raise SystemExit(f"no valid episode under {a.dir}: nothing to analyse")

    if grouping:
        add_family_baseline(episodes, failed, grouping[1])
    print_auc_tables(episodes, failed, a.at)
    if grouping is None:
        head = None
        print("\nNo held-out alarm: D-10 is defined over LIBERO-10's base tasks, and this log holds "
              + ", ".join(suites) + "\nNo headline and no verdict: D-11 is defined over the same tasks.")
    else:
        head = print_headline(episodes, failed, *grouping)
        print_alarm(episodes, failed, *grouping, a.alpha)
    print("\nLead time is not computed here (scripts/analyze_lead.py does it): "
          "a first-alarm step is not a lead time.")
    if head:
        print_verdict(failed, grouping[0], head)


if __name__ == "__main__":
    main()
