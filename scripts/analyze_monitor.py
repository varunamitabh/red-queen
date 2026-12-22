"""E1: can a runtime monitor tell a failing episode from a succeeding one, without cheating?

  python scripts/analyze_monitor.py <rollout dir> [--alpha 0.1]

Reports, for each score and for the timestep baseline:
  naive AUROC        over each episode's final running-max score. Inflated: failed
                     episodes run to the time limit, so elapsed time alone scores well.
  time-matched AUROC at fixed steps, among episodes still running then. The timestep
                     baseline scores 0.5 here by construction, so anything above 0.5 is
                     information the clock does not carry.
A score that beats the baseline naively but not time-matched has learned the clock.

Exits non-zero, before any table, if a valid row names an .npz that does not exist: dropping it
would change the AUROC sample without saying so. An unknown suite is an error, not a 520-step limit.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from redqueen.conformal import conformal_threshold, first_alarm
from redqueen.monitor import running_max, time_matched_auroc, timestep_baseline
from redqueen.scores import SCORES, episode_scores
from redqueen.stats import auroc, wilson_interval

# LIBERO-plus step limits per suite, from its task registry.
SUITE_MAX_STEPS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300,
                   "libero_90": 400, "libero_10": 520}

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--alpha", type=float, default=0.1, help="allowed false-alarm rate")
p.add_argument("--at", nargs="+", type=int, default=[50, 100, 150, 200, 300])
a = p.parse_args()

root = Path(a.dir)
episodes, failed, missing, n_valid = [], [], [], 0
for jl in sorted(root.rglob("episodes.jsonl")):
    for line in open(jl):
        row = json.loads(line)
        if not row["valid"]:
            continue
        n_valid += 1
        if row["suite"] not in SUITE_MAX_STEPS:
            raise ValueError(f"unknown suite {row['suite']!r} in {jl} (file {row['file']}): "
                             f"no step limit for the timestep baseline; known: {sorted(SUITE_MAX_STEPS)}")
        path = jl.parent / row["file"]  # each row resolves against its own episodes.jsonl (P12)
        if not path.exists():
            missing.append(path)
            continue
        with np.load(path) as z:
            series = episode_scores(z)
        n = len(next(iter(series.values())))
        # The baseline must be normalized by the SUITE's step limit, not the episode's own
        # length: dividing by its own length ends every episode at 1.0 and hides the leak
        # this baseline exists to expose.
        series["timestep"] = timestep_baseline(n, SUITE_MAX_STEPS[row["suite"]])
        episodes.append(series)
        failed.append(not row["success"])

if missing:
    raise SystemExit(f"{len(missing)} of {n_valid} valid episodes have no .npz file, so the AUROC sample "
                     "would silently change; nothing was scored. Missing:\n"
                     + "\n".join(f"  {m.relative_to(root) if m.is_relative_to(root) else m}" for m in missing))

failed = np.array(failed, dtype=bool)
n_fail, n_ok = int(failed.sum()), int((~failed).sum())
print(f"{len(episodes)} valid episodes: {n_fail} failed, {n_ok} succeeded")
if n_fail == 0 or n_ok == 0:
    raise SystemExit("AUROC needs both failures and successes; run more variants")

names = [*SCORES, "timestep"]
header = f"{'score':<16}{'naive':>8}" + "".join(f"{'t=' + str(t):>8}" for t in a.at)
print("\n" + header)
print("-" * len(header))
for name in names:
    series = [e[name] for e in episodes]
    finals = np.array([running_max(s)[-1] for s in series])
    row = f"{name:<16}{auroc(finals, failed):>8.3f}"
    for t in a.at:
        v = time_matched_auroc(series, failed, t)
        alive = sum(len(s) > t for s in series)
        row += f"{v:>8.3f}" if alive >= 4 and np.isfinite(v) else f"{'--':>8}"
    print(row)
print("\nepisodes alive at each step: " + ", ".join(
    f"t={t}: {sum(len(e['timestep']) > t for e in episodes)}" for t in a.at))

print(f"\nConformal alarm at alpha={a.alpha} (threshold from successful episodes only)")
for name in names:
    ok_max = np.array([running_max(e[name])[-1] for e, f in zip(episodes, failed, strict=True) if not f])
    thr = conformal_threshold(ok_max, a.alpha)
    if not np.isfinite(thr):
        print(f"  {name:<16} too few successes ({n_ok}) for alpha={a.alpha}")
        continue
    caught = [first_alarm(running_max(e[name]), thr) is not None
              for e, f in zip(episodes, failed, strict=True) if f]
    false = [first_alarm(running_max(e[name]), thr) is not None
             for e, f in zip(episodes, failed, strict=True) if not f]
    lo, hi = wilson_interval(sum(caught), len(caught))
    print(f"  {name:<16} threshold {thr:>9.4f}  caught {sum(caught)}/{len(caught)} failures "
          f"({100*lo:.0f}%..{100*hi:.0f}%)  false alarms {sum(false)}/{len(false)}")
print("\nLead time needs an irrecoverable step from privileged state, which is not logged yet.")
