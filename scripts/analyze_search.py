"""E2: adversary lift over uniform sampling, from a finished search run.

  python scripts/analyze_search.py <search dir> [--classification configs/task_classification.json]

Lift is the valid-failure rate of the adversary divided by that of uniform sampling, over
the same per-arm episode budget, with a percentile bootstrap interval. Rates count only
valid episodes: a scenario the validity gate rejects is excluded from both numerator and
denominator, so an adversary cannot raise its lift by drifting toward impossible scenes.

Failure count alone is not enough to call the adversary useful, so two more numbers are
printed beside it:
  cells with a failure  an adversary that mines one easy cell scores well on lift and is
                        still useless to the loop, which needs failures to fine-tune on.
  invalid episodes      the validity gate's workload per arm. A rising share for the
                        adversary is the signature of reward hacking against the gate.
  touched               episodes where LIBERO's predicate fired at least once. Far above the
                        success count means the stable-success hold is not completing, which
                        is a harness fault rather than a result about the policy.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from redqueen.scenarios import load_scenarios
from redqueen.splits import by_registry_index
from redqueen.stats import bootstrap_lift_ci, wilson_interval

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--classification", default="configs/task_classification.json")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

root = Path(a.dir)
arms = {d.name: d / "episodes.jsonl" for d in sorted(root.iterdir())
        if d.is_dir() and (d / "episodes.jsonl").exists()}
if not arms:
    raise SystemExit(f"no arm directories with episodes.jsonl under {root}")

scenarios, _ = load_scenarios(a.classification)
# Keyed by (suite, index): LIBERO-plus numbers every suite from 1.
scenario_at = by_registry_index(scenarios)


def cell(row):
    s = scenario_at.get((row.get("suite"), int(row["task_index"])))
    return None if s is None else s.cell


summary, fails = {}, {}
for name, path in arms.items():
    rows = [json.loads(line) for line in open(path)]
    valid = [r for r in rows if r["valid"]]
    failed = np.array([not r["success"] for r in valid], dtype=bool)
    touched = {cell(r) for r in valid}
    failing = {cell(r) for r in valid if not r["success"]}
    per_round = defaultdict(int)
    for r in valid:
        if not r["success"]:
            per_round[r.get("round", 0)] += 1
    summary[name] = {"episodes": len(rows), "invalid": len(rows) - len(valid),
                     "valid": len(valid), "failures": int(failed.sum()),
                     "raw_hits": sum(r.get("first_success_step") is not None for r in valid),
                     "touched": len(touched), "failing": len(failing), "per_round": dict(per_round)}
    fails[name] = failed

print(f"{'arm':<12}{'episodes':>9}{'invalid':>9}{'failures':>9}{'rate':>8}{'95% interval':>18}"
      f"{'touched':>9}{'cells hit':>11}{'cells failing':>15}")
for name, s in summary.items():
    lo, hi = wilson_interval(s["failures"], s["valid"])
    print(f"{name:<12}{s['episodes']:>9}{s['invalid']:>9}{s['failures']:>9}"
          f"{s['failures'] / max(s['valid'], 1):>8.3f}{f'{lo:.3f} to {hi:.3f}':>18}"
          f"{s['raw_hits']:>9}{s['touched']:>11}{s['failing']:>15}")

if {"adversary", "uniform"} <= set(fails):
    lift, lo, hi = bootstrap_lift_ci(fails["adversary"], fails["uniform"], seed=a.seed)
    print(f"\nlift {lift:.2f}x  95% interval {lo:.2f} to {hi:.2f}"
          f"  (budget {len(fails['adversary'])} vs {len(fails['uniform'])} valid episodes)")
    if lo <= 1.0 <= hi:
        print("The interval covers 1.0: this run does not show the adversary beating uniform.")
    if all(s["valid"] and s["failures"] == s["valid"] for s in summary.values()):
        print("Every valid episode failed in both arms, so the rate is saturated: the lift is 1.0\n"
              "by construction and no episode budget can separate the arms. Compare the failure\n"
              "count with 'touched' above, then move to scenarios the policy sometimes solves\n"
              "(search.py --levels) before reading this as a result.")
    rounds = sorted({r for s in summary.values() for r in s["per_round"]})
    print("\ncumulative valid failures by round")
    print(f"{'round':<8}" + "".join(f"{n:>12}" for n in summary))
    totals = dict.fromkeys(summary, 0)
    for r in rounds:
        for n in summary:
            totals[n] += summary[n]["per_round"].get(r, 0)
        print(f"{r:<8}" + "".join(f"{totals[n]:>12}" for n in summary))
else:
    print("\nBoth arms are needed for a lift; this run has: " + ", ".join(fails))
