"""E2: adversary lift over uniform sampling, from a finished search run.

  python scripts/analyze_search.py <search dir> [--classification configs/task_classification.json]

Lift is the valid-failure rate of the adversary divided by that of uniform sampling, over
the same per-arm episode budget, with a percentile bootstrap interval. Rates count only
valid episodes: a scenario the validity gate rejects is excluded from both numerator and
denominator, so an adversary cannot raise its lift by drifting toward impossible scenes.

Failure count alone is not enough to call the adversary useful, so three more numbers are
printed beside it:
  cells with a failure  an adversary that mines one easy cell scores well on lift and is
                        still useless to the loop, which needs failures to fine-tune on.
                        "cells hit" beside it is how many cells the arm's valid episodes reached.
  invalid episodes      the validity gate's workload per arm. A rising share for the
                        adversary is the signature of reward hacking against the gate.
  raw hits              valid episodes where LIBERO's predicate fired at least once. Far above the
                        success count means the stable-success hold is not completing, which is a
                        harness fault rather than a result about the policy.
A valid episode whose (suite, task index) is not in the registry is counted in "unmatched". It
stays in the failure rate, but no cell is credited for it.

Then, to show where a lift comes from: invalid episodes by reason; per family and arm the budget share
(over all the arm's episodes, since invalid ones spend budget too) and the failure rate of its valid
episodes, with unmatched rows as a group of their own; and the failure rate outside Language
Instructions, a diagnostic only. With both an adversary and a uniform arm it ends with the lift ceiling
and one VERDICT line, by the rule fixed before the run (PLAN T3, step 3.3), first match wins:
fewer than 180 valid episodes in either arm, a pipeline check; uniform failure rate at least 95%,
saturated; lift interval entirely above 1, the adversary finds failures faster; entirely below 1,
unexpected; otherwise, or with no uniform failure (no lift), inconclusive. Every verdict exits 0.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from redqueen.originals import refuse_original_tasks
from redqueen.scenarios import FAMILIES, load_scenarios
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
LANGUAGE = "Language Instructions"
UNMATCHED = "unmatched"
MIN_VALID = 180      # per arm; below this the run is a pipeline check
SATURATED = 0.95     # uniform failure rate at which there is no verdict


def registered(row: dict):
    """The row's scenario, or None if it is not in the registry."""
    return scenario_at.get((row.get("suite"), int(row["task_index"])))


def family_of(row: dict) -> str:
    scenario = registered(row)
    return scenario.family if scenario else UNMATCHED


def rate_columns(failures: int, n: int) -> str:
    if not n:
        return f"{'-':>8}{'-':>18}"
    lo, hi = wilson_interval(failures, n)
    return f"{failures / n:>8.3f}{f'{lo:.3f} to {hi:.3f}':>18}"


summary, fails, rows_of = {}, {}, {}
for name, path in arms.items():
    rows = rows_of[name] = [json.loads(line) for line in open(path)]
    refuse_original_tasks(rows, path)
    valid = [r for r in rows if r["valid"]]
    failed = np.array([not r["success"] for r in valid], dtype=bool)
    scenario_of = [registered(r) for r in valid]
    cells_hit = {s.cell for s in scenario_of if s}
    cells_failing = {s.cell for s, r in zip(scenario_of, valid, strict=True) if s and not r["success"]}
    per_round = defaultdict(int)
    for r in valid:
        if not r["success"]:
            per_round[r.get("round", 0)] += 1
    summary[name] = {"episodes": len(rows), "invalid": len(rows) - len(valid),
                     "valid": len(valid), "failures": int(failed.sum()),
                     "raw_hits": sum(r.get("first_success_step") is not None for r in valid),
                     "cells_hit": len(cells_hit), "failing": len(cells_failing),
                     "unmatched": scenario_of.count(None), "per_round": dict(per_round)}
    fails[name] = failed

print(f"{'arm':<12}{'episodes':>9}{'invalid':>9}{'failures':>9}{'rate':>8}{'95% interval':>18}"
      f"{'raw hits':>10}{'cells hit':>11}{'cells failing':>15}{'unmatched':>11}")
for name, s in summary.items():
    lo, hi = wilson_interval(s["failures"], s["valid"])
    print(f"{name:<12}{s['episodes']:>9}{s['invalid']:>9}{s['failures']:>9}"
          f"{s['failures'] / max(s['valid'], 1):>8.3f}{f'{lo:.3f} to {hi:.3f}':>18}"
          f"{s['raw_hits']:>10}{s['cells_hit']:>11}{s['failing']:>15}{s['unmatched']:>11}")

both_arms = {"adversary", "uniform"} <= set(fails)
if both_arms:
    # With no valid uniform episode there is nothing to resample (the bootstrap would crash).
    lift, lo, hi = (bootstrap_lift_ci(fails["adversary"], fails["uniform"], seed=a.seed)
                    if len(fails["uniform"]) else (float("nan"),) * 3)
    print(f"\nlift {lift:.2f}x  95% interval {lo:.2f} to {hi:.2f}"
          f"  (budget {len(fails['adversary'])} vs {len(fails['uniform'])} valid episodes)")
    if lo <= 1.0 <= hi:
        print("The interval covers 1.0: this run does not show the adversary beating uniform.")
    if all(s["valid"] and s["failures"] == s["valid"] for s in summary.values()):
        print("Every valid episode failed in both arms, so the rate is saturated: the lift is 1.0\n"
              "by construction and no episode budget can separate the arms. Compare the failure\n"
              "count with 'raw hits' above, then move to scenarios the policy sometimes solves\n"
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

print("\ninvalid episodes by reason (an episode can have more than one)")
for name, rows in rows_of.items():
    reasons = Counter(reason for r in rows if not r["valid"]
                      for reason in r["invalid_reasons"] or ["no reason recorded"])
    listed = ", ".join(f"{reason} x{n}" for reason, n in sorted(reasons.items()))
    print(f"  {name}: {summary[name]['invalid']} invalid" + (f"; {listed}" if listed else ""))

by_family = {name: defaultdict(list) for name in rows_of}
for name, rows in rows_of.items():
    for r in rows:
        by_family[name][family_of(r)].append(r)
# Families neither arm ran are left out; the unmatched group is always shown, so the shares add up in view.
families = [f for f in FAMILIES if any(f in groups for groups in by_family.values())] + [UNMATCHED]
share = {name: {f: len(by_family[name].get(f, [])) / max(len(rows), 1) for f in families}
         for name, rows in rows_of.items()}

print("\nby family (budget share: of all the arm's episodes, invalid ones included, since they spend budget;\n"
      "failure rate: of its valid episodes)")
print(f"{'family':<23}{'arm':<12}{'episodes':>9}{'budget share':>14}{'valid':>7}{'failures':>10}"
      f"{'rate':>8}{'95% interval':>18}")
for f in families:
    for name in rows_of:
        group = by_family[name].get(f, [])
        valid = [r for r in group if r["valid"]]
        failures = sum(not r["success"] for r in valid)
        print(f"{f:<23}{name:<12}{len(group):>9}{share[name][f]:>14.1%}{len(valid):>7}{failures:>10}"
              + rate_columns(failures, len(valid)))

print(f"\noutside {LANGUAGE} (diagnostic, not a fair test; unmatched episodes are left out)\n"
      "The adversary's share here depends on its own outcomes.")
for name, rows in rows_of.items():
    outside = [r for r in rows if r["valid"] and family_of(r) not in (LANGUAGE, UNMATCHED)]
    failures, n = sum(not r["success"] for r in outside), len(outside)
    text = f"  {name}: {failures} of {n} valid episodes failed, "
    if n:
        low, high = wilson_interval(failures, n)
        print(text + f"rate {failures / n:.3f}, 95% interval {low:.3f} to {high:.3f}")
    else:
        print(text + "no rate")

if not both_arms:
    print("\nno verdict: the rule compares the adversary and uniform arms; this run has: " + ", ".join(fails))
    raise SystemExit(0)

adversary, uniform = summary["adversary"], summary["uniform"]
ceiling = (f"{uniform['valid'] / uniform['failures']:.2f}x" if uniform["failures"]
           else "undefined, uniform sampling has no valid failures")
print(f"\nlift ceiling (1 / uniform failure rate): {ceiling}")

interval = f"lift {lift:.2f}x, 95% interval {lo:.4f} to {hi:.4f}"
if min(adversary["valid"], uniform["valid"]) < MIN_VALID:
    counts = "; ".join(f"{n} {summary[n]['valid']} valid, {summary[n]['invalid']} invalid"
                       for n in ("adversary", "uniform"))
    verdict = (f"fewer than {MIN_VALID} valid episodes in an arm ({counts}): a pipeline check, not a verdict. "
               "Explain the invalid episodes first.")
elif uniform["failures"] / uniform["valid"] >= SATURATED:
    verdict = (f"saturated, no verdict. The uniform failure rate is {uniform['failures'] / uniform['valid']:.3f} "
               f"({uniform['failures']}/{uniform['valid']}), at least {SATURATED:.0%}. Find out why it is so far "
               "above the 82% in T1.")
elif not uniform["failures"]:
    verdict = (f"inconclusive: the lift is undefined, uniform sampling failed 0 of {uniform['valid']} valid "
               "episodes. Nothing is claimed.")
elif lo > 1.0:
    shares = ", ".join(f"{f} {share['adversary'][f]:.1%} vs {share['uniform'][f]:.1%}" for f in families)
    claim = ("its Language Instructions share is above uniform's, so the claim is that it finds the Language "
             "weakness, with no claim about finer learning."
             if share["adversary"].get(LANGUAGE, 0) > share["uniform"].get(LANGUAGE, 0)
             else "its Language Instructions share is not above uniform's.")
    verdict = (f"the adversary finds failures faster than uniform sampling ({interval}); budget share per family, "
               f"adversary vs uniform: {shares}; {claim}")
elif hi < 1.0:
    verdict = f"unexpected: the lift interval lies entirely below 1 ({interval}). Stop and investigate."
else:
    verdict = (f"inconclusive ({interval}). Nothing is claimed. Do not rerun with new seeds until one passes.")
print(f"VERDICT: {verdict}")
