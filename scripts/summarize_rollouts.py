"""Summarize logged rollouts: success among valid episodes, by family and level.

  python scripts/summarize_rollouts.py results/rollouts/<tag>      # any dir containing episodes.jsonl files
"""
import argparse
import collections
import json
from pathlib import Path

from redqueen.originals import refuse_original_tasks
from redqueen.scenarios import load_scenarios
from redqueen.splits import by_registry_index
from redqueen.stats import wilson_interval

p = argparse.ArgumentParser()
p.add_argument("dirs", nargs="+")
p.add_argument("--classification", default="configs/task_classification.json")
a = p.parse_args()

rows = [json.loads(line) for d in a.dirs for f in sorted(Path(d).rglob("episodes.jsonl")) for line in open(f)]
if not rows:
    raise SystemExit("no episodes.jsonl found")
refuse_original_tasks(rows, ", ".join(a.dirs))
scenario_at = by_registry_index(load_scenarios(a.classification)[0])
valid = [r for r in rows if r["valid"]]


def line(label, rs):
    k, n = sum(r["success"] for r in rs), len(rs)
    lo, hi = wilson_interval(k, n)
    return f"{label:<34} {k:>4}/{n:<4} {100*k/max(n,1):5.1f}%  ({100*lo:.0f}%..{100*hi:.0f}%)"


print(f"episodes {len(rows)}, invalid {len(rows) - len(valid)}",
      dict(collections.Counter(x for r in rows for x in r["invalid_reasons"])))
print(line("all valid", valid))
raw = sum(r["first_success_step"] is not None for r in valid)
print(f"{'touched success but not stable':<34} {raw - sum(r['success'] for r in valid):>4}")
groups = collections.defaultdict(list)
unmatched = 0
for r in valid:
    s = scenario_at.get((r["suite"], int(r["task_index"])))
    if s is None:
        unmatched += 1
        continue
    groups[(s.family, None)].append(r)
    groups[(s.family, s.level)].append(r)
for (fam, lvl), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1] or 0)):
    print(line(("  " if lvl else "") + (f"level {lvl}" if lvl else fam), rs))
print(f"{'valid episodes in no family row':<34} {unmatched:>4}  (suite and task index not in the registry)")
secs = [r["wall_s"] for r in rows]
print(f"seconds per episode: median {sorted(secs)[len(secs)//2]:.0f}")
