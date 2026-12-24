"""Print 0-based task indices for lerobot's --env.task_ids, from the loop pool or validation split.

  python scripts/sample_ids.py --n 20 --seed 0      ->  [12,480,...]

Only the open splits can be sampled: the loop pool (the default) and, with --split validation,
the validation split. The sealed tiers cannot be loaded here (redqueen/splits.py). The draw is
spread evenly over (family, level) cells so a small sample still covers every loop family.

--drop-defective leaves out the scenarios in redqueen.splits.DEFECTIVE, lists them on stderr and refuses
an --n above what is left. It is off by default, so that earlier draws can be repeated.
"""
import argparse
import random
import sys

from redqueen.scenarios import by_cell, load_scenarios
from redqueen.splits import DEFECTIVE, drop_defective, load_split

p = argparse.ArgumentParser()
p.add_argument("--manifest", default="configs/exam_manifest.json")
p.add_argument("--classification", default="configs/task_classification.json")
p.add_argument("--n", type=int, default=20)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--split", choices=["loop_pool", "validation"], default="loop_pool",
               help="sealed tiers are never available here")
p.add_argument("--n-all", action="store_true", help="take every eligible variant (ignores --n)")
p.add_argument("--shard", default="0/1", help="i/N: keep every N-th id starting at i (for job arrays)")
p.add_argument("--suite", help="diagnostics only: sample a suite that is NOT in the exam manifest")
p.add_argument("--levels", nargs="+", type=int)
p.add_argument("--families", nargs="+")
p.add_argument("--drop-defective", action="store_true", help="leave out the scenarios with defective instructions")
p.add_argument("--table", action="store_true", help="print index, family, level, name instead of the id list")
a = p.parse_args()

eligible = load_split(a.split, a.manifest, a.classification)
if a.suite:
    if a.suite in {s.suite for s in eligible}:
        raise SystemExit(f"{a.suite} is covered by the exam manifest; sample it through the loop pool only")
    eligible, _ = load_scenarios(a.classification, (a.suite,))
if a.drop_defective:  # before the filters, which may leave these ids out
    kept = []
    for suite in sorted({s.suite for s in eligible}):
        usable, defective = drop_defective([s for s in eligible if s.suite == suite], suite, a.split)
        kept += usable
        for s in defective:
            print(f"excluded {s.key} (registry index {s.registry_index}): {DEFECTIVE[s.key]}", file=sys.stderr)
    eligible = kept
if a.levels:
    eligible = [s for s in eligible if s.level in a.levels]
if a.families:
    eligible = [s for s in eligible if s.family in a.families]
if a.drop_defective and not a.n_all and a.n > len(eligible):
    raise SystemExit(f"--n {a.n} is above the {len(eligible)} scenarios left")
cells = by_cell(eligible)
rng = random.Random(a.seed)
# Round-robin over cells, in a seeded random cell order: with sorted cells a small
# sample would only ever reach the alphabetically first families.
queues = []
for c in sorted(cells):
    q = sorted(cells[c])
    rng.shuffle(q)
    queues.append(q)
rng.shuffle(queues)
if a.n_all:
    a.n = sum(len(q) for q in queues)
picked = []
while len(picked) < a.n and any(queues):
    for q in queues:
        if q and len(picked) < a.n:
            picked.append(q.pop())
picked.sort()
i, n_shards = (int(x) for x in a.shard.split("/"))
picked = picked[i::n_shards]
if a.table:
    for s in picked:
        print(s.registry_index, s.family, s.level, s.name, sep="\t")
else:
    print("[" + ",".join(str(s.registry_index) for s in picked) + "]")