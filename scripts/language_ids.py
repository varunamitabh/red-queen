"""Draw the scenarios for T2's language check: N/10 Language Instructions variants of each LIBERO-10 base task.

  python scripts/language_ids.py --n 60 --seed 1      ->  [12,480,...]

Prints 0-based task indices for lerobot's --env.task_ids, from the loop pool only (redqueen/splits.py cannot
load a sealed tier). N must be a multiple of 10, and every base task contributes the same number.
"""
from __future__ import annotations

import argparse
import random
import sys

from redqueen.scenarios import Scenario
from redqueen.splits import load_split

SUITE, FAMILY, N_BASE_TASKS = "libero_10", "Language Instructions", 10
# 1-based ids as in task_classification.json (registry index = id - 1). Both are upstream defects in LIBERO-plus's
# instruction text (PLAN T2), so a failure on them says nothing about rewording.
DEFECTIVE_IDS = {
    1401: "the text is 'Here are 20 variations of the given instruction ...': the task is never stated",
    1292: "the text has 54 words and probably exceeds SmolVLA's 48-token limit",
}


def draw(scenarios: list[Scenario], n: int, seed: int) -> list[int]:
    """n registry indices, the same number from each base task, without the defective ids."""
    if n <= 0 or n % N_BASE_TASKS:
        raise ValueError(f"N={n} is not a positive multiple of {N_BASE_TASKS}")
    eligible: dict[str, list[Scenario]] = {}
    for s in sorted(scenarios):
        if s.suite == SUITE and s.family == FAMILY and s.task_id not in DEFECTIVE_IDS:
            eligible.setdefault(s.name.partition("_language_")[0], []).append(s)
    if len(eligible) != N_BASE_TASKS:
        raise ValueError(f"expected {N_BASE_TASKS} base tasks, found {len(eligible)} base tasks")
    per, rng = n // N_BASE_TASKS, random.Random(seed)
    picked = []
    for base, variants in sorted(eligible.items()):
        if len(variants) < per:
            raise ValueError(f"{base} has {len(variants)} eligible ids, fewer than the {per} needed for N={n}")
        picked += rng.sample(variants, per)
    return sorted(s.registry_index for s in picked)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, required=True, help="scenarios per arm, a multiple of 10")
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args(argv)
    try:
        ids = draw(load_split("loop_pool"), a.n, a.seed)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print("[" + ",".join(map(str, ids)) + "]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
