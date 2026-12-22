"""T1: do the logging hooks change the success rate? Pairs the two arms of a hook_check.sbatch run.

  python scripts/compare_hooks.py <run dir>

Reads <run dir>/ids.json (the scenarios drawn for the run), run.txt, unhooked/lerobot/eval_info.json and
hooked/episodes.jsonl. Scenarios are paired by (suite, 0-based registry index); each arm must hold exactly
the saved list, or nothing is compared. "Touched" means the goal predicate fired at least once: a hooked row
with a first_success_step, and an unhooked success, since unhooked LeRobot ends an episode on the first
success frame. Stable success exists only in the hooked arm. A pair whose hooked episode the validity gate
rejected is dropped from every number and counted by reason.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import redqueen
from redqueen.stats import mcnemar_exact, paired_discordant, wilson_interval

SUITE = "libero_10"  # the suite hook_check.sbatch runs
ALPHA = 0.05
MIN_VERDICT_PAIRS = 90  # the PLAN 1.3 rule is set for 100 pairs; far fewer is only a check of the pipeline
N_BOOT, BOOT_SEED = 10_000, 0

Key = tuple[str, int]


def unhooked_outcomes(path: Path) -> list[tuple[Key, bool]]:
    entries = []
    for t in json.loads(path.read_text())["per_task"]:
        key, successes = (t["task_group"], int(t["task_id"])), t["metrics"]["successes"]
        if len(successes) != 1:
            raise SystemExit(f"{path}: {key[0]} {key[1]} has {len(successes)} episodes, expected exactly 1")
        entries.append((key, bool(successes[0])))
    return entries


def hooked_rows(path: Path) -> list[tuple[Key, dict]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [((r["suite"], int(r["task_index"])), r) for r in rows]


def check_ids(saved: list[Key], arms: dict[str, list[Key]]) -> None:
    """Stops unless ids.json has no repeats and every arm ran exactly those scenarios, once each."""
    want = Counter(saved)
    problems = []
    for name, keys in {"ids.json": saved, **arms}.items():
        got = Counter(keys)
        for what, bad in (("missing", set(want) - set(got)), ("not in the saved list", set(got) - set(want)),
                          ("more than once", {k for k, n in got.items() if n > 1})):
            if bad:
                problems.append(f"{name}: {what} " + ", ".join(f"{s} {i}" for s, i in sorted(bad)))
    if problems:
        raise SystemExit("the arms cannot be paired:\n  " + "\n  ".join(problems))


def diff_interval(diff: np.ndarray) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean paired difference, resampling pairs."""
    rng = np.random.default_rng(BOOT_SEED)
    means = rng.choice(diff, size=(N_BOOT, len(diff))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def plan_rule(n: int, unhooked_touched: int, only_unhooked: int, only_hooked: int, p: float) -> str:
    """The branch of PLAN T1/1.3 the numbers fall in. Significance is read before the 5-per-100 test."""
    if n < MIN_VERDICT_PAIRS:
        return (f"PIPELINE CHECK, not a verdict: {n} valid pairs, fewer than {MIN_VERDICT_PAIRS} "
                "(the rule is set for 100)")
    if p < ALPHA and only_unhooked > only_hooked:
        return "HOOKED LOWER: the hooks cost success. Stop; plan an ablation, K=1 first, on the same ids."
    if p < ALPHA:
        return "HOOKED HIGHER: unexpected. Stop and investigate."
    if 20 * unhooked_touched <= n:  # at most 5 per 100, in whole numbers
        return ("TOO FEW SUCCESSES: unhooked touched is at most 5 per 100, so the baseline is the problem "
                "and E2 needs easier scenarios (--levels).")
    return "NO EFFECT DETECTED: report the difference and its interval, then rerun E1 and E2."


def rate(label: str, k: int, n: int) -> str:
    low, high = wilson_interval(k, n)
    return f"{label}: {k}/{n} = {100 * k / n:.1f}% (Wilson 95% {100 * low:.1f}% to {100 * high:.1f}%)"


def pair_line(key: Key, unhooked: bool, row: dict) -> str:
    first, stable = ("-" if row[f] is None else row[f] for f in ("first_success_step", "stable_step"))
    text = (f"pair {key[0]} {key[1]}  unhooked {int(unhooked)}  hooked {int(row['first_success_step'] is not None)}"
            f"  held {int(row['success'])}  first {first}  stable {stable}"
            f"  steps {row['steps']}  calls {row['n_calls']}")
    return text if row["valid"] else text + "  DROPPED: " + "; ".join(row["invalid_reasons"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run", help="run directory written by hook_check.sbatch")
    run = Path(p.parse_args(argv).run)

    record = (run / "run.txt").read_text().rstrip()
    saved = [(SUITE, int(i)) for i in json.loads((run / "ids.json").read_text())]
    unhooked = unhooked_outcomes(run / "unhooked" / "lerobot" / "eval_info.json")
    hooked = hooked_rows(run / "hooked" / "episodes.jsonl")
    check_ids(saved, {"unhooked": [k for k, _ in unhooked], "hooked": [k for k, _ in hooked]})
    u_of, row_of = dict(unhooked), dict(hooked)

    print(record)
    print(f"redqueen imported from: {Path(redqueen.__file__).resolve()}")
    print(f"ids: {len(saved)} saved; unhooked {len(unhooked)}, hooked {len(hooked)}, all match")
    rows = [r for _, r in hooked]
    print("hooked protocol: " + ", ".join(
        f"{f} {sorted({r[f] for r in rows})}" for f in ("k_samples", "stable_steps", "clean_language")))
    print(f"hooked lerobot args: {sorted({r['lerobot_args'] for r in rows})}")
    for key in saved:
        print(pair_line(key, u_of[key], row_of[key]))

    valid = [k for k in saved if row_of[k]["valid"]]
    n = len(valid)
    reasons = Counter(x for k in saved if not row_of[k]["valid"] for x in row_of[k]["invalid_reasons"])
    print(f"\nvalid pairs: {n}   dropped invalid pairs: {len(saved) - n} {dict(reasons)}")
    if not n:
        raise SystemExit("no valid pairs: nothing to compare")

    u = np.array([u_of[k] for k in valid], dtype=bool)
    h = np.array([row_of[k]["first_success_step"] is not None for k in valid], dtype=bool)
    only_u, only_h = paired_discordant(u, h)
    p_value = mcnemar_exact(only_u, only_h)
    diff = h.astype(float) - u.astype(float)
    low, high = diff_interval(diff)
    print(rate("touched unhooked", int(u.sum()), n))
    print(rate("touched hooked", int(h.sum()), n))
    print(f"paired: both {int((u & h).sum())}, unhooked only {only_u}, hooked only {only_h}, "
          f"neither {int((~u & ~h).sum())}")
    print(f"exact McNemar p = {p_value:.3g}")
    print(f"difference hooked - unhooked: {100 * diff.mean():+.1f} points (95% bootstrap {100 * low:+.1f} to "
          f"{100 * high:+.1f}; {N_BOOT} resamples, seed {BOOT_SEED})")
    if not only_u + only_h:
        print("WARNING: no pair disagrees, so the bootstrap interval has zero width; it does not bound "
              "the size of a difference.")
    print(rate("stable success (hooked arm only)", sum(row_of[k]["success"] for k in valid), n))
    for label, ids in (("unhooked only", [k for k, a, b in zip(valid, u, h, strict=True) if a and not b]),
                       ("hooked only", [k for k, a, b in zip(valid, u, h, strict=True) if b and not a])):
        print(f"disagree, {label} ({len(ids)}): " + " ".join(str(i) for _, i in ids))
    print("PLAN 1.3 rule: " + plan_rule(n, int(u.sum()), only_u, only_h, p_value))
    return 0


if __name__ == "__main__":
    sys.exit(main())
