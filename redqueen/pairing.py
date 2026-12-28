"""Pairing two runs of the same scenarios, shared by the T1 and T2 comparisons."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from redqueen.originals import refuse_original_tasks
from redqueen.stats import mcnemar_exact, paired_discordant, wilson_interval

N_BOOT, BOOT_SEED = 10_000, 0

Key = tuple[str, int]


def logged_rows(path: Path) -> list[tuple[Key, dict]]:
    """The rows of one episodes.jsonl, each keyed by (suite, 0-based registry index)."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    refuse_original_tasks(rows, path)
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


def rate(label: str, k: int, n: int) -> str:
    low, high = wilson_interval(k, n)
    return f"{label}: {k}/{n} = {100 * k / n:.1f}% (Wilson 95% {100 * low:.1f}% to {100 * high:.1f}%)"


def paired_lines(a_name: str, a: np.ndarray, b_name: str, b: np.ndarray) -> tuple[list[str], int, int, float]:
    """Report lines for two outcomes over the same pairs, then (only a, only b, McNemar p).

    The difference is b minus a, with its bootstrap interval.
    """
    only_a, only_b = paired_discordant(a, b)
    p_value = mcnemar_exact(only_a, only_b)
    diff = b.astype(float) - a.astype(float)
    low, high = diff_interval(diff)
    out = [f"paired: both {int((a & b).sum())}, {a_name} only {only_a}, {b_name} only {only_b}, "
           f"neither {int((~a & ~b).sum())}",
           f"exact McNemar p = {p_value:.3g}",
           f"difference {b_name} - {a_name}: {100 * diff.mean():+.1f} points (95% bootstrap {100 * low:+.1f} to "
           f"{100 * high:+.1f}; {N_BOOT} resamples, seed {BOOT_SEED})"]
    if not only_a + only_b:
        out.append("WARNING: no pair disagrees, so the bootstrap interval has zero width; it does not bound "
                   "the size of a difference.")
    return out, only_a, only_b, p_value
