"""Statistics used in every results table. Pure numpy, no simulator needed."""
from __future__ import annotations

import math

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial rate. Returns (low, high)."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def task_bootstrap_ci(hits: np.ndarray, n: np.ndarray, n_boot: int = 10000) -> tuple[float, float, int]:
    """95% percentile interval for the rate sum(hits) / sum(n) that resamples whole tasks, with seed 0.

    hits[i] of the n[i] episodes (or success-failure pairs) of task i; a task may have none (n[i] = 0). A draw
    holding none has no rate: it is left out of the percentiles and counted. Returns (low, high, draws left
    out). low and high are nan with fewer than two tasks that have episodes, where every defined draw would
    give much the same.
    """
    hits, n = np.asarray(hits, dtype=float), np.asarray(n, dtype=float)
    draws = np.random.default_rng(0).integers(0, len(n), size=(n_boot, len(n)))
    total = n[draws].sum(axis=1)
    ok = total > 0
    empty = int(n_boot - ok.sum())
    if np.count_nonzero(n) < 2:
        return (float("nan"), float("nan"), empty)
    low, high = np.percentile(hits[draws].sum(axis=1)[ok] / total[ok], [2.5, 97.5])
    return (float(low), float(high), empty)


def paired_discordant(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """Counts of scenarios where only policy A succeeded and only policy B succeeded.

    a and b are boolean success arrays over the SAME scenarios in the same order.
    """
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired arrays must cover the same scenarios")
    return int(np.sum(a & ~b)), int(np.sum(~a & b))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve; label 1 = failure. Ties get average ranks.

    Returns nan when only one class is present.
    """
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = midranks(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def midranks(scores: np.ndarray) -> np.ndarray:
    """1-based ranks in ascending order; tied scores share the average of their ranks."""
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the precision-recall curve as average precision; label 1 = failure, the positive class.

    Tied scores enter together, so a constant score gets the failure rate. Returns nan when only one class is
    present.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    if labels.all() or not labels.any():
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    last = np.append(np.flatnonzero(np.diff(scores[order])), len(scores) - 1)  # last index of each tied group
    hits = np.cumsum(labels[order])[last]
    return float(np.sum(np.diff(hits, prepend=0) / hits[-1] * hits / (last + 1)))


def stratum_counts(scores: np.ndarray, failed: np.ndarray, strata: np.ndarray) -> dict[str, tuple[float, int]]:
    """{stratum: (concordant pairs, pairs)} for every stratum that holds both outcomes.

    A pair is a failure and a success of one stratum. It is concordant if the failure scores higher, and half
    concordant if the two tie.
    """
    scores, failed = np.asarray(scores, dtype=float), np.asarray(failed, dtype=bool)
    counts = {}
    for key in np.unique(strata):
        member = strata == key
        labels = failed[member]
        n_fail, n_ok = int(labels.sum()), int((~labels).sum())
        if n_fail and n_ok:
            ranks = midranks(scores[member])
            counts[key.item()] = (float(ranks[labels].sum() - n_fail * (n_fail + 1) / 2), n_fail * n_ok)
    return counts


def stratified_auroc(scores: np.ndarray, failed: np.ndarray, strata: np.ndarray) -> float:
    """AUROC within each stratum, averaged over strata by their success-failure pairs. nan without any pair."""
    counts = stratum_counts(scores, failed, strata).values()
    pairs = sum(n for _, n in counts)
    return sum(c for c, _ in counts) / pairs if pairs else float("nan")


def stratified_permutation_p(scores: np.ndarray, failed: np.ndarray, strata: np.ndarray, n_perm: int,
                             seed: int = 0) -> np.ndarray:
    """Two-sided p of stratified_auroc about 0.5, from outcomes shuffled within strata only.

    scores is (n_scores, n_episodes); every score is judged on the same shuffles. p = (1 + shuffles at least as
    far from 0.5 as the observed value) / (1 + n_perm). nan for every score if no stratum holds both outcomes.
    """
    scores, failed = np.atleast_2d(np.asarray(scores, dtype=float)), np.asarray(failed, dtype=bool)
    rng = np.random.default_rng(seed)
    # Twice the concordant pairs, which is a whole number even with ties, so that "as far" is compared exactly.
    observed = np.zeros(len(scores), dtype=np.int64)
    shuffled = np.zeros((len(scores), n_perm), dtype=np.int64)
    pairs = 0
    for key in np.unique(strata):
        member = strata == key
        labels = failed[member]
        n_fail, n_ok = int(labels.sum()), int((~labels).sum())
        if not (n_fail and n_ok):
            continue
        ranks = np.array([np.rint(2 * midranks(s[member])).astype(np.int64) for s in scores])
        # A shuffle only matters through which n_fail episodes of the stratum it calls failures.
        picked = np.argpartition(rng.random((n_perm, len(labels))), n_fail - 1, axis=1)[:, :n_fail]
        for j, rank in enumerate(ranks):
            observed[j] += rank[labels].sum() - n_fail * (n_fail + 1)
            shuffled[j] += rank[picked].sum(axis=1) - n_fail * (n_fail + 1)
        pairs += n_fail * n_ok
    if not pairs:
        return np.full(len(scores), np.nan)
    extreme = np.abs(shuffled - pairs) >= np.abs(observed - pairs)[:, None]
    return (1 + extreme.sum(axis=1)) / (1 + n_perm)


def bootstrap_lift_ci(
    fail_adv: np.ndarray, fail_uniform: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> tuple[float, float, float]:
    """Adversary lift = valid-failure rate of the adversary / that of uniform sampling.

    Inputs are per-rollout booleans (True = valid failure). Returns (lift, low, high)
    with a 95% percentile bootstrap interval. Resamples with zero uniform failures
    are dropped, so the interval is conditional on a defined ratio.
    """
    fa = np.asarray(fail_adv, dtype=float)
    fu = np.asarray(fail_uniform, dtype=float)
    if fu.mean() == 0:
        return (float("inf"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    ra = rng.choice(fa, size=(n_boot, len(fa))).mean(axis=1)
    ru = rng.choice(fu, size=(n_boot, len(fu))).mean(axis=1)
    ok = ru > 0
    ratios = ra[ok] / ru[ok]
    low, high = np.percentile(ratios, [2.5, 97.5])
    return (float(fa.mean() / fu.mean()), float(low), float(high))


SUITE_MEAN_DRAWS = 10000  # of suite_mean_task_ci; E0's report names it


def suite_mean_task_ci(hits: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """95% percentile interval of the equal-weight mean of suite rates, resampling whole tasks, with seed 0.

    hits[s, i] of the n[s, i] episodes of task i of suite s succeeded. Each draw takes every suite's tasks with
    replacement from that suite alone, and averages the suites' rates. Every task needs an episode.
    """
    hits, n = np.asarray(hits, dtype=float), np.asarray(n, dtype=float)
    if not (n > 0).all():
        raise ValueError("every task needs at least one episode")
    n_suites, n_tasks = n.shape
    draws = np.random.default_rng(0).integers(0, n_tasks, size=(SUITE_MEAN_DRAWS, n_suites, n_tasks))
    suite = np.arange(n_suites)[None, :, None]
    rates = hits[suite, draws].sum(axis=2) / n[suite, draws].sum(axis=2)
    low, high = np.percentile(rates.mean(axis=1), [2.5, 97.5])
    return (float(low), float(high))
