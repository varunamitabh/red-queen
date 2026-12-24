"""Per-step monitor scores from one logged episode.

The policy predicts a chunk every `n_action_steps` steps, so the raw signals are one
value per call. They are held constant across the steps that call covers, which is what
a monitor watching the robot would see: the score cannot change until the policy is
asked again.

Every score here is computed from what the policy itself produced. None of them sees the
reward, the goal predicate, or the simulator state, so none can be trained to agree with
the oracle by construction.
"""
from __future__ import annotations

import numpy as np

from redqueen.monitor import chunk_disagreement, temporal_inconsistency

SCORES = ("disagreement", "inconsistency", "feature_drift")


def _expand(per_call: np.ndarray, chunk_step: np.ndarray, n_steps: int) -> np.ndarray:
    """Hold each call's value until the next call; steps before the first call are 0."""
    out = np.zeros(n_steps, dtype=float)
    for i, start in enumerate(chunk_step):
        end = chunk_step[i + 1] if i + 1 < len(chunk_step) else n_steps
        out[int(start) : int(end)] = per_call[i]
    return out


def action_norm(actions: np.ndarray) -> np.ndarray:
    """DESIGN E1's action-norm baseline: the L2 norm of the action sent to the simulator, per step.

    actions is (T, action dim), the policy's own outputs as executed. Step t reads only step t's action.
    """
    return np.linalg.norm(np.asarray(actions, dtype=float), axis=1)


def episode_scores(npz, executed_per_call: int | None = None) -> dict[str, np.ndarray]:
    """Step-resolution score series for one episode, keyed by score name."""
    chunks = np.asarray(npz["chunks"], dtype=np.float32)
    steps = np.asarray(npz["chunk_step"], dtype=int)
    n_steps = int(np.asarray(npz["actions"]).shape[0])
    if chunks.ndim != 4 or n_steps == 0:
        return {k: np.zeros(max(n_steps, 1)) for k in SCORES}
    n_calls, k = chunks.shape[0], chunks.shape[1]

    disagree = np.array([chunk_disagreement(chunks[i]) if k >= 2 else 0.0 for i in range(n_calls)])

    executed = executed_per_call or (int(np.diff(steps).min()) if n_calls > 1 else chunks.shape[2])
    incons = np.zeros(n_calls)
    for i in range(1, n_calls):
        incons[i] = temporal_inconsistency(chunks[i - 1, 0], chunks[i, 0], executed)

    feats = np.asarray(npz["features"], dtype=np.float32)
    drift = np.zeros(n_calls)
    if feats.ndim == 2 and feats.shape[0] == n_calls and n_calls > 1:
        ref = feats[0]
        denom = np.linalg.norm(ref) or 1.0
        drift = np.linalg.norm(feats - ref, axis=1) / denom

    return {
        "disagreement": _expand(disagree, steps, n_steps),
        "inconsistency": _expand(incons, steps, n_steps),
        "feature_drift": _expand(drift, steps, n_steps),
    }
