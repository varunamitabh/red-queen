"""Check that logged episodes carry what the monitor needs.

  python scripts/check_logs.py <rollout dir>

Verifies per episode: K action chunks per policy call, chunks that actually differ
(a degenerate spread makes the disagreement score useless), VLM features captured,
one call per n_action_steps, and a simulator state per step. Exits non-zero on failure.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from redqueen.monitor import chunk_disagreement

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--max-episodes", type=int, default=5)
a = p.parse_args()

root = Path(a.dir)
rows = [json.loads(line) for f in sorted(root.rglob("episodes.jsonl")) for line in open(f)]
if not rows:
    sys.exit(f"no episodes.jsonl under {root}")
base = {f.parent: f.parent for f in root.rglob("episodes.jsonl")}
problems = []
for row in rows[: a.max_episodes]:
    path = next((d / row["file"] for d in base if (d / row["file"]).exists()), None)
    if path is None:
        problems.append(f"{row['file']}: missing")
        continue
    z = np.load(path)
    ch, feat, act, st = z["chunks"], z["features"], z["actions"], z["state"]
    print(f"\n{row['file']}  task {row['task_index']}  steps {row['steps']}  success {row['success']}")
    print(f"  chunks   {ch.shape}  {ch.dtype}")
    print(f"  features {feat.shape}  actions {act.shape}  state {st.shape}")
    if ch.ndim != 4:
        problems.append(f"{row['file']}: chunks should be (calls, K, horizon, dim), got {ch.shape}")
        continue
    n_calls, k, horizon, dim = ch.shape
    spread = np.array([chunk_disagreement(ch[i].astype(np.float32)) for i in range(n_calls)])
    print(f"  calls {n_calls}, K {k}, horizon {horizon}, dim {dim}")
    print(f"  disagreement: min {spread.min():.4f} median {np.median(spread):.4f} max {spread.max():.4f}")
    if k < 2:
        problems.append(f"{row['file']}: only {k} chunk per call, no disagreement signal")
    elif spread.max() < 1e-6:
        problems.append(f"{row['file']}: all {k} chunks identical, sampling is not varying the noise")
    if feat.size == 0:
        problems.append(f"{row['file']}: no VLM features captured")
    elif feat.shape[0] != n_calls:
        problems.append(f"{row['file']}: {feat.shape[0]} feature rows for {n_calls} calls")
    elif not np.isfinite(feat.astype(np.float32)).all() or np.abs(feat.astype(np.float32)).max() == 0:
        problems.append(f"{row['file']}: features are zero or non-finite")
    if st.shape[0] != act.shape[0]:
        problems.append(f"{row['file']}: {st.shape[0]} states for {act.shape[0]} actions")
    if n_calls and act.shape[0] / n_calls > horizon:
        problems.append(f"{row['file']}: {act.shape[0]} steps over {n_calls} calls exceeds the horizon")

print("\n" + ("FAILED\n  " + "\n  ".join(problems) if problems else "OK: logs carry chunks, features and state"))
sys.exit(1 if problems else 0)
