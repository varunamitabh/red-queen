"""Writes one .npz per episode plus a row in episodes.jsonl. Pure numpy, so it is tested on the laptop.

Per episode:
  chunks       (n_calls, K, H, D) float16  K sampled action chunks per policy call (normalized space)
  chunk_step   (n_calls,)          int     env step at which each call was made
  features     (n_calls, F)        float16 mean-pooled VLM prefix features (empty if not captured)
  actions      (T, 7)              float32 actions sent to the simulator
  state        (T, S)              float32 flattened simulator state after each step
  raw_success  (T,)                bool    task predicate per step
  think_s      (T,)                float32 wall seconds from the previous step (or reset) returning to this one
                                           being called; empty if the caller timed nothing
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from redqueen.oracle import StableSuccess, check_validity


class EpisodeRecorder:
    def __init__(self, out_dir: str | Path, run_meta: dict, hold: int = 10):
        self.dir = Path(out_dir)
        (self.dir / "episodes").mkdir(parents=True, exist_ok=True)
        self.run_meta = run_meta
        self.hold = hold
        self.ep = None
        self.n_written = 0

    # episode lifecycle -------------------------------------------------------------------
    def start(self, meta: dict, success_at_reset: bool, state0: np.ndarray | None) -> StableSuccess:
        if self.ep is not None:
            self.finish()
        self.ep = {
            "meta": dict(meta),
            "success_at_reset": bool(success_at_reset),
            "state0": None if state0 is None else np.asarray(state0, np.float32),
            "chunks": [], "chunk_step": [], "features": [],
            "actions": [], "state": [], "raw_success": [], "think_s": [],
            "tracker": StableSuccess(self.hold), "t0": time.time(),
        }
        return self.ep["tracker"]

    def add_chunk(self, chunks: np.ndarray, feature: np.ndarray | None = None) -> None:
        if self.ep is None:
            return
        self.ep["chunks"].append(np.asarray(chunks, np.float16))
        self.ep["chunk_step"].append(len(self.ep["actions"]))
        if feature is not None:
            self.ep["features"].append(np.asarray(feature, np.float16))

    def add_step(self, action: np.ndarray, state: np.ndarray | None, raw_success: bool,
                 think_s: float | None = None) -> bool:
        """Records one step and returns the stable-success flag."""
        if self.ep is None:
            return bool(raw_success)
        self.ep["actions"].append(np.asarray(action, np.float32))
        if state is not None:
            self.ep["state"].append(np.asarray(state, np.float32))
        self.ep["raw_success"].append(bool(raw_success))
        if think_s is not None:
            self.ep["think_s"].append(think_s)
        return self.ep["tracker"].update(bool(raw_success))

    def finish(self, crashed: str | None = None) -> dict | None:
        ep, self.ep = self.ep, None
        if ep is None or (not ep["actions"] and not crashed):
            return None
        tr: StableSuccess = ep["tracker"]
        states = np.stack(ep["state"]) if ep["state"] else np.zeros((0, 0), np.float32)
        all_state = states if ep["state0"] is None else (
            np.vstack([ep["state0"][None], states]) if states.size else ep["state0"][None])
        validity = check_validity(ep["success_at_reset"], all_state, crashed)
        m = ep["meta"]
        name = f"{m.get('suite', 'x')}_{m.get('task_index', 'x')}_{self.n_written:05d}"
        np.savez_compressed(
            self.dir / "episodes" / f"{name}.npz",
            chunks=np.stack(ep["chunks"]) if ep["chunks"] else np.zeros((0,), np.float16),
            chunk_step=np.asarray(ep["chunk_step"], np.int32),
            features=np.stack(ep["features"]) if ep["features"] else np.zeros((0,), np.float16),
            actions=np.stack(ep["actions"]) if ep["actions"] else np.zeros((0, 7), np.float32),
            state=states,
            raw_success=np.asarray(ep["raw_success"], bool),
            think_s=np.asarray(ep["think_s"], np.float32),
        )
        row = {
            **self.run_meta, **m, "file": f"episodes/{name}.npz",
            "steps": len(ep["actions"]), "n_calls": len(ep["chunks"]),
            "success": tr.stable_step is not None, "first_success_step": tr.first_success_step,
            "stable_step": tr.stable_step, "holding": tr.holding,
            "valid": validity.valid, "invalid_reasons": validity.reasons,
            "wall_s": round(time.time() - ep["t0"], 2),
        }
        with open(self.dir / "episodes.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        self.n_written += 1
        return row
