"""In-process patches applied before lerobot-eval runs (cluster only; imports lerobot lazily).

* LiberoEnv.reset/step: stable-success oracle replaces LIBERO's first-frame success, and every
  step's action, simulator state and raw predicate go to the recorder.
* VLAFlowMatching.sample_actions: each policy call draws K action chunks from K noise samples
  (one batched forward pass). Sample 0 is executed, so behaviour matches a normal rollout;
  all K are logged for the disagreement score. The VLM prefix features are captured on the way.

Assumes --eval.batch_size=1 and synchronous envs, which run_eval.py enforces.
"""
from __future__ import annotations

import importlib
import os

import numpy as np

from redqueen.recorder import EpisodeRecorder


def _libero_env_class():
    for mod in ("lerobot.envs.libero", "lerobot.sim.integrations.libero"):
        try:
            return importlib.import_module(mod).LiberoEnv
        except (ImportError, AttributeError):
            continue
    raise ImportError("LiberoEnv not found in lerobot.envs.libero or lerobot.sim.integrations.libero")


def _sim_state(env) -> np.ndarray | None:
    try:
        return np.asarray(env._env.get_sim_state(), np.float32)
    except Exception:
        return None


def install(rec: EpisodeRecorder, k_samples: int = 4) -> None:
    LiberoEnv = _libero_env_class()
    orig_reset, orig_step = LiberoEnv.reset, LiberoEnv.step

    def reset(self, *args, **kwargs):
        obs, info = orig_reset(self, *args, **kwargs)
        suite = os.path.basename(os.path.dirname(getattr(self, "_task_bddl_file", "") or "x/x"))
        try:
            solved = bool(self._env.check_success())
        except Exception:
            solved = False
        self._rq_tracker = rec.start(
            {"suite": suite, "task_index": int(self.task_id), "task_name": self.task,
             "instruction": self.task_description, "init_state_id": int(self.init_state_id) - 1},
            success_at_reset=solved, state0=_sim_state(self))
        return obs, info

    def step(self, action):
        try:
            obs, reward, terminated, truncated, info = orig_step(self, action)
        except Exception as e:
            rec.finish(crashed=type(e).__name__)
            raise
        stable = rec.add_step(action, _sim_state(self), bool(info.get("is_success", False)))
        info["raw_success"] = info.get("is_success", False)
        info["is_success"] = stable
        terminated = bool(info.get("done", False)) or stable
        return obs, (1.0 if stable else 0.0), terminated, truncated, info

    LiberoEnv.reset, LiberoEnv.step = reset, step

    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

    orig_sample = VLAFlowMatching.sample_actions

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        if noise is not None or k_samples <= 1:
            out = orig_sample(self, images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
            dim = getattr(getattr(self.config, "action_feature", None), "shape", (7,))[0]
            rec.add_chunk(_np(out[0, None, :, :dim]))
            return out
        b, k = state.shape[0], k_samples
        rep = lambda x: x.repeat_interleave(k, dim=0)  # noqa: E731
        captured = {}

        def hook(_m, _inp, output):
            try:
                embs = output[0]
                if "f" not in captured and embs[0] is not None and embs[1] is None:
                    captured["f"] = embs[0][0].float().mean(dim=0)
            except Exception:
                pass

        h = self.vlm_with_expert.register_forward_hook(hook)
        try:
            out = orig_sample(self, [rep(i) for i in images], [rep(m) for m in img_masks],
                              rep(lang_tokens), rep(lang_masks), rep(state), noise=None, **kwargs)
        finally:
            h.remove()
        out = out.reshape(b, k, *out.shape[1:])
        dim = getattr(getattr(self.config, "action_feature", None), "shape", (7,))[0]
        feat = captured.get("f")
        rec.add_chunk(_np(out[0, :, :, :dim]), None if feat is None else feat.cpu().numpy())
        return out[:, 0]

    VLAFlowMatching.sample_actions = sample_actions


def _np(t) -> np.ndarray:
    return t.detach().float().cpu().numpy()
