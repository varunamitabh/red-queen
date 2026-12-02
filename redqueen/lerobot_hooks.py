"""In-process patches applied before lerobot-eval runs (cluster only; imports lerobot lazily).

* LiberoEnv.reset/step: stable-success oracle replaces LIBERO's first-frame success, and every
  step's action, simulator state and raw predicate go to the recorder. Holding a success for
  `hold` steps means the episode has to outlive the frame the predicate first fires on, which
  LIBERO ends by reporting that frame as `done`; step() below is what keeps it alive.
* VLAFlowMatching.sample_actions: each policy call draws K action chunks from K noise samples
  (one batched forward pass). Sample 0 is executed, so behaviour matches a normal rollout;
  all K are logged for the disagreement score. The VLM prefix features are captured on the way.

Assumes --eval.batch_size=1 and synchronous envs, which run_eval.py enforces.
"""
from __future__ import annotations

import importlib
import os
from contextlib import contextmanager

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


@contextmanager
def _predicate_hidden(inner):
    """Hides check_success() from LiberoEnv.step for the duration of one step.

    LiberoEnv.step reads check_success() and folds it into the `terminated` it returns, and
    some revisions reset themselves there (lerobot#4152). This patch recomputes `terminated`
    anyway, so hiding the predicate matters for the reset: it keeps a revision that resets on
    termination from doing so on a success frame. It does not cover LIBERO's own `done`, which
    carries the predicate through a private check - step() handles that case separately.
    """
    missing = object()
    prev = inner.__dict__.get("check_success", missing)
    inner.check_success = lambda: False
    try:
        yield
    finally:
        if prev is missing:
            del inner.check_success
        else:
            inner.check_success = prev


_REC: list[EpisodeRecorder] = []
_INSTALLED = False


def _rec() -> EpisodeRecorder:
    return _REC[0]


def set_recorder(rec: EpisodeRecorder) -> None:
    """Point the patches at another recorder, e.g. one log directory per search arm."""
    _REC[:] = [rec]


def install(rec: EpisodeRecorder, k_samples: int = 4) -> None:
    global _INSTALLED
    set_recorder(rec)
    if _INSTALLED:  # patching twice would double-wrap every call
        return
    _INSTALLED = True
    LiberoEnv = _libero_env_class()
    orig_reset, orig_step = LiberoEnv.reset, LiberoEnv.step

    def reset(self, *args, **kwargs):
        if getattr(self, "_rq_in_step", False):
            # Some lerobot revisions reset inside step() on termination (lerobot#4152). That
            # discards the simulator state the hold is measuring, and since reset is patched
            # it would also flush the episode mid-hold. Nothing here can recover it.
            raise RuntimeError(
                "LiberoEnv.step reset the environment mid-episode: this lerobot revision "
                "resets on termination (lerobot#4152), which the stable-success hold cannot "
                "survive. Pin a revision that leaves the reset to the caller.")
        obs, info = orig_reset(self, *args, **kwargs)
        suite = os.path.basename(os.path.dirname(getattr(self, "_task_bddl_file", "") or "x/x"))
        try:
            solved = bool(self._env.check_success())
        except Exception:
            solved = False
        self._rq_tracker = _rec().start(
            {"suite": suite, "task_index": int(self.task_id), "task_name": self.task,
             "instruction": self.task_description, "init_state_id": int(self.init_state_id) - 1},
            success_at_reset=solved, state0=_sim_state(self))
        return obs, info

    def step(self, action):
        # Bound before the predicate is hidden, so this still reaches the real one.
        predicate = self._env.check_success
        self._rq_in_step = True
        try:
            with _predicate_hidden(self._env):
                obs, reward, terminated, truncated, info = orig_step(self, action)
        except Exception as e:
            _rec().finish(crashed=type(e).__name__)
            raise
        finally:
            self._rq_in_step = False
        raw = bool(predicate())
        stable = _rec().add_step(action, _sim_state(self), raw)
        info["raw_success"] = raw
        info["is_success"] = stable
        # LIBERO folds the task predicate into `done` through its own private check, which
        # hiding check_success does not reach, so a `done` that coincides with the predicate
        # is that first success frame and must not end the episode - that is what made the
        # hold unreachable. A `done` without the predicate is genuine termination.
        terminated = stable or (bool(info.get("done", False)) and not raw)
        return obs, (1.0 if stable else 0.0), terminated, truncated, info

    LiberoEnv.reset, LiberoEnv.step = reset, step

    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
    from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel

    # sample_actions calls self.vlm_with_expert.forward(...) directly rather than calling the
    # module, and register_forward_hook only fires on __call__ - a hook here captures nothing.
    # Wrap forward itself. On the prefix prefill it is called with inputs_embeds=[prefix, None]
    # and returns [prefix_out, None], which is the feature we want; the denoising steps come
    # back as [None, suffix_out] and are skipped.
    orig_vlm_forward = SmolVLMWithExpertModel.forward
    captured: dict = {}

    def vlm_forward(self, *a, **kw):
        out = orig_vlm_forward(self, *a, **kw)
        try:
            embs = out[0]
            if captured.get("want") and embs[0] is not None and embs[1] is None:
                captured["f"] = embs[0][0].detach().float().mean(dim=0)
                captured["want"] = False
        except Exception:
            pass
        return out

    SmolVLMWithExpertModel.forward = vlm_forward

    orig_sample = VLAFlowMatching.sample_actions

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        if noise is not None or k_samples <= 1:
            out = orig_sample(self, images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
            dim = getattr(getattr(self.config, "action_feature", None), "shape", (7,))[0]
            _rec().add_chunk(_np(out[0, None, :, :dim]))
            return out
        b, k = state.shape[0], k_samples
        rep = lambda x: x.repeat_interleave(k, dim=0)  # noqa: E731
        captured.clear()
        captured["want"] = True
        out = orig_sample(self, [rep(i) for i in images], [rep(m) for m in img_masks],
                          rep(lang_tokens), rep(lang_masks), rep(state), noise=None, **kwargs)
        out = out.reshape(b, k, *out.shape[1:])
        dim = getattr(getattr(self.config, "action_feature", None), "shape", (7,))[0]
        feat = captured.get("f")
        if feat is None:
            # A silent hole in the log is worse than a dead job: one of the three monitor scores
            # would be identically zero and nothing downstream would say why.
            raise RuntimeError(
                "no VLM prefix features captured on the first policy call: SmolVLA's internals "
                "moved, so redqueen/lerobot_hooks.py needs updating before this run is worth keeping")
        _rec().add_chunk(_np(out[0, :, :, :dim]), feat.cpu().numpy())
        return out[:, 0]

    VLAFlowMatching.sample_actions = sample_actions


def _np(t) -> np.ndarray:
    return t.detach().float().cpu().numpy()
