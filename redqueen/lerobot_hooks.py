"""In-process patches applied before lerobot-eval runs (cluster only; imports lerobot lazily).

* LiberoEnv.reset/step: stable-success oracle replaces LIBERO's first-frame success, and every
  step's action, simulator state and raw predicate go to the recorder. Holding a success for
  `hold` steps means the episode has to outlive the frame the predicate first fires on, which
  LIBERO ends by reporting that frame as `done`; step() below is what keeps it alive. It leaves
  the predicate itself alone: LiberoEnv evaluates it once per step, and the patch reads that
  result instead of calling, skipping or suppressing any evaluation of its own.
  Each step also logs think_s, the wall time from the previous return to this call, which the
  stopped simulator does not show; the control frequency and GPU name go on the episode's row.
* VLAFlowMatching.sample_actions: each policy call draws K action chunks from K noise samples
  (one batched forward pass). Sample 0 is executed, so behaviour matches a normal rollout;
  all K are logged for the disagreement score. The VLM prefix features are captured on the way.

Assumes --eval.batch_size=1 and synchronous envs, which run_eval.py enforces.
"""
from __future__ import annotations

import importlib
import math
import numbers
import os
import time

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
    except Exception:  # noqa: BLE001 - pending PROGRESS U3
        return None


def _control_freq(env) -> float:
    """Steps per simulated second, read as an attribute: nothing is called on the simulator."""
    value = getattr(getattr(getattr(env, "_env", None), "env", None), "control_freq", None)
    if not (isinstance(value, numbers.Real) and math.isfinite(value) and value > 0):
        raise RuntimeError(
            f"no control frequency: looked for a positive number at LiberoEnv._env.env.control_freq and got "
            f"{value!r}. None is assumed; redqueen/lerobot_hooks.py needs the path this install uses")
    return float(value)


def _gpu_name() -> str:
    """The current CUDA device as torch names it, or "cpu" when torch sees none."""
    import torch

    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


_REC: list[EpisodeRecorder] = []
_INSTALLED = False
_INSTALLED_K: int | None = None


def _rec() -> EpisodeRecorder:
    return _REC[0]


def set_recorder(rec: EpisodeRecorder) -> None:
    """Point the patches at another recorder, e.g. one log directory per search arm."""
    _REC[:] = [rec]


def install(rec: EpisodeRecorder, k_samples: int = 4) -> None:
    global _INSTALLED, _INSTALLED_K
    if _INSTALLED:  # patching twice would double-wrap every call
        if k_samples != _INSTALLED_K:
            raise ValueError(
                f"lerobot_hooks.install already patched sample_actions with k_samples={_INSTALLED_K}; "
                f"refusing k_samples={k_samples}, which would silently keep the first value")
        set_recorder(rec)
        return
    set_recorder(rec)
    _INSTALLED, _INSTALLED_K = True, k_samples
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
        # LiberoEnv takes its counter modulo the number of stored start states and then advances it, so the
        # state this reset uses can only be told from the counter before the call.
        counter = int(self.init_state_id)
        obs, info = orig_reset(self, *args, **kwargs)
        states = getattr(self, "_init_states", None)
        if states is None or not len(states):
            raise RuntimeError("LiberoEnv._init_states holds no start state, so the row cannot say which start "
                               "state the episode used")
        suite = os.path.basename(os.path.dirname(getattr(self, "_task_bddl_file", "") or "x/x"))
        try:
            solved = bool(self._env.check_success())
        except Exception:  # noqa: BLE001 - pending PROGRESS U3
            solved = False
        self._rq_tracker = _rec().start(
            {"suite": suite, "task_index": int(self.task_id), "task_name": self.task,
             "instruction": self.task_description, "init_state_id": counter % len(states),
             "control_freq": _control_freq(self), "gpu": _gpu_name()},
            success_at_reset=solved, state0=_sim_state(self))
        # Read last: the reset, the work above and the previous episode's write (in start) are not think time.
        self._rq_returned = time.monotonic()
        return obs, info

    def step(self, action):
        think_s = time.monotonic() - self._rq_returned
        self._rq_in_step = True
        try:
            obs, reward, terminated, truncated, info = orig_step(self, action)
        except Exception as e:
            _rec().finish(crashed=type(e).__name__)
            raise
        finally:
            self._rq_in_step = False
        # From here on is time between steps, so the logging below counts in the next step's think_s.
        self._rq_returned = time.monotonic()
        # LiberoEnv.step evaluates LIBERO's predicate once per step and reports it here, so
        # the flag is read rather than the predicate called again: evaluating it a second
        # time, or stopping LiberoEnv from evaluating it at all, changed the measured rate
        # from about 20% of episodes touching success to none of them.
        raw = bool(info.get("is_success", False))
        stable = _rec().add_step(action, _sim_state(self), raw, think_s)
        info["raw_success"] = raw
        info["is_success"] = stable
        # LIBERO reports the frame its predicate first holds as `done`, so a `done` that
        # coincides with the predicate is that first success frame and must not end the
        # episode - that is what made the hold unreachable. A `done` without the predicate
        # is genuine termination.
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
        except Exception:  # noqa: BLE001, S110 - pending PROGRESS U3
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
