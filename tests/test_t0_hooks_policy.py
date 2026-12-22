"""T0 step 0.5: the K-sample patch of VLAFlowMatching.sample_actions and the prefix-feature capture.

The patches in redqueen/lerobot_hooks.py decide what the disagreement and drift scores see, and
until now only the env patches were tested. Everything here runs against fakes of the two
SmolVLA classes. What the fakes claim about the real classes (ENGINEERING 3.2):

* VERIFIED against the hook code only, not against LeRobot: sample_actions(self, images,
  img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs) takes lists of per-camera
  tensors and batch-first tensors, and returns (batch, horizon, padded_action_dim).
* UNVERIFIED: SmolVLMWithExpertModel.forward is called directly by
  sample_actions, once on the prefix with inputs_embeds=[prefix, None] returning
  ([prefix_out, None], kv), then once per denoising step with inputs_embeds=[None, suffix]
  returning ([None, suffix_out], kv); prefix_out is (batch, tokens, hidden). CLUSTER CHECK
  0.5/features (dev/t0-audit/BUILD_LOG.md) shows only that one prefix feature row per call was
  captured with one hidden size; the call pattern stays UNVERIFIED after it.
* UNVERIFIED: config.action_feature.shape[0] is the real action dimension, smaller than the
  padded one the model returns; its absence means 7. The check shows only that the cut chunk
  dim equals the dim of the executed actions; the padded dim and the config stay UNVERIFIED.
* UNVERIFIED: the K rows of one batch element differ only by their noise. The fake makes the
  rows differ by their position in the batch so that a wrong row can be told from the right one.
"""
from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from redqueen import lerobot_hooks
from test_core import _fake_libero_env, _hooks_on

B, K = 2, 3          # batch elements and samples per element: B*K = 6 rows once repeated
HORIZON, D_PAD, D_ACT = 3, 9, 6
TOKENS, HIDDEN = 4, 5
N_DENOISE = 2


def _row_value(row: int, state0: float, h: int, d: int) -> float:
    """What the fake policy returns for action [row, h, d]: unique per row, step and dim."""
    return 10000.0 * state0 + 100.0 * row + 10.0 * h + d


def _prefix_value(row: int, token: int, hidden: int) -> float:
    return 1000.0 * row + 10.0 * token + hidden


class _SpyRecorder:
    def __init__(self):
        self.chunks, self.features = [], []

    def add_chunk(self, chunks, feature=None):
        self.chunks.append(np.asarray(chunks))
        self.features.append(None if feature is None else np.asarray(feature))


def _make_policy(calls: dict, *, prefix_call: bool = True, prefix_returns_none: bool = False,
                 denoise_calls: int = N_DENOISE, action_feature_dim: int | None = D_ACT):
    """Fake VLAFlowMatching and SmolVLMWithExpertModel classes. `calls` collects what they saw."""

    class VLM:
        def forward(self, attention_mask=None, position_ids=None, past_key_values=None,
                    inputs_embeds=None, use_cache=None, fill_kv_cache=None):
            calls["forward"] = calls.get("forward", 0) + 1
            prefix, suffix = inputs_embeds
            if suffix is None:  # prefix prefill
                if prefix_returns_none:
                    return None
                n = prefix.shape[0]
                out = torch.tensor([[[_prefix_value(r, t, h) for h in range(HIDDEN)]
                                     for t in range(TOKENS)] for r in range(n)])
                return [out, None], "kv"
            return [None, torch.full((suffix.shape[0], HORIZON, HIDDEN), 7777.0)], "kv"

    class VLA:
        def __init__(self):
            self.vlm_with_expert = VLM()
            self.config = types.SimpleNamespace(
                action_feature=None if action_feature_dim is None
                else types.SimpleNamespace(shape=(action_feature_dim,)))

        def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kw):
            calls.setdefault("sample", []).append(dict(
                images=[i.clone() for i in images], img_masks=[m.clone() for m in img_masks],
                lang_tokens=lang_tokens.clone(), lang_masks=lang_masks.clone(),
                state=state.clone(), noise=noise, kwargs=dict(kw)))
            n = state.shape[0]
            for x in (*images, *img_masks, lang_tokens, lang_masks):
                assert x.shape[0] == n, f"a real model rejects mismatched batch sizes: {x.shape[0]} vs {n}"
            if prefix_call:
                self.vlm_with_expert.forward(inputs_embeds=[torch.zeros(n, TOKENS, HIDDEN), None])
            for _ in range(denoise_calls):
                self.vlm_with_expert.forward(inputs_embeds=[None, torch.zeros(n, HORIZON, HIDDEN)])
            return torch.tensor([[[_row_value(r, float(state[r, 0]), h, d) for d in range(D_PAD)]
                                  for h in range(HORIZON)] for r in range(n)])

    return VLA, VLM


def _inputs():
    """Distinct values per batch element and per input, so a mix-up between them shows."""
    images = [torch.arange(B * 3, dtype=torch.float32).reshape(B, 3) + 100 * c for c in (1, 2)]
    img_masks = [torch.tensor([True, c == 1]) for c in (0, 1)]
    lang_tokens = torch.tensor([[11, 12, 13, 14, 15], [21, 22, 23, 24, 25]])
    lang_masks = torch.tensor([[True] * 5, [True, True, True, False, False]])
    state = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    return images, img_masks, lang_tokens, lang_masks, state


def _run(k_samples, *, inputs=None, call_kwargs=None, **policy_kwargs):
    calls: dict = {}
    vla, vlm = _make_policy(calls, **policy_kwargs)
    rec = _SpyRecorder()
    with _hooks_on(_fake_libero_env(self_reset=False, script=[]), rec, vla, vlm, k_samples=k_samples):
        policy = vla()
        args = inputs or _inputs()
        try:
            out = policy.sample_actions(*args, **(call_kwargs or {}))
        except RuntimeError as e:
            return None, rec, calls, e
    return out, rec, calls, None


def test_inputs_are_repeated_k_times_along_the_batch_axis():
    _, _, calls, err = _run(K)
    assert err is None
    (seen,) = calls["sample"]
    images, img_masks, lang_tokens, lang_masks, state = _inputs()
    order = torch.tensor([0, 0, 0, 1, 1, 1])  # each element K times in a row, not the batch K times
    for got, want in zip(seen["images"], images, strict=True):
        assert torch.equal(got, want[order])
    for got, want in zip(seen["img_masks"], img_masks, strict=True):
        assert torch.equal(got, want[order])
    assert torch.equal(seen["lang_tokens"], lang_tokens[order])
    assert torch.equal(seen["lang_masks"], lang_masks[order])
    assert torch.equal(seen["state"], state[order])
    assert seen["noise"] is None  # the model draws K different noise samples itself
    assert len(calls["sample"]) == 1  # one batched pass, not K calls


def test_the_returned_action_is_sample_zero_of_each_batch_element():
    out, _, _, err = _run(K)
    assert err is None
    # rows of the batched pass: 0,1,2 belong to element 0 (state0 = 1.0), 3,4,5 to element 1 (4.0)
    assert out.shape == (B, HORIZON, D_PAD)  # the caller still sees one chunk per element, full width
    for b, row in ((0, 0), (1, 3)):
        state0 = 1.0 if b == 0 else 4.0
        want = [[_row_value(row, state0, h, d) for d in range(D_PAD)] for h in range(HORIZON)]
        assert out[b].tolist() == want


def test_the_logged_chunk_is_k_by_horizon_by_action_dim_of_the_first_element():
    _, rec, _, err = _run(K)
    assert err is None
    (chunk,) = rec.chunks
    assert chunk.shape == (K, HORIZON, D_ACT)  # D_ACT (6) from action_feature, not D_PAD (9)
    want = [[[_row_value(r, 1.0, h, d) for d in range(D_ACT)] for h in range(HORIZON)] for r in range(K)]
    assert chunk.tolist() == want  # rows 0..K-1 only: element 1's rows (3..5) are not in the log


def test_the_logged_dim_defaults_to_seven_without_an_action_feature():
    _, rec, _, err = _run(K, action_feature_dim=None)
    assert err is None
    assert rec.chunks[0].shape == (K, HORIZON, 7)


def test_the_captured_feature_is_the_mean_pooled_prefix_output_of_the_first_row():
    _, rec, calls, err = _run(K)
    assert err is None
    # prefix_out[0, t, h] = 10 t + h, so the mean over the 4 tokens is 10 * 1.5 + h
    want = np.array([15.0 + h for h in range(HIDDEN)])
    (feature,) = rec.features
    assert feature.shape == (HIDDEN,)
    np.testing.assert_allclose(feature, want, atol=0.0)
    assert calls["forward"] == 1 + N_DENOISE  # the hook sits on forward and leaves every call intact


def test_only_the_prefix_call_is_captured_and_the_denoising_calls_do_not_overwrite_it():
    # The suffix output is 7777 everywhere; a capture of any denoising call would show it.
    _, rec, _, err = _run(K, denoise_calls=5)
    assert err is None
    assert 7777.0 not in rec.features[0]
    np.testing.assert_allclose(rec.features[0], [15.0 + h for h in range(HIDDEN)], atol=0.0)


@pytest.mark.parametrize("policy_kwargs", [
    {"prefix_call": False},                # only denoising calls come back as [None, suffix_out]
    {"prefix_call": False, "denoise_calls": 0},   # forward never called at all
    {"prefix_returns_none": True},         # forward returns something without [prefix_out, None]
], ids=["suffix-only", "no-forward-call", "unreadable-prefix-output"])
def test_a_call_with_no_captured_feature_raises_and_logs_nothing(policy_kwargs):
    _, rec, _, err = _run(K, **policy_kwargs)
    assert err is not None and "no VLM prefix features captured" in str(err)
    assert rec.chunks == [] and rec.features == []  # no chunk without its feature


def test_k_equal_one_runs_the_policy_unchanged_and_logs_one_chunk_without_a_feature():
    inputs = tuple(x[:1] if not isinstance(x, list) else [i[:1] for i in x] for x in _inputs())
    out, rec, calls, err = _run(1, inputs=inputs)
    assert err is None
    (seen,) = calls["sample"]
    assert seen["state"].shape[0] == 1 and torch.equal(seen["state"], inputs[4])  # not repeated
    assert out.shape == (1, HORIZON, D_PAD)
    (chunk,) = rec.chunks
    assert chunk.shape == (1, HORIZON, D_ACT)
    assert chunk[0].tolist() == [[_row_value(0, 1.0, h, d) for d in range(D_ACT)] for h in range(HORIZON)]
    assert rec.features == [None]  # K=1 has no feature capture and must not raise


def test_an_explicit_noise_bypasses_the_k_sampling_even_when_k_is_larger_than_one():
    noise = torch.full((1, HORIZON, D_PAD), 0.5)
    inputs = tuple(x[:1] if not isinstance(x, list) else [i[:1] for i in x] for x in _inputs())
    out, rec, calls, err = _run(K, inputs=inputs, call_kwargs={"noise": noise})
    assert err is None
    (seen,) = calls["sample"]
    assert seen["noise"] is noise and seen["state"].shape[0] == 1  # passed through, not repeated
    assert out.shape == (1, HORIZON, D_PAD)
    assert rec.chunks[0].shape == (1, HORIZON, D_ACT) and rec.features == [None]


def test_extra_keyword_arguments_reach_the_policy_in_the_k_sample_path():
    _, _, calls, err = _run(K, call_kwargs={"marker": 42})
    assert err is None and calls["sample"][0]["kwargs"] == {"marker": 42}


def test_installing_again_with_another_k_samples_raises_and_changes_nothing():
    calls: dict = {}
    vla, vlm = _make_policy(calls)
    first, second = _SpyRecorder(), _SpyRecorder()
    with _hooks_on(_fake_libero_env(self_reset=False, script=[]), first, vla, vlm, k_samples=K):
        with pytest.raises(ValueError, match=rf"k_samples={K}.*k_samples={K + 1}"):
            lerobot_hooks.install(second, k_samples=K + 1)
        # the refused call left the first recorder and the first K in force
        vla().sample_actions(*_inputs())
    assert len(first.chunks) == 1 and second.chunks == []
    assert calls["sample"][0]["state"].shape[0] == B * K


def test_installing_again_with_the_same_k_switches_the_recorder_and_wraps_only_once():
    calls: dict = {}
    vla, vlm = _make_policy(calls)
    first, second = _SpyRecorder(), _SpyRecorder()
    with _hooks_on(_fake_libero_env(self_reset=False, script=[]), first, vla, vlm, k_samples=K):
        lerobot_hooks.install(second, k_samples=K)  # run_eval / search switch arms this way
        vla().sample_actions(*_inputs())
    assert first.chunks == [] and len(second.chunks) == 1
    assert calls["sample"][0]["state"].shape[0] == B * K  # wrapped twice would be B * K * K
