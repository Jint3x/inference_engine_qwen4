"""Component 4: Gated DeltaNet vs transformers' Qwen4MoeTextGatedDeltaNet.

Covers a fresh prompt (HF runs its 64-token chunked algorithm; we run the
per-token recurrence, so T=70 also checks equivalence across a chunk boundary),
prompt + decode with a cache (HF's recurrent kernel and conv-state update), and
a prompt split in two calls. Tolerance REL = 2e-5 of the largest output value.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

ref = pytest.importorskip("_reference")
torch, hf = ref.torch, ref.hf

from qwen4.deltanet import deltanet  # noqa: E402

REL = 2e-5
rng = np.random.default_rng(1)


def randn(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


class _Dict:
    def __init__(self, d):
        self.d = d

    def get(self, name):
        return self.d[name]


def random_weights():
    """Random weights in the GGUF layout (tiled v heads, fused tensors, ssm_a < 0)."""
    p = "blk.0."
    return _Dict({
        p + "attn_qkv_gate.weight": randn(12288, 2048, scale=0.03),
        p + "ssm_beta_alpha.weight": randn(64, 2048, scale=0.03),
        p + "ssm_a": -np.exp(randn(32, scale=0.5)),
        p + "ssm_dt.bias": randn(32, scale=0.5),
        p + "ssm_conv1d.weight": randn(8192, 4, scale=0.5),
        p + "ssm_norm.weight": 1 + randn(128, scale=0.1),
        p + "ssm_out.weight": randn(2048, 4096, scale=0.02),
    })


@pytest.fixture(scope="module")
def real():
    if not os.path.exists(ref.FIRST):
        pytest.skip("model files not found")
    from qwen4.gguf import GGUFModel
    from qwen4.weights import OnDemandWeights
    m = GGUFModel(ref.FIRST)
    yield OnDemandWeights(m)
    m.close()


def _module(w):
    cfg = ref.hf_config()
    mod = hf.Qwen4MoeTextGatedDeltaNet(cfg, 0)
    ref.load_deltanet(mod, w, 0)
    return cfg, mod


def _check_prompt_then_decode(w, T, n_decode=2):
    cfg, mod = _module(w)
    x = randn(T + n_decode, 2048)
    cache = hf.DynamicCache(config=cfg)
    want = [ref.n(mod(ref.t(x[None, :T]), cache=cache)[0])]
    for i in range(n_decode):
        want.append(ref.n(mod(ref.t(x[None, T + i:T + i + 1]), cache=cache)[0]))
    got, st = deltanet(x[:T], 0, w)
    got = [got]
    for i in range(n_decode):
        y, st = deltanet(x[T + i:T + i + 1], 0, w, st)
        got.append(y)
    errs = [ref.rel_err(g, h) for g, h in zip(got, want)]
    assert max(errs) < REL, errs
    # HF's cached states must match ours too (up to the v-head order)
    S_hf = ref.n(cache.layers[0].recurrent_states[0] if hasattr(cache.layers[0], "recurrent_states")
                 else cache.get_recurrent_state(0, state_idx=0))[0]
    S_ours = ref.untile_v_heads(st.ssm.reshape(32 * 128, 128), 0).reshape(32, 128, 128)
    assert ref.rel_err(S_ours, S_hf) < REL


@pytest.mark.parametrize("T", [1, 5, 70])
def test_deltanet_random_no_cache(T):
    w = random_weights()
    _, mod = _module(w)
    x = randn(T, 2048)
    want = ref.n(mod(ref.t(x[None]))[0])
    got, _ = deltanet(x, 0, w)
    assert ref.rel_err(got, want) < REL


def test_deltanet_random_decode():
    _check_prompt_then_decode(random_weights(), T=6)


def test_deltanet_split_prompt_equals_whole():
    """Feeding a prompt in two pieces carries conv + memory state exactly."""
    w = random_weights()
    x = randn(9, 2048)
    whole, s1 = deltanet(x, 0, w)
    a, st = deltanet(x[:2], 0, w)          # 2 < kernel-1: the conv state is still partly zeros
    b, s2 = deltanet(x[2:], 0, w, st)
    assert ref.rel_err(np.concatenate([a, b]), whole) < 1e-5
    assert ref.rel_err(s2.ssm, s1.ssm) < 1e-5 and np.allclose(s2.conv, s1.conv)


@ref.need_model
def test_deltanet_real_layer0(real):
    _check_prompt_then_decode(real, T=4, n_decode=2)
