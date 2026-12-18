"""Components 1-3 (RMSNorm, hyper-connections, MoE) vs the transformers reference.

Tolerance: every comparison is float32 against float32 and must agree to
REL = 2e-5 of the largest reference value (rel_err below). The only expected
differences are rounding from a different summation order inside matmuls and
reductions (8192-long sums in float32 give ~1e-6 relative noise).
"""
from __future__ import annotations

import numpy as np
import pytest

ref = pytest.importorskip("_reference")
torch, hf = ref.torch, ref.hf

from qwen4 import layers as L  # noqa: E402
from qwen4.config import CONFIG  # noqa: E402

REL = 2e-5
EPS = CONFIG.rms_norm_eps
rng = np.random.default_rng(0)


def randn(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


@pytest.fixture(scope="module")
def weights():
    if not __import__("os").path.exists(ref.FIRST):
        pytest.skip("model files not found")
    from qwen4.gguf import GGUFModel
    from qwen4.weights import OnDemandWeights
    m = GGUFModel(ref.FIRST)
    yield OnDemandWeights(m)
    m.close()


# ------------------------------------------------------------------ 1. RMSNorm
@pytest.mark.parametrize("T", [1, 5])
@pytest.mark.parametrize("group", [None, 2048])
def test_rms_norm_random(T, group):
    width = 8192 if group else 2048
    mod = hf.Qwen4MoeTextRMSNorm(width, group_size=group, eps=EPS)
    w_hf = randn(width, scale=0.3)
    ref.set_param(mod.weight, w_hf)
    x = randn(T, width, scale=3.0)
    want = ref.n(mod(ref.t(x)))
    got = L.rms_norm(x, w_hf + 1.0, EPS, group_size=group)      # GGUF stores 1 + w
    assert ref.rel_err(got, want) < REL


def test_rms_norm_zero_input():
    """All-zero rows must give zeros (eps keeps the divisor positive), never NaN."""
    mod = hf.Qwen4MoeTextRMSNorm(8192, group_size=2048, eps=EPS)
    x = np.zeros((2, 8192), np.float32)
    x[1, :2048] = 1.0                                   # one stream non-zero, three zero
    got = L.rms_norm(x, np.full(8192, 1.5, np.float32), EPS, group_size=2048)
    ref.set_param(mod.weight, np.full(8192, 0.5, np.float32))
    want = ref.n(mod(ref.t(x)))
    assert np.all(np.isfinite(got)) and np.all(got[0] == 0) and np.all(got[1, 2048:] == 0)
    assert ref.rel_err(got, want) < REL


@pytest.mark.parametrize("T", [1, 4])
def test_rms_norm_gated_random(T):
    mod = hf.Qwen4MoeTextRMSNormGated(128, eps=EPS, activation="sigmoid")
    w = randn(128, scale=0.5) + 1.0
    ref.set_param(mod.weight, w)
    x, z = randn(T * 32, 128), randn(T * 32, 128, scale=2.0)
    x[0] = 0.0                                          # zero row inside the batch
    want = ref.n(mod(ref.t(x), ref.t(z)))
    got = L.rms_norm_gated(x, w, z, EPS)
    assert np.all(np.isfinite(got)) and ref.rel_err(got, want) < REL


@ref.need_model
def test_norm_weights_folded(weights):
    """The +1 is baked into GGUF norm weights, but not into the gated ssm_norm.

    Evidence on the file itself: the plain HF weights (w = gguf - 1) of the q/k norms
    centre on ~0.3 rather than ~1.3, and ssm_norm (stored plain) centres near 1."""
    q = weights.get("blk.3.attn_q_norm.weight")
    assert 1.0 < q.mean() < 1.6                         # = 1 + w with w ~ 0.3
    s = weights.get("blk.0.ssm_norm.weight")
    assert 0.5 < s.mean() < 1.5                         # plain gamma ~ 1


# ------------------------------------------------------------------ 2. hyper-connections
def _hc_ref(cfg, use_combine=True):
    return hf.Qwen4MoeTextGatedResidual(cfg, use_combine=use_combine)


def test_hc_expand():
    e = randn(3, 2048)
    got = L.hc_expand(e)
    want = ref.n(ref.t(e)[None].repeat(1, 1, 4)[0])
    assert got.shape == (3, 8192) and np.array_equal(got, want)


@pytest.mark.parametrize("T", [1, 3])
def test_hc_mix_inject_random(T):
    cfg = ref.hf_config()
    mod = _hc_ref(cfg)
    norm_hf, down, inj, up = randn(8192, scale=0.3), randn(256, 8192, scale=0.02), \
        randn(4, 8192, scale=0.02), randn(8192, 256, scale=0.1)
    ref.set_param(mod.hc_norm.weight, norm_hf)
    ref.set_param(mod.input_mix_weight_down.weight, down)
    ref.set_param(mod.block_inject_weight.weight, inj)
    ref.set_param(mod.input_mix_weight_up.weight, up)
    h = randn(T, 8192, scale=2.0)
    m_want, h_want, w_want = (ref.n(a) for a in mod(ref.t(h)))
    m_got, h_got, w_got = L.hc_mix(h, norm_hf + 1, np.concatenate([down, inj]), up, EPS)
    assert ref.rel_err(m_got, m_want) < REL and ref.rel_err(w_got, w_want) < REL
    assert np.array_equal(h_got, h_want)
    # the inject step, written exactly as in Qwen4MoeTextDecoderLayer.forward
    out = randn(T, 2048)
    want = ref.n(ref.t(h) + (ref.t(out).unsqueeze(-2) * ref.t(w_want).unsqueeze(-1)).flatten(-2))
    assert ref.rel_err(L.hc_inject(h, out, w_want), want) < REL


@ref.need_model
@pytest.mark.parametrize("prefix", ["blk.0.hc_attn_", "blk.0.hc_ffn_", "blk.3.hc_attn_"])
def test_hc_mix_real(weights, prefix):
    mod = _hc_ref(ref.hf_config())
    ref.load_gated_residual(mod, weights, prefix)
    h = randn(4, 8192)
    m_want, _, w_want = (ref.n(a) for a in mod(ref.t(h)))
    m_got, _, w_got = L.hc_mix(h, weights.get(prefix + "norm.weight"),
                               weights.get(prefix + "down_inject.weight"), weights.get(prefix + "up.weight"), EPS)
    assert ref.rel_err(m_got, m_want) < REL and ref.rel_err(w_got, w_want) < REL


@ref.need_model
def test_final_mixer_real(weights):
    mod = _hc_ref(ref.hf_config(), use_combine=False)
    ref.load_gated_residual(mod, weights, "output_hc_", with_inject=False)
    h = randn(2, 8192)
    want = ref.n(mod(ref.t(h)))
    got = L.hc_mix(h, weights.get("output_hc_norm.weight"), weights.get("output_hc_down.weight"),
                   weights.get("output_hc_up.weight"), EPS, with_inject=False)
    assert got.shape == (2, 2048) and ref.rel_err(got, want) < REL


# ------------------------------------------------------------------ 3. MoE
class _DictWeights:
    """Random weights in GGUF naming, for the small-config MoE test."""
    def __init__(self, d, experts):
        self.d, self.experts = d, experts

    def get(self, name):
        return self.d[name]

    def expert(self, name, e):
        return self.experts[name][e]


@pytest.mark.parametrize("T", [1, 7])
def test_moe_random_small(T):
    """A shrunken config (16 experts, top 4, hidden 64) exercises the same code paths."""
    cfg = ref.hf_config(hidden_size=64, num_experts=16, num_experts_per_tok=4,
                        moe_intermediate_size=32, shared_expert_intermediate_size=48)
    mod = hf.Qwen4MoeTextSparseMoeBlock(cfg)
    g, u, dn = randn(16, 32, 64, scale=0.2), randn(16, 32, 64, scale=0.2), randn(16, 64, 32, scale=0.2)
    d = {"blk.0.ffn_gate_inp.weight": randn(16, 64), "blk.0.ffn_gate_shexp.weight": randn(48, 64, scale=0.2),
         "blk.0.ffn_up_shexp.weight": randn(48, 64, scale=0.2), "blk.0.ffn_down_shexp.weight": randn(64, 48, scale=0.2),
         "blk.0.ffn_gate_inp_shexp.weight": randn(64, scale=0.2)}
    w = _DictWeights(d, {"blk.0.ffn_gate_exps.weight": g, "blk.0.ffn_up_exps.weight": u,
                         "blk.0.ffn_down_exps.weight": dn})
    ref.load_moe(mod, w, 0, range(16))
    x = randn(T, 64)
    want = ref.n(mod(ref.t(x)[None])[0])
    got = L.moe_block(x, 0, w, top_k=4)
    assert ref.rel_err(got, want) < REL


def test_router_matches_reference_and_ties():
    cfg = ref.hf_config(hidden_size=8, num_experts=6, num_experts_per_tok=3)
    router = hf.Qwen4MoeTextTopKRouter(cfg)
    rw = randn(6, 8)
    ref.set_param(router.weight, rw)
    x = randn(5, 8)
    _, w_want, i_want = router(ref.t(x))
    i_got, w_got = L.route(x, rw, 3)
    assert np.array_equal(i_got, i_want.numpy()) and ref.rel_err(w_got, ref.n(w_want)) < REL
    # exact ties: duplicate expert rows give identical scores; lower id first, equal weights
    rw2 = np.stack([rw[0], rw[1], rw[1], rw[2], rw[1], rw[3]])
    i_tie, w_tie = L.route(x[:1], rw2, 6)
    pos = [list(i_tie[0]).index(e) for e in (1, 2, 4)]
    assert pos == sorted(pos) and pos == list(range(pos[0], pos[0] + 3))
    assert w_tie[0, pos[0]] == w_tie[0, pos[1]] == w_tie[0, pos[2]]
    assert abs(w_tie.sum() - 1.0) < 1e-6


@ref.need_model
@pytest.mark.parametrize("layer,T", [(0, 1), (3, 3)])
def test_moe_real(weights, layer, T):
    """Real layer weights. Only the experts the router picks are read from disk."""
    x = randn(T, 2048)
    idx, _ = L.route(x, weights.get(f"blk.{layer}.ffn_gate_inp.weight"), 8)
    mod = hf.Qwen4MoeTextSparseMoeBlock(ref.hf_config())
    ref.load_moe(mod, weights, layer, np.unique(idx))
    _, _, i_want = mod.gate(ref.t(x))
    assert np.array_equal(np.sort(idx, 1), np.sort(i_want.numpy(), 1))
    want = ref.n(mod(ref.t(x)[None])[0])
    got = L.moe_block(x, layer, weights)
    assert ref.rel_err(got, want) < REL
