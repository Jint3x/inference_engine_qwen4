"""Component 5: QSA sparse attention vs transformers' Qwen4MoeTextAttention (+ indexer).

The HF module is driven the way Qwen4MoeTextModel drives it: mRoPE cos/sin from
Qwen4MoeTextRotaryEmbedding and the cumulative-count mask from
create_compression_mask, with a DynamicCache for prompt + decode steps.
A run with a tiny indexer budget (8 tokens = 2 groups) makes the top-k
selection actually drop tokens. Tolerance REL = 2e-5 of the largest output.
"""
from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest

ref = pytest.importorskip("_reference")
torch, hf = ref.torch, ref.hf
from transformers.masking_utils import create_compression_mask  # noqa: E402

from qwen4.attention import AttentionCache, attention, rope_cos_sin, select_tokens  # noqa: E402
from qwen4.config import CONFIG  # noqa: E402

REL = 2e-5
LAYER = 3                                   # the first QSA layer
rng = np.random.default_rng(2)


def randn(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


class _Dict:
    def __init__(self, d):
        self.d = d

    def get(self, name):
        return self.d[name]


def random_weights():
    p = f"blk.{LAYER}."
    return _Dict({
        p + "attn_q.weight": randn(8192, 2048, scale=0.03), p + "attn_k.weight": randn(512, 2048, scale=0.03),
        p + "attn_v.weight": randn(512, 2048, scale=0.03), p + "attn_output.weight": randn(2048, 4096, scale=0.02),
        p + "attn_q_norm.weight": 1 + randn(256, scale=0.2), p + "attn_k_norm.weight": 1 + randn(256, scale=0.2),
        p + "indexer.q_proj.weight": randn(512, 2048, scale=0.05),
        p + "indexer.k_proj.weight": randn(128, 2048, scale=0.05),
        p + "indexer.q_norm.weight": 1 + randn(128, scale=0.2), p + "indexer.k_norm.weight": 1 + randn(128, scale=0.2),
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


def run_both(w, steps, budget=None):
    """Feed chunks of `steps` tokens through HF (with cache) and ours; return outputs."""
    over = {} if budget is None else {"indexer_budget": budget}
    cfg = ref.hf_config(**over)
    ours_cfg = CONFIG if budget is None else dataclasses.replace(CONFIG, indexer_top_k=budget)
    mod = hf.Qwen4MoeTextAttention(cfg, LAYER)
    ref.load_attention(mod, w, LAYER)
    rot = hf.Qwen4MoeTextRotaryEmbedding(cfg)
    cache, mine = hf.DynamicCache(config=cfg), AttentionCache()
    x = randn(sum(steps), 2048)
    got, want, done = [], [], 0
    for T in steps:
        xs = ref.t(x[None, done:done + T])
        pos = torch.arange(done, done + T).view(1, 1, -1).expand(3, 1, -1)
        mask = create_compression_mask(config=cfg, inputs_embeds=xs, attention_mask=None, cache=cache)
        want.append(ref.n(mod(xs, rot(xs, pos), attention_mask=mask, cache=cache)[0][0]))
        y, mine = attention(x[done:done + T], LAYER, w, mine, cfg=ours_cfg)
        got.append(y)
        done += T
    return got, want


def test_rope_matches_reference():
    cfg = ref.hf_config()
    rot = hf.Qwen4MoeTextRotaryEmbedding(cfg)
    pos = np.array([0, 1, 7, 1000, 123456])
    cos, sin = rot(ref.t(np.zeros((1, 5, 8))), torch.tensor(pos).view(1, 1, -1).expand(3, 1, -1))
    c, s = rope_cos_sin(pos)
    # bound per position: float32 rounding of the angle p * f (<= 1 ulp of f apart)
    bound = (1e-6 + pos * 1.2e-7)[:, None]
    assert np.all(np.abs(c - ref.n(cos[0])) <= bound) and np.all(np.abs(s - ref.n(sin[0])) <= bound)
    # distinct (t, h, w) positions exercise the (11, 11, 10) interleaved sections
    p3 = np.array([[5, 6], [50, 60], [500, 600]])
    cos3, _ = rot(ref.t(np.zeros((1, 2, 8))), torch.tensor(p3)[:, None, :])
    c3, _ = rope_cos_sin(p3)
    assert ref.max_err(c3, ref.n(cos3[0])) < 1e-4


@pytest.mark.parametrize("steps", [[1], [9], [6, 1, 1, 1], [3, 5]])
def test_attention_random(steps):
    got, want = run_both(random_weights(), steps)
    errs = [ref.rel_err(g, h) for g, h in zip(got, want)]
    assert max(errs) < REL, errs


@pytest.mark.parametrize("steps", [[21], [13, 1, 1, 1, 1]])
def test_attention_small_budget_selects(steps):
    """Budget 8 tokens = 2 groups: queries with > 2 complete groups really drop tokens."""
    got, want = run_both(random_weights(), steps, budget=8)
    errs = [ref.rel_err(g, h) for g, h in zip(got, want)]
    assert max(errs) < REL, errs


def test_select_tokens_edge_cases():
    # T=1 first token: only itself
    m = select_tokens(np.zeros((1, 0), np.float32), np.array([0]), 1, 2048, 4)
    assert m.tolist() == [[True]]
    # index 3 completes group 0 -> attends 0..3; index 4 -> group 0 + itself
    m = select_tokens(np.zeros((2, 2), np.float32), np.array([3, 4]), 5, 2048, 4)
    assert m.tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]
    # budget of 1 group, tied scores: the lower group wins (our documented tie rule)
    m = select_tokens(np.zeros((1, 2), np.float32), np.array([8]), 9, 4, 4)
    assert m.tolist() == [[1, 1, 1, 1, 0, 0, 0, 0, 1]]


@ref.need_model
def test_attention_real_layer3(real):
    got, want = run_both(real, [5, 1, 1])
    errs = [ref.rel_err(g, h) for g, h in zip(got, want)]
    assert max(errs) < REL, errs
