"""Component 6: PLE / engram layer vs transformers' Qwen4MoeTextPLELayer.

HF's module would allocate the whole 160M x 128 n-gram table (82 GB float32), so
it is built on the meta device and its table is replaced by a stub that serves
rows on demand from the same source as ours. The hash constants HF derives from
its seed are checked against the GGUF metadata constants we use.
Tolerance REL = 2e-5 of the largest output value; row ids must match exactly.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

ref = pytest.importorskip("_reference")
torch, hf = ref.torch, ref.hf

from qwen4.config import CONFIG  # noqa: E402
from qwen4.ple import PLEState, ngram_ids, ple  # noqa: E402

REL = 2e-5
EOS = CONFIG.ple_eos_token_id
rng = np.random.default_rng(3)


def randn(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


class _Dict:
    def __init__(self, d):
        self.d = d

    def get(self, name):
        return self.d[name]


def hf_ple(src):
    cfg = ref.hf_config()
    with torch.device("meta"):
        mod = hf.Qwen4MoeTextPLELayer(cfg, 1, 0)
    ref.stub_ple_table(mod, src)
    mod.to_empty(device="cpu")
    ref.rebuild_ple_buffers(mod)
    ref.load_ple_dense(mod, src, 1)
    return cfg, mod


def random_src():
    p = "blk.1."
    d = {p + "ple_key.weight": randn(8192, 2048, scale=0.03), p + "ple_value.weight": randn(2048, 2048, scale=0.03),
         p + "ple_norm_key.weight": 1 + randn(8192, scale=0.2), p + "ple_norm_query.weight": 1 + randn(8192, scale=0.2),
         p + "ple_norm_conv.weight": 1 + randn(8192, scale=0.2), p + "ple_conv1d.weight": randn(8192, 4, scale=0.5)}
    return ref.RowSource(_Dict(d), table=randn(997, 128))


def test_hash_constants_match_hf_derivation():
    cfg = ref.hf_config()
    mult = hf._build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, cfg.seed).tolist()
    assert mult == list(CONFIG.ple_layer_multipliers)
    sizes = [hf._find_nth_prime_after(cfg.ngram_vocab_size_base - 1, i + 1) for i in range(16)]
    assert sizes == list(CONFIG.ple_head_vocab_sizes)
    assert list(np.cumsum([0] + sizes[:-1])) == list(CONFIG.ple_head_offsets)


def run_both(src, ids_steps):
    cfg, mod = hf_ple(src)
    cache = hf.DynamicCache(config=cfg)
    st, got, want = None, [], []
    for ids in ids_steps:
        T = len(ids)
        h = randn(T, 8192)
        want.append(ref.n(mod(ref.t(h[None]), torch.tensor([ids]), cache)[0]))
        y, st = ple(h, np.array(ids), 1, src, st)
        got.append(y)
    return got, want


@pytest.mark.parametrize("steps", [[[17]], [[5, 9, EOS, 300, 300, 248045, 7]], [[1, 2, 3], [EOS], [4], [5]]])
def test_ple_random(steps):
    got, want = run_both(random_src(), steps)
    errs = [ref.rel_err(g, h) for g, h in zip(got, want)]
    assert max(errs) < REL, errs


def test_ngram_ids_eos_and_state():
    ids = np.array([10, 11, EOS, 12, 13])
    rows, ctx = ngram_ids(ids, PLEState.fresh())
    rows_a, ctx_a = ngram_ids(ids[:3], PLEState.fresh())
    rows_b, ctx_b = ngram_ids(ids[3:], PLEState(ctx_a, None))
    assert np.array_equal(rows, np.concatenate([rows_a, rows_b])) and np.array_equal(ctx, ctx_b)
    # token 12 directly after EOS: its bigram/trigram see only EOS before it, like the first token
    first, _ = ngram_ids(np.array([12]), PLEState.fresh())
    assert np.array_equal(rows[3], first[0])
    assert rows.min() >= 0 and rows.max() < 160003584


@ref.need_model
def test_ple_real_layer1():
    from qwen4.gguf import GGUFModel
    from qwen4.weights import OnDemandWeights
    with GGUFModel(ref.FIRST) as m:
        got, want = run_both(ref.RowSource(OnDemandWeights(m)), [[9707, 11, 1879], [13]])
    errs = [ref.rel_err(g, h) for g, h in zip(got, want)]
    assert max(errs) < REL, errs
