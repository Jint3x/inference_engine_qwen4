"""Components 7-8: embedding, output head, decoder layers and the model forward.

The full HF model (57B parameters) cannot be built here, so the model test uses
HF's own Qwen4MoeTextModel cut to its first 4 layers (DeltaNet 0, DeltaNet+PLE 1,
DeltaNet 2, QSA 3) with the real GGUF weights, and compares the final mixed
hidden state for a prompt and two decode steps. This exercises the same wiring
as the 40-layer model: embedding, 4x expand, PLE ids, rotary + masks, every
layer kind, caches, and the final mixer. Built on the meta device: only the
tensors we fill (and the embedding rows / experts actually used) take memory.
Tolerance REL = 2e-5 of the largest value.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

ref = pytest.importorskip("_reference")
torch, hf = ref.torch, ref.hf

from qwen4 import model as M  # noqa: E402
from qwen4.config import CONFIG  # noqa: E402

REL = 2e-5
N_LAYERS = 4


@pytest.fixture(scope="module")
def real():
    import os
    if not os.path.exists(ref.FIRST):
        pytest.skip("model files not found")
    from qwen4.gguf import GGUFModel
    from qwen4.weights import OnDemandWeights
    m = GGUFModel(ref.FIRST)
    yield ref.RowSource(OnDemandWeights(m))
    m.close()


def build_hf_model(w, used_experts, ids):
    full = ref.hf_config()
    cfg = ref.hf_config(num_hidden_layers=N_LAYERS, layer_types=full.layer_types[:N_LAYERS])
    with torch.device("meta"):
        mod = hf.Qwen4MoeTextModel(cfg)
    for layer in mod.layers:
        if layer.ple is not None:
            ref.stub_ple_table(layer.ple, w)
    mod.to_empty(device="cpu")
    mod.rotary_emb = hf.Qwen4MoeTextRotaryEmbedding(cfg)          # its buffers were on meta
    ids = np.unique(ids)
    mod.embed_tokens.weight.data[torch.tensor(ids)] = ref.t(w.rows(M.TOKEN_EMBD, ids))
    for i, layer in enumerate(mod.layers):
        if layer.ple is not None:
            ref.rebuild_ple_buffers(layer.ple)
            ref.load_ple_dense(layer.ple, w, i)
        ref.load_gated_residual(layer.attn_hyper_connection, w, f"blk.{i}.hc_attn_")
        ref.load_gated_residual(layer.mlp_hyper_connection, w, f"blk.{i}.hc_ffn_")
        if cfg.layer_types[i] == "linear_attention":
            ref.load_deltanet(layer.linear_attn, w, i)
        else:
            ref.load_attention(layer.self_attn, w, i)
        ref.load_moe(layer.mlp, w, i, sorted(used_experts.get(i, ())))
    ref.load_gated_residual(mod.hyper_connection_mixer, w, "output_hc_", with_inject=False)
    return cfg, mod


@ref.need_model
def test_model_first_4_layers_real(real):
    cfg4 = dataclasses.replace(CONFIG, n_layers=N_LAYERS)
    steps = [[9707, 11, 1879, 0, 248044, 3555], [13], [151]]      # includes "!" and an EOS mid-prompt
    rec = ref.ExpertRecorder(real)
    cache, got = None, []
    for ids in steps:
        y, cache = M.forward(ids, rec, cache, cfg=cfg4, logits="none")
        got.append(y)
    cfg, mod = build_hf_model(real, rec.used, sum(steps, []))
    hcache, want = hf.DynamicCache(config=cfg), []
    for ids in steps:
        out = mod(input_ids=torch.tensor([ids]), cache=hcache, use_cache=True)
        want.append(ref.n(out.last_hidden_state[0]))
    errs = [ref.rel_err(g, h) for g, h in zip(got, want)]
    assert max(errs) < REL, errs
    assert cache.length == sum(map(len, steps))


@ref.need_model
def test_embed_and_head_real(real):
    """Embedding rows are token ids (row = token); the head is x @ output.weight.T.
    The head is checked on a 3000-token slice of the vocabulary (the whole Q8_0
    matrix is 540 MB of mostly never-read disk)."""
    from qwen4 import dequant
    m = real.base.model
    ids = np.array([0, 1, 9707, 248045])
    e = M.embed(ids, real)
    assert e.shape == (4, 2048)
    assert np.array_equal(e[2], dequant.rows(m, M.TOKEN_EMBD, 9707, 9708)[0])

    class Slice:
        def get(self, name):
            return dequant.rows(m, M.OUTPUT, 1000, 4000)
    lin = torch.nn.Linear(2048, 3000, bias=False)
    ref.set_param(lin.weight, Slice().get(None))
    h = np.random.default_rng(4).standard_normal((2, 2048)).astype(np.float32)
    assert ref.rel_err(M.lm_head(h, Slice()), ref.n(lin(ref.t(h)))) < REL


def test_forward_rejects_empty():
    with pytest.raises(ValueError):
        M.forward([], None)
