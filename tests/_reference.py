"""Shared helpers for the tests that compare our NumPy layers with Hugging Face's Qwen4.

The reference is transformers 5.27.1's `models/qwen4_moe/modeling_qwen4_moe.py`
(Copyright 2026 The Qwen Team and The HuggingFace Inc. team, Apache License 2.0),
used as installed; nothing is copied. Tests import this module through
`pytest.importorskip`, so they skip cleanly when torch or transformers is missing.

The HF config is the model's own `config.json` text_config
(tests/fixtures/qwen4_hf_text_config.json, from huggingface.co/Qwen/Qwen4-35B-A3B).

GGUF -> HF weight conversion, i.e. undoing llama.cpp's converter
(conversion/qwen.py `Qwen3NextModel` + `_LinearAttentionVReorderBase`, conversion/qwen4exp.py):
  * `*norm.weight` (except the DeltaNet `ssm_norm`) were stored as 1 + w: subtract 1.
  * `hc_*_down_inject` = cat([input_mix_weight_down, block_inject_weight]) along rows.
  * `attn_qkv_gate` = cat([in_proj_qkv, in_proj_z]); `ssm_beta_alpha` = cat([in_proj_b, in_proj_a]).
  * `ssm_a` = -exp(A_log).
  * DeltaNet value heads were reordered from grouped-by-key-head to tiled order.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402

HERE = os.path.dirname(__file__)
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", "/home/user/models/qwen4-35b-a3b-q4_k_m")
FIRST = os.path.join(MODEL_DIR, "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
need_model = pytest.mark.skipif(not os.path.exists(FIRST), reason="model files not found")

torch.set_grad_enabled(False)


def hf_config(**overrides) -> Qwen4MoeTextConfig:
    """The real model's text config (eager attention), with optional overrides for small tests."""
    with open(os.path.join(HERE, "fixtures", "qwen4_hf_text_config.json")) as f:
        d = json.load(f)
    d.update(overrides)
    cfg = Qwen4MoeTextConfig(**d)
    cfg._attn_implementation = "eager"
    return cfg


def t(a) -> "torch.Tensor":
    """NumPy -> float32 torch tensor (a copy, so later edits don't alias)."""
    return torch.tensor(np.asarray(a, dtype=np.float32))


def n(x) -> np.ndarray:
    return x.detach().to(torch.float32).numpy()


def set_param(param, value) -> None:
    """Copy `value` into an existing parameter, checking the shape matches."""
    value = t(value)
    assert tuple(param.shape) == tuple(value.shape), (tuple(param.shape), tuple(value.shape))
    param.data = value.clone()


def max_err(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def rel_err(a, b) -> float:
    """max |a-b| / max |b|: an error relative to the size of the values."""
    b = np.asarray(b, dtype=np.float64)
    return max_err(a, b) / max(float(np.max(np.abs(b))), 1e-30)


# ---------------------------------------------------------------- weight transforms
def untile_v_heads(w: np.ndarray, axis: int, n_k: int = 16, n_v: int = 32, head_dim: int = 128) -> np.ndarray:
    """Undo llama.cpp's `_reorder_v_heads`: tiled [r][g] order back to grouped [g][r] order.

    HF value head j = g * r_per_k + r belongs to key head g. The GGUF stores it at
    position r * n_k + g. `axis` is the axis that holds n_v * head_dim entries.
    """
    r = n_v // n_k
    w = np.moveaxis(w, axis, 0)
    rest = w.shape[1:]
    w = w.reshape(r, n_k, head_dim, *rest).transpose(1, 0, 2, *range(3, 3 + len(rest)))
    return np.moveaxis(w.reshape(n_v * head_dim, *rest), 0, axis)


def load_gated_residual(mod, weights, prefix: str, with_inject: bool = True) -> None:
    """GGUF hc tensors (`blk.N.hc_attn_*` or `output_hc_*`) -> HF Qwen4MoeTextGatedResidual."""
    set_param(mod.hc_norm.weight, weights.get(prefix + "norm.weight") - 1.0)
    down = weights.get(prefix + ("down_inject.weight" if with_inject else "down.weight"))
    n_low = mod.input_mix_weight_down.weight.shape[0]
    set_param(mod.input_mix_weight_down.weight, down[:n_low])
    if with_inject:
        set_param(mod.block_inject_weight.weight, down[n_low:])
    set_param(mod.input_mix_weight_up.weight, weights.get(prefix + "up.weight"))


def load_moe(mod, weights, layer: int, experts) -> None:
    """GGUF MoE tensors -> HF Qwen4MoeTextSparseMoeBlock. Only `experts` are filled in
    (the HF expert tensors are allocated but untouched pages cost no RAM)."""
    p = f"blk.{layer}."
    set_param(mod.gate.weight, weights.get(p + "ffn_gate_inp.weight"))
    set_param(mod.shared_expert.gate_proj.weight, weights.get(p + "ffn_gate_shexp.weight"))
    set_param(mod.shared_expert.up_proj.weight, weights.get(p + "ffn_up_shexp.weight"))
    set_param(mod.shared_expert.down_proj.weight, weights.get(p + "ffn_down_shexp.weight"))
    set_param(mod.shared_expert_gate.weight, weights.get(p + "ffn_gate_inp_shexp.weight")[None, :])
    ff = mod.experts.intermediate_dim
    for e in experts:
        e = int(e)
        mod.experts.gate_up_proj.data[e, :ff] = t(weights.expert(p + "ffn_gate_exps.weight", e))
        mod.experts.gate_up_proj.data[e, ff:] = t(weights.expert(p + "ffn_up_exps.weight", e))
        mod.experts.down_proj.data[e] = t(weights.expert(p + "ffn_down_exps.weight", e))


def load_deltanet(mod, weights, layer: int) -> None:
    """GGUF DeltaNet tensors -> HF Qwen4MoeTextGatedDeltaNet."""
    p = f"blk.{layer}."
    key_dim, value_dim, n_v = mod.key_dim, mod.value_dim, mod.num_v_heads
    qkvz = weights.get(p + "attn_qkv_gate.weight")
    qkv, z = qkvz[:2 * key_dim + value_dim], qkvz[2 * key_dim + value_dim:]
    qkv = np.concatenate([qkv[:2 * key_dim], untile_v_heads(qkv[2 * key_dim:], 0)])
    set_param(mod.in_proj_qkv.weight, qkv)
    set_param(mod.in_proj_z.weight, untile_v_heads(z, 0))
    ba = weights.get(p + "ssm_beta_alpha.weight")
    set_param(mod.in_proj_b.weight, untile_v_heads(ba[:n_v], 0, head_dim=1))
    set_param(mod.in_proj_a.weight, untile_v_heads(ba[n_v:], 0, head_dim=1))
    a_log = np.log(-weights.get(p + "ssm_a"))                     # ssm_a = -exp(A_log)
    set_param(mod.A_log, untile_v_heads(a_log, 0, head_dim=1))
    set_param(mod.dt_bias, untile_v_heads(weights.get(p + "ssm_dt.bias"), 0, head_dim=1))
    conv = weights.get(p + "ssm_conv1d.weight")                   # (channels, 4)
    conv = np.concatenate([conv[:2 * key_dim], untile_v_heads(conv[2 * key_dim:], 0)])
    set_param(mod.conv1d.weight, conv[:, None, :])
    set_param(mod.norm.weight, weights.get(p + "ssm_norm.weight"))  # plain weight, no +1
    set_param(mod.out_proj.weight, untile_v_heads(weights.get(p + "ssm_out.weight"), 1))


def load_attention(mod, weights, layer: int) -> None:
    """GGUF QSA attention tensors -> HF Qwen4MoeTextAttention (incl. its indexer)."""
    p = f"blk.{layer}."
    set_param(mod.q_proj.weight, weights.get(p + "attn_q.weight"))     # [q | gate] per head, unchanged
    set_param(mod.k_proj.weight, weights.get(p + "attn_k.weight"))
    set_param(mod.v_proj.weight, weights.get(p + "attn_v.weight"))
    set_param(mod.o_proj.weight, weights.get(p + "attn_output.weight"))
    set_param(mod.q_norm.weight, weights.get(p + "attn_q_norm.weight") - 1.0)
    set_param(mod.k_norm.weight, weights.get(p + "attn_k_norm.weight") - 1.0)
    ix = mod.indexer
    set_param(ix.index_qk_proj.weight, np.concatenate(
        [weights.get(p + "indexer.q_proj.weight"), weights.get(p + "indexer.k_proj.weight")]))
    set_param(ix.q_layernorm.weight, weights.get(p + "indexer.q_norm.weight") - 1.0)
    set_param(ix.k_layernorm.weight, weights.get(p + "indexer.k_norm.weight") - 1.0)


# ---------------------------------------------------------------- PLE table without 82 GB
class RowSource:
    """Wraps a weights object; serves engram-table rows one at a time and remembers
    them (each new row is a random disk read). With `table`, rows are fake:
    table[id % len(table)], for random-weight tests."""
    def __init__(self, base, table=None):
        self.base, self.table, self.seen = base, table, {}

    def get(self, name):
        return self.base.get(name)

    def expert(self, name, e):
        return self.base.expert(name, e)

    def rows(self, name, ids):
        if name != "per_layer_token_embd.weight":
            return self.base.rows(name, ids)
        ids = np.asarray(ids)
        out = np.empty((ids.size, 128), np.float32)
        for i, r in enumerate(ids.ravel()):
            r = int(r)
            if r not in self.seen:
                self.seen[r] = (self.table[r % len(self.table)] if self.table is not None
                                else self.base.rows(name, np.array([r]))[0])
            out[i] = self.seen[r]
        return out.reshape(ids.shape + (128,))


class TableStub(torch.nn.Module):
    """Stands in for HF's 160M-row nn.Embedding n-gram table: ids -> rows from a RowSource."""
    def __init__(self, src):
        super().__init__()
        self.src = src
        self.weight = torch.nn.Parameter(torch.zeros(1))     # HF reads .weight.device

    def forward(self, ids):
        return t(self.src.rows("per_layer_token_embd.weight", ids.numpy()))


def stub_ple_table(ple_mod, src) -> None:
    """Call on a PLE module built on the meta device, BEFORE `.to_empty()`."""
    ple_mod.ple_embedding.ngram_embedding = TableStub(src)


def rebuild_ple_buffers(ple_mod) -> None:
    """After `.to_empty()` the buffers hold garbage: rebuild them as HF's __init__ does."""
    emb = ple_mod.ple_embedding
    emb.layer_multipliers = hf._build_layer_multipliers(emb.unigram_vocab_size, emb.ngram_size,
                                                        emb.ple_layer_index, emb.seed)
    emb.ngram_heads_vocab_sizes = torch.tensor(emb.head_vocab_sizes)
    emb.ngram_heads_offsets = torch.tensor(emb.head_offsets)


def load_ple_dense(mod, weights, layer: int) -> None:
    """PLE projections, norms (-1) and conv of GGUF layer `layer` -> HF PLE module."""
    p = f"blk.{layer}."
    set_param(mod.key_proj.weight, weights.get(p + "ple_key.weight"))
    set_param(mod.value_proj.weight, weights.get(p + "ple_value.weight"))
    for nm in ("key", "query", "conv"):
        set_param(getattr(mod, "norm_" + nm).weight, weights.get(p + f"ple_norm_{nm}.weight") - 1.0)
    set_param(mod.conv1d.weight, weights.get(p + "ple_conv1d.weight")[:, None, :])


class ExpertRecorder:
    """Wraps a weights object and records which routed experts were read, per tensor."""
    def __init__(self, base):
        self.base, self.used = base, {}

    def get(self, name):
        return self.base.get(name)

    def rows(self, name, ids):
        return self.base.rows(name, ids)

    def expert(self, name, e):
        layer = int(name.split(".")[1])
        self.used.setdefault(layer, set()).add(int(e))
        return self.base.expert(name, e)
