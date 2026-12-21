"""PLE ("per-layer embedding"), the n-gram "engram" layer, used once, at layer index 1.

Reference: HF `Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer` (transformers 5.27.1).

For every token it looks up 16 vectors of 128 numbers in a huge hashed table
(`per_layer_token_embd`, 160M rows, IQ4_NL), keyed by the last 2 and last 3
token ids (bigram and trigram, 8 hash "heads" each), and adds a gated version
of them to all 4 hyper-connection streams:

  ids:     bigram/trigram hashes -> 16 row ids per token (n-grams never reach
           back across an end-of-text token 248044; missing tokens count as it)
  emb:     16 rows concatenated -> (T, 2048)
  key:     norm_key(emb @ Wk) as 4 streams     value: emb @ Wv  (T, 2048)
  query:   norm_query(hyper state) as 4 streams
  gate_s = signed_sqrt( <key_s, query_s> / sqrt(2048) )   one scalar per stream
  gv_s   = sigmoid(gate_s) * value                         (T, 4*2048)
  out    = gv + silu(dilated causal conv(norm_conv(gv)))   kernel 4, dilation 3

The returned (T, 8192) is ADDED to the hyper state before the layer's attention mix.

Hash constants (multipliers, head offsets, head vocab sizes) come from the GGUF
metadata (`qwen4/config.py`), exactly the integers HF derives from its seed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CONFIG
from .deltanet import causal_conv
from .layers import F32, linear_weight, rms_norm, sigmoid

TABLE = "per_layer_token_embd.weight"


@dataclass
class PLEState:
    """What the PLE layer carries between calls: the last 2 token ids (for the
    n-grams of the next tokens) and the last 9 inputs of the dilated conv."""
    ids: np.ndarray            # (ngram_size - 1,) int64
    conv: np.ndarray           # ((kernel - 1) * dilation, 8192) float32

    @classmethod
    def fresh(cls, cfg=CONFIG) -> "PLEState":
        hc_hidden = cfg.hc_count * cfg.hidden_size
        return cls(np.full(cfg.ple_ngram_size - 1, cfg.ple_eos_token_id, np.int64),
                   np.zeros(((cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size, hc_hidden), F32))


def shift_right_ignore_eos(history: np.ndarray, shift: int, eos: int) -> np.ndarray:
    """history[i - shift], or `eos` when that token is before the start or there is an
    end-of-text token strictly between it and i (HF `_shift_right_ignore_eos`)."""
    if shift == 0:
        return history
    L = history.shape[0]
    pos = np.arange(L)
    eos_pos = np.where(history == eos, pos, -1)
    prev_inclusive = np.maximum.accumulate(eos_pos)
    prev = np.concatenate([[-1], prev_inclusive[:-1]])        # last EOS strictly before i
    in_segment = pos - (prev + 1)                             # distance from the segment start
    src = pos - shift
    shifted = history[np.maximum(src, 0)]
    valid = (in_segment >= shift) & (src >= 0)
    return np.where(valid, shifted, eos)


def ngram_ids(ids: np.ndarray, state: PLEState, cfg=CONFIG):
    """Table rows (T, 16) for new tokens `ids`, and the updated id context.

    For the n-gram of length n (2 or 3): h = XOR over j < n of (token[i-j] * m_j),
    row = h mod vocab_head + offset_head, for each of that n's 8 heads.
    All products fit in int64 (ids < 2^18, multipliers < 2^45), and everything
    is non-negative, so `%` equals torch.remainder.
    """
    ids = np.asarray(ids, dtype=np.int64)
    eos = cfg.ple_eos_token_id
    history = np.concatenate([state.ids, ids])
    shifted = [shift_right_ignore_eos(history, s, eos) for s in range(cfg.ple_ngram_size)]
    mult = np.array(cfg.ple_layer_multipliers, dtype=np.int64)
    sizes = np.array(cfg.ple_head_vocab_sizes, dtype=np.int64)
    offs = np.array(cfg.ple_head_offsets, dtype=np.int64)
    hpn = cfg.ple_heads_per_ngram
    blocks = []
    for n in range(2, cfg.ple_ngram_size + 1):
        mixed = shifted[0] * mult[0]
        for j in range(1, n):
            mixed = np.bitwise_xor(mixed, shifted[j] * mult[j])
        h = slice((n - 2) * hpn, (n - 1) * hpn)
        blocks.append(mixed[:, None] % sizes[h] + offs[h])
    rows = np.concatenate(blocks, axis=1)[-ids.shape[0]:]
    return rows, history[-(cfg.ple_ngram_size - 1):].copy()


def ple(hyper: np.ndarray, ids: np.ndarray, layer: int, weights, state: PLEState | None = None, cfg=CONFIG):
    """The PLE layer on T tokens: returns (addition to the hyper state (T, 8192), new state)."""
    p = f"blk.{layer}."
    eps = cfg.rms_norm_eps
    H, hc = cfg.hidden_size, cfg.hc_count
    T = hyper.shape[0]
    if state is None:
        state = PLEState.fresh(cfg)

    rows, ctx = ngram_ids(ids, state, cfg)
    emb = weights.rows(TABLE, rows).reshape(T, -1)                        # (T, 16*128 = 2048)

    key = rms_norm(linear_weight(emb, weights, p + "ple_key.weight"), weights.get(p + "ple_norm_key.weight"),
                   eps, group_size=H).reshape(T, hc, H)
    value = linear_weight(emb, weights, p + "ple_value.weight")           # (T, 2048), shared by streams
    query = rms_norm(hyper, weights.get(p + "ple_norm_query.weight"), eps, group_size=H).reshape(T, hc, H)

    gate = (key * query).sum(axis=-1, keepdims=True) / F32(np.sqrt(H))    # (T, 4, 1)
    # signed square root: keeps the sign, compresses large values; 1e-6 floor avoids sqrt(0) issues
    gate = np.sqrt(np.maximum(np.abs(gate), F32(1e-6))) * np.sign(gate)
    gated = (sigmoid(gate) * value[:, None, :]).reshape(T, hc * H)
    gated_n = rms_norm(gated, weights.get(p + "ple_norm_conv.weight"), eps, group_size=H)

    conv, conv_state = causal_conv(gated_n, state.conv, weights.get(p + "ple_conv1d.weight"),
                                   dilation=cfg.ple_ngram_size)           # dilation = ngram size (3)
    return (gated + conv).astype(F32, copy=False), PLEState(ctx, conv_state)
