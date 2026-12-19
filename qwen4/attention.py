"""Qwen Sparse Attention (QSA): the full-attention layers (every 4th layer).

Reference: HF `Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer` (transformers
5.27.1) and the helpers `prepare_compression_groups`, `select_compression_indices`,
`build_attention_mask_from_topk`.

Ordinary gated GQA attention (16 query heads, 2 KV heads, head dim 256, output
multiplied by sigmoid(gate)), except that each query only looks at a SUBSET of
the past tokens, chosen by a small "indexer":

  1. The indexer has its own 4 query heads and 1 key head (dim 128).
  2. Past keys are pooled in groups of 4 consecutive tokens ("compression"):
     mean of the raw keys -> RMSNorm -> RoPE at the group's first position.
  3. Score of group g for query t = sum over the 4 heads of relu(q_t . k_g) / sqrt(128).
  4. Only complete groups that end at or before t are candidates. The best
     budget/4 = 512 of them are selected, and expanded back to their 4 tokens.
  5. The tokens of t's own unfinished group (up to and including t) are always added.

With at most 512 complete groups (prompts up to ~2048 tokens) every candidate is
selected, so QSA is then exactly ordinary causal attention. The selection only
starts to drop tokens beyond that.

RoPE: "partial" (only the first 64 of 256 dims, 25%) and "multimodal" (mRoPE):
the 32 frequencies are split into sections (11, 11, 10) for the time / height /
width position of a token, interleaved (freq i uses axis i % 3 while that axis's
section lasts). Text tokens have the same position on all three axes, so for
text this is plain RoPE; we still implement the split for faithfulness.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import CONFIG
from .layers import F32, linear, rms_norm, sigmoid, softmax


# ----------------------------------------------------------------------------
# rotary position embedding
# ----------------------------------------------------------------------------
def rope_inv_freq(cfg=CONFIG) -> np.ndarray:
    """1 / theta^(2i / 64) for i = 0..31, rounded to float32.

    Computed in float64 and rounded once: HF computes the power in float32 and
    lands within 1 ulp of this (NumPy's float32 pow is off by up to 2 ulp). At
    position p a 1-ulp frequency difference moves the angle by ~p * 6e-8 rad,
    so very long contexts differ slightly between any two implementations.
    """
    dim = cfg.rope_dims
    exponent = np.arange(0, dim, 2, dtype=np.float64) / dim
    return (1.0 / (float(cfg.rope_theta) ** exponent)).astype(F32)


def rope_cos_sin(positions: np.ndarray, cfg=CONFIG):
    """cos, sin tables (T, 64) for the given positions.

    positions: (T,) for text (all three mRoPE axes equal) or (3, T) for
    (time, height, width). HF `Qwen4MoeTextRotaryEmbedding.forward` +
    `recomposition_frequencies` with mrope_section (11, 11, 10).
    """
    pos = np.asarray(positions)
    if pos.ndim == 1:
        pos = np.broadcast_to(pos, (3, pos.shape[0]))
    freqs = pos.astype(F32)[..., None] * rope_inv_freq(cfg)          # (3, T, 32)
    f = freqs[0].copy()                                               # time axis by default
    sections = cfg.rope_sections
    for axis in (1, 2):                                               # interleave height, width
        sl = slice(axis, sections[axis] * 3, 3)
        f[:, sl] = freqs[axis][:, sl]
    emb = np.concatenate([f, f], axis=-1)                             # (T, 64): halves share freqs
    return np.cos(emb).astype(F32), np.sin(emb).astype(F32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotate the first 64 dims of x (..., T, heads, dim) or (T, dim); the rest pass through.

    Uses the "rotate half" convention: pairs are (i, i + 32), not adjacent dims.
    cos/sin are (T, 64) and broadcast over any head axis that follows T.
    """
    r = cos.shape[-1]
    shape = (cos.shape[0],) + (1,) * (x.ndim - 2) + (r,)
    c, s = cos.reshape(shape), sin.reshape(shape)
    xr, xp = x[..., :r], x[..., r:]
    half = r // 2
    rot = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    return np.concatenate([xr * c + rot * s, xp], axis=-1).astype(F32, copy=False)


# ----------------------------------------------------------------------------
# cache
# ----------------------------------------------------------------------------
@dataclass
class AttentionCache:
    """Everything a QSA layer keeps between calls, for one sequence.

    k, v:        (N, 2, 256) keys (after norm + RoPE) and values of all N past tokens.
    idx_groups:  (G, 128) compressed indexer keys of the G complete groups.
    idx_tail:    (n, 128) raw indexer keys of the unfinished group (n < 4).
    """
    k: np.ndarray = field(default_factory=lambda: np.zeros((0, CONFIG.n_kv_heads, CONFIG.head_dim), F32))
    v: np.ndarray = field(default_factory=lambda: np.zeros((0, CONFIG.n_kv_heads, CONFIG.head_dim), F32))
    idx_groups: np.ndarray = field(default_factory=lambda: np.zeros((0, CONFIG.indexer_head_dim), F32))
    idx_tail: np.ndarray = field(default_factory=lambda: np.zeros((0, CONFIG.indexer_head_dim), F32))

    @classmethod
    def empty(cls, cfg=CONFIG) -> "AttentionCache":
        return cls(
            np.zeros((0, cfg.n_kv_heads, cfg.head_dim), F32),
            np.zeros((0, cfg.n_kv_heads, cfg.head_dim), F32),
            np.zeros((0, cfg.indexer_head_dim), F32),
            np.zeros((0, cfg.indexer_head_dim), F32),
        )

    @property
    def length(self) -> int:
        return self.k.shape[0]


# ----------------------------------------------------------------------------
# the indexer: which past tokens each query may attend to
# ----------------------------------------------------------------------------
def _compress(raw: np.ndarray, start: int, k_norm_w: np.ndarray, eps: float, cfg=CONFIG) -> np.ndarray:
    """Complete groups of raw indexer keys (n*4, 128) -> (n, 128) compressed keys.

    `start` is the token index of the first raw key; group j's RoPE uses the
    position of its first token, start + 4j (HF keeps the group-start cos/sin).
    """
    g = cfg.compress_ratios[3]
    n = raw.shape[0] // g
    pooled = raw[:n * g].reshape(n, g, -1).mean(axis=1)
    pooled = rms_norm(pooled, k_norm_w, eps)
    cos, sin = rope_cos_sin(start + g * np.arange(n), cfg)
    return apply_rope(pooled, cos, sin)


def select_tokens(scores: np.ndarray, query_index: np.ndarray, n_kv: int, budget: int, group: int) -> np.ndarray:
    """Boolean mask (T, n_kv): which cached tokens each query attends to.

    scores: (T, G) indexer scores of every compressed group so far.
    query_index: (T,) token index of each query (= number of earlier tokens).
    HF `select_compression_indices`: groups g with g < (index + 1) // group are
    candidates; top min(budget // group, G) by score (ties: lower group first,
    our choice; torch.topk leaves it open), expanded to tokens; plus the query's
    own unfinished group up to itself.
    """
    T, G = scores.shape
    mask = np.zeros((T, n_kv), dtype=bool)
    k = min(budget // group, G)
    for t in range(T):
        count = int(query_index[t]) + 1                    # tokens visible to this query
        complete = count // group
        if complete and k:
            cand = np.arange(complete)
            if complete > k:                               # only now does selection drop anything
                order = np.argsort(-scores[t, :complete], kind="stable")[:k]
                cand = cand[order]
            tok = (cand[:, None] * group + np.arange(group)).ravel()
            mask[t, tok] = True
        mask[t, complete * group:count] = True             # own unfinished group, causal
    return mask


def indexer(x, cos, sin, layer, weights, cache: AttentionCache, query_index, cfg=CONFIG):
    """Run the indexer for T new tokens and update the cache's compressed keys.

    Returns the (T, N_total) attention mask, N_total = tokens in the cache after
    this call. It only updates the indexer part of the cache (groups and tail).
    """
    p = f"blk.{layer}."
    eps = cfg.rms_norm_eps
    T = x.shape[0]
    hd, nh = cfg.indexer_head_dim, cfg.indexer_heads
    group = cfg.compress_ratios[3]

    q = linear(x, weights.get(p + "indexer.q_proj.weight")).reshape(T, nh, hd)
    q = apply_rope(rms_norm(q, weights.get(p + "indexer.q_norm.weight"), eps), cos, sin)
    k_raw = linear(x, weights.get(p + "indexer.k_proj.weight"))         # (T, 128), pooled raw

    # append the new raw keys to the unfinished group, compress every group that completes
    pending = np.concatenate([cache.idx_tail, k_raw])
    first = cache.idx_groups.shape[0] * group                            # token index of pending[0]
    n_done = pending.shape[0] // group
    if n_done:
        new = _compress(pending[:n_done * group], first, weights.get(p + "indexer.k_norm.weight"), eps, cfg)
        cache.idx_groups = np.concatenate([cache.idx_groups, new])
    cache.idx_tail = pending[n_done * group:]

    # score every compressed group for every query: sum_h relu(q_h . k_g) / sqrt(128)
    s = np.einsum("thd,gd->thg", q, cache.idx_groups)
    scores = np.maximum(s, 0).sum(axis=1) / F32(np.sqrt(hd))
    n_kv = int(query_index[-1]) + 1
    return select_tokens(scores, query_index, n_kv, cfg.indexer_top_k, group)


# ----------------------------------------------------------------------------
# the attention layer
# ----------------------------------------------------------------------------
def attention(x: np.ndarray, layer: int, weights, cache: AttentionCache | None = None,
              positions: np.ndarray | None = None, cfg=CONFIG):
    """One QSA layer on T new tokens. Returns (output (T, 2048), cache).

    positions defaults to cache.length + arange(T) (plain text). The cache is
    updated in place (a fresh one is made when None) and also returned.
    """
    p = f"blk.{layer}."
    eps = cfg.rms_norm_eps
    x = np.asarray(x, dtype=F32)
    T = x.shape[0]
    H, KV, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    if cache is None:
        cache = AttentionCache.empty(cfg)
    query_index = cache.length + np.arange(T)
    if positions is None:
        positions = query_index
    cos, sin = rope_cos_sin(positions, cfg)

    # q_proj gives [q | gate] for each head: (T, 16, 512) -> two (T, 16, 256)
    qg = linear(x, weights.get(p + "attn_q.weight")).reshape(T, H, 2 * D)
    q, gate = qg[..., :D], qg[..., D:].reshape(T, H * D)
    q = apply_rope(rms_norm(q, weights.get(p + "attn_q_norm.weight"), eps), cos, sin)
    k = linear(x, weights.get(p + "attn_k.weight")).reshape(T, KV, D)
    k = apply_rope(rms_norm(k, weights.get(p + "attn_k_norm.weight"), eps), cos, sin)
    v = linear(x, weights.get(p + "attn_v.weight")).reshape(T, KV, D)

    mask = indexer(x, cos, sin, layer, weights, cache, query_index, cfg)   # (T, N)
    cache.k = np.concatenate([cache.k, k])
    cache.v = np.concatenate([cache.v, v])

    # grouped-query attention: query head h reads KV head h // 8
    rep = H // KV
    K = np.repeat(cache.k, rep, axis=1)                                   # (N, 16, 256)
    V = np.repeat(cache.v, rep, axis=1)
    scores = np.einsum("thd,nhd->htn", q, K) / F32(np.sqrt(D))           # (16, T, N)
    scores = np.where(mask[None], scores, F32(-np.inf))                   # every row keeps >= 1 token
    probs = softmax(scores, axis=-1)
    out = np.einsum("htn,nhd->thd", probs, V).reshape(T, H * D)

    out = out * sigmoid(gate)                                             # per-feature output gate
    return linear(out, weights.get(p + "attn_output.weight")).astype(F32, copy=False), cache
