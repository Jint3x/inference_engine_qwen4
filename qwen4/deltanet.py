"""Gated DeltaNet: the linear-attention layer used by 30 of the 40 layers.

Reference: HF `Qwen4MoeTextGatedDeltaNet` (transformers 5.27.1). Per token t and
value head h, with a fixed-size memory matrix S_h (128 x 128) instead of a KV cache:

    S  <- S * exp(g_t)                       decay the whole memory (g_t <= 0)
    S  <- S + k_t (beta_t * (v_t - k_t^T S)) delta rule: store only what S got wrong
    o_t = q_t^T S                            read the memory with the query

before which q, k, v come out of a short causal depthwise convolution (kernel 4,
SiLU) and q, k are L2-normalised. HF processes a prompt in chunks of 64 tokens
(a faster but equivalent algebraic rewrite); we run the per-token recurrence
for every T, which is the same math and simpler to follow.

GGUF layout (llama.cpp converter, see layers.py and tests/_reference.py):
  attn_qkv_gate (12288, 2048) = [q 2048 | k 2048 | v 4096 | z 4096] output rows
  ssm_beta_alpha (64, 2048)   = [b 32 | a 32]
  ssm_a (32,)                 = -exp(A_log)         ssm_dt.bias (32,)
  ssm_conv1d (8192, 4)        depthwise kernel per channel of [q|k|v]
  ssm_norm (128,)             plain weight of the gated output norm
  ssm_out (2048, 4096)
The 32 value heads are stored in "tiled" order: value head j uses key head
j % 16 (HF's grouped order would be j // 2). Every per-value-head tensor in the
file (v, z, b, a, ssm_a, dt bias, conv v channels, ssm_out columns) uses that
same order, so we only need to pair heads the tiled way (np.tile, not np.repeat).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CONFIG
from .layers import F32, linear_weight, rms_norm_gated, sigmoid, silu, softplus


@dataclass
class DeltaNetState:
    """What a DeltaNet layer carries from one call to the next (one sequence).

    conv: the last (kernel - 1) = 3 inputs of the convolution, (3, 8192).
    ssm:  the memory matrices, (32 heads, 128 key dims, 128 value dims).
    Both start as zeros, which is exactly what HF does without a cache
    (zero padding on the left of the convolution, zero initial memory).
    """
    conv: np.ndarray
    ssm: np.ndarray

    @classmethod
    def zeros(cls, cfg=CONFIG) -> "DeltaNetState":
        channels = 2 * cfg.ssm_qk_heads * cfg.ssm_head_dim + cfg.ssm_inner_size
        return cls(np.zeros((cfg.ssm_conv_kernel - 1, channels), F32),
                   np.zeros((cfg.ssm_v_heads, cfg.ssm_head_dim, cfg.ssm_head_dim), F32))


def l2norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """x / sqrt(sum(x^2) + eps) over the last axis (HF/FLA `l2norm`; eps inside the sqrt)."""
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + F32(eps))


def causal_conv(x: np.ndarray, state: np.ndarray, w: np.ndarray, dilation: int = 1):
    """Causal depthwise 1-D convolution over time, then SiLU.

    x (T, C) new inputs, state (S, C) the previous S = (K-1)*dilation inputs,
    w (C, K). out[t, c] = silu( sum_k w[c, k] * xs[t + k*dilation, c] ) where
    xs = [state; x]: the last tap (k = K-1) is the current token, earlier taps
    look `dilation` steps further back each. Returns (out (T, C), new state).
    """
    T = x.shape[0]
    K = w.shape[1]
    xs = np.concatenate([state, x], axis=0)              # (S + T, C)
    out = np.zeros_like(x)
    for k in range(K):
        out += xs[k * dilation:k * dilation + T] * w[:, k]
    return silu(out), xs[xs.shape[0] - state.shape[0]:].copy()


def deltanet(x: np.ndarray, layer: int, weights, state: DeltaNetState | None = None, cfg=CONFIG):
    """One Gated DeltaNet layer on T tokens. Returns (output (T, 2048), new state).

    Pass the state returned by the previous call to continue a sequence (decode,
    or a prompt fed in pieces); None starts a fresh sequence.
    """
    p = f"blk.{layer}."
    x = np.asarray(x, dtype=F32)
    T = x.shape[0]
    nk, nv, dk = cfg.ssm_qk_heads, cfg.ssm_v_heads, cfg.ssm_head_dim
    key_dim, value_dim = nk * dk, cfg.ssm_inner_size
    if state is None:
        state = DeltaNetState.zeros(cfg)

    # --- input projections (one fused matmul each, as stored in the file)
    qkvz = linear_weight(x, weights, p + "attn_qkv_gate.weight")
    qkv, z = qkvz[:, :2 * key_dim + value_dim], qkvz[:, 2 * key_dim + value_dim:]
    ba = linear_weight(x, weights, p + "ssm_beta_alpha.weight")
    b, a = ba[:, :nv], ba[:, nv:]

    # --- short convolution over time mixes each channel with its 3 predecessors
    qkv, conv_state = causal_conv(qkv, state.conv, weights.get(p + "ssm_conv1d.weight"))
    q = qkv[:, :key_dim].reshape(T, nk, dk)
    k = qkv[:, key_dim:2 * key_dim].reshape(T, nk, dk)
    v = qkv[:, 2 * key_dim:].reshape(T, nv, dk)

    # --- per-head scalars: write strength beta in (0,1), log-decay g <= 0
    beta = sigmoid(b)                                                    # (T, 32)
    g = weights.get(p + "ssm_a") * softplus(a + weights.get(p + "ssm_dt.bias"))   # ssm_a < 0

    # --- normalise q, k; scale q by 1/sqrt(d); pair 16 key heads with 32 value heads (tiled)
    q = l2norm(q) / F32(np.sqrt(dk))
    k = l2norm(k)
    decay = np.exp(g).astype(F32)

    # --- the recurrence, one token at a time (fused C/OpenMP across value heads when available)
    import os
    from . import kernels
    if os.environ.get("QWEN4_DISABLE_KERNELS") != "1" and kernels.is_available():
        out, S = kernels.deltanet_recurrence(q, k, v, beta, decay, state.ssm)
    else:
        q_tiled = np.tile(q, (1, nv // nk, 1))                            # head j <- key head j % 16
        k_tiled = np.tile(k, (1, nv // nk, 1))
        S = state.ssm.copy()
        out = np.empty((T, nv, dk), F32)
        for t in range(T):
            S *= decay[t][:, None, None]
            kv_mem = np.einsum("hk,hkv->hv", k_tiled[t], S)               # what S predicts for k_t
            delta = (v[t] - kv_mem) * beta[t][:, None]
            S += k_tiled[t][:, :, None] * delta[:, None, :]               # rank-1 update per head
            out[t] = np.einsum("hk,hkv->hv", q_tiled[t], S)

    # --- gated RMSNorm per head (sigmoid of z), then the output projection
    out = rms_norm_gated(out, weights.get(p + "ssm_norm.weight"), z.reshape(T, nv, dk), cfg.rms_norm_eps)
    y = linear_weight(out.reshape(T, value_dim), weights, p + "ssm_out.weight")
    return y.astype(F32, copy=False), DeltaNetState(conv_state, S)
