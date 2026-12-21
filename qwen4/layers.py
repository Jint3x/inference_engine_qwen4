"""Small building blocks of the Qwen4 forward pass: norms, hyper-connections, MoE.

Every function works on a batch of T tokens at once: activations are float32
arrays with the token axis first, e.g. (T, 2048) or (T, 8192).

Weight conventions (checked against llama.cpp's converter, conversion/qwen.py
`Qwen3NextModel.modify_tensors` and conversion/qwen4exp.py, and its graph code
src/models/qwen4exp.cpp, which says "the converter folded each gamma to (1 + w)"):

  * Hugging Face's Qwen4 RMSNorm computes `norm(x) * (1 + w)`. The GGUF file
    stores `1 + w` already, so here a norm is just `norm(x) * w_gguf`.
    This holds for every `*norm.weight` (hc_*_norm, output_hc_norm, attn_q/k_norm,
    indexer q/k norm, ple_norm_*), with ONE exception:
  * the DeltaNet output norm (`ssm_norm`, HF `linear_attn.norm`) is a different
    class (RMSNormGated) whose formula is plain `norm(x) * w`; its weight is
    stored unchanged.
  * NumPy shapes are (out_features, in_features), the same orientation as a
    PyTorch nn.Linear weight, so a linear layer is `x @ W.T`.
"""
from __future__ import annotations

import os

import numpy as np

F32 = np.float32


# ----------------------------------------------------------------------------
# small math helpers
# ----------------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    """1 / (1 + e^-x), written so that large |x| never overflows.

    np.exp(-x) overflows to inf for x < -88 in float32; inf is still handled
    correctly (1/(1+inf) = 0) but NumPy warns. Splitting on the sign avoids it.
    """
    x = np.asarray(x, dtype=F32)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])                       # x < 0 here, so exp(x) is in (0, 1)
    out[~pos] = ex / (1.0 + ex)
    return out


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU / swish: x * sigmoid(x). The activation of every gated MLP here."""
    return x * sigmoid(x)


def softplus(x: np.ndarray) -> np.ndarray:
    """log(1 + e^x), stable for large x (torch's softplus switches to x above 20)."""
    x = np.asarray(x, dtype=F32)
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20)))).astype(F32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax with the max subtracted first, so exp() never overflows."""
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def linear(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """nn.Linear without bias: x (..., in) @ W(out, in).T -> (..., out)."""
    return x @ w.T


def _kernels_enabled() -> bool:
    return os.environ.get("QWEN4_DISABLE_KERNELS") != "1"


def linear_weight(x: np.ndarray, weights, name: str, use_kernels: bool = True) -> np.ndarray:
    """nn.Linear without bias using `weights`, preferring fused Q8_0 kernels when available."""
    if use_kernels and _kernels_enabled():
        get_raw = getattr(weights, "get_raw", None)
        if get_raw is not None:
            raw_info = get_raw(name)
            if raw_info is not None:
                raw, type_name, (out_features, in_features) = raw_info
                if type_name == "Q8_0":
                    from . import kernels
                    if kernels.is_available() and in_features % kernels.QK8_0 == 0:
                        return kernels.q8_0_matmul(x, raw, out_features, in_features)
    return linear(x, weights.get(name))


# ----------------------------------------------------------------------------
# 1. RMSNorm (plain, grouped, gated)
# ----------------------------------------------------------------------------
def rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float,
             group_size: int | None = None) -> np.ndarray:
    """RMSNorm over the last axis, or over groups of `group_size` features.

    y = x / sqrt(mean(x^2) + eps) * weight          (weight = GGUF's folded 1 + w)

    group_size: the hyper-connection norms see an 8192-wide row that is really
    4 separate 2048-wide streams; each stream gets its own mean-square (HF's
    `group_size=hidden_size`), and then one 8192-long weight scales all of it.

    Edge cases:
      * an all-zero row gives 0 / sqrt(eps) = 0, not NaN: eps keeps the divisor > 0.
      * weight=None skips the scale (used where the reference has no weight).
    """
    x = np.asarray(x, dtype=F32)
    shape = x.shape
    if group_size is not None:
        if shape[-1] % group_size:
            raise ValueError(f"last dim {shape[-1]} is not a multiple of group_size {group_size}")
        x = x.reshape(*shape[:-1], shape[-1] // group_size, group_size)
    # mean of squares per row (or per group); keepdims so it broadcasts back
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = (x / np.sqrt(ms + F32(eps))).reshape(shape)
    if weight is not None:
        y = y * weight
    return y.astype(F32, copy=False)


def rms_norm_gated(x: np.ndarray, weight: np.ndarray, gate: np.ndarray, eps: float,
                   activation: str = "sigmoid") -> np.ndarray:
    """DeltaNet's output norm: rms_norm(x) * weight * act(gate).

    Qwen4's config sets `output_gate_type = "sigmoid"` (llama.cpp: "the one numerical
    difference from Qwen3.5's GDN: sigmoid output gate, not silu"). `weight` is
    the plain HF weight here (no +1: see module docstring). Normalisation is
    over the last axis (one 128-wide head at a time in the caller).
    """
    act = {"sigmoid": sigmoid, "silu": silu}[activation]
    return rms_norm(x, weight, eps) * act(np.asarray(gate, dtype=F32))


# ----------------------------------------------------------------------------
# 2. Hyper-connections
# ----------------------------------------------------------------------------
# The model keeps 4 copies ("streams") of the 2048-wide residual side by side,
# an 8192-wide "hyper" state. Before each sub-block (attention/DeltaNet, then
# MoE) a learned, input-dependent mix collapses the 4 streams into one 2048-wide
# input; after the sub-block its output is added back to each stream with its
# own learned weight ("inject"). The streams start as 4 identical copies of the
# token embedding and are mixed one last time before the output head.

def hc_expand(embeddings: np.ndarray, hc_count: int = 4) -> np.ndarray:
    """(T, 2048) -> (T, 4*2048): HF `hidden_states.repeat(1, 1, hc_count)`.

    `repeat` on the last axis concatenates copies end to end, [e, e, e, e],
    which is np.tile (not np.repeat, which would interleave elements).
    """
    return np.tile(np.asarray(embeddings, dtype=F32), (1,) * (embeddings.ndim - 1) + (hc_count,))


def hc_mix(hyper: np.ndarray, norm_w: np.ndarray, down_w: np.ndarray, up_w: np.ndarray,
           eps: float, hc_count: int = 4, with_inject: bool = True):
    """HF `Qwen4MoeTextGatedResidual.forward`.

    hyper:  (T, 8192) residual streams.
    norm_w: (8192,) GGUF `hc_*_norm` (1 + w folded in).
    down_w: (256 + 4, 8192) GGUF `hc_*_down_inject`: the first 256 rows are HF's
            `input_mix_weight_down`, the last 4 rows `block_inject_weight`
            (llama.cpp concatenates [down | inject] along the output axis; its graph
            reads `n_lo = rows - hc` rows first). With with_inject=False (the final
            mixer, `output_hc_down`, 256 rows) there are no inject rows.
    up_w:   (8192, 256) `hc_*_up` = HF `input_mix_weight_up`.

    Returns (mixed (T, 2048), hyper (unchanged, for the inject step),
             inject_w (T, 4)) or just `mixed` when with_inject=False.
    """
    T, width = hyper.shape
    hidden = width // hc_count
    # each stream normalised on its own, then scaled by the 8192-long weight
    xn = rms_norm(hyper, norm_w, eps, group_size=hidden)
    proj = linear(xn, down_w) / F32(hc_count)          # both parts are divided by hc_count
    n_low = down_w.shape[0] - (hc_count if with_inject else 0)
    low = silu(proj[:, :n_low])                         # (T, 256) low-rank bottleneck
    mix = sigmoid(linear(low, up_w))                    # (T, 8192): one gate per feature per stream
    # gate each stream's normalised value, then average the 4 streams
    mixed = (mix * xn).reshape(T, hc_count, hidden).mean(axis=1)
    if not with_inject:
        return mixed.astype(F32, copy=False)
    # 2*sigmoid is centred on 1: a zero logit means "add the output once to this stream"
    inject_w = 2.0 * sigmoid(proj[:, n_low:])          # (T, 4)
    return mixed.astype(F32, copy=False), hyper, inject_w.astype(F32, copy=False)


def hc_mix_weights(hyper: np.ndarray, weights, prefix: str, eps: float,
                   hc_count: int = 4, with_inject: bool = True):
    """Like `hc_mix`, reading tensors from `weights` so Q8_0 projections use fused kernels."""
    T, width = hyper.shape
    hidden = width // hc_count
    down_name = prefix + ("down_inject.weight" if with_inject else "down.weight")
    up_name = prefix + "up.weight"
    xn = rms_norm(hyper, weights.get(prefix + "norm.weight"), eps, group_size=hidden)
    proj = linear_weight(xn, weights, down_name) / F32(hc_count)
    n_low = proj.shape[1] - (hc_count if with_inject else 0)
    low = silu(proj[:, :n_low])
    mix = sigmoid(linear_weight(low, weights, up_name))
    mixed = (mix * xn).reshape(T, hc_count, hidden).mean(axis=1)
    if not with_inject:
        return mixed.astype(F32, copy=False)
    inject_w = 2.0 * sigmoid(proj[:, n_low:])
    return mixed.astype(F32, copy=False), hyper, inject_w.astype(F32, copy=False)


def hc_inject(hyper: np.ndarray, out: np.ndarray, inject_w: np.ndarray) -> np.ndarray:
    """hyper + (out[..., None, :] * w[..., None]).flatten: add the block output to each stream.

    hyper (T, 4*H), out (T, H), inject_w (T, 4) -> (T, 4*H). Stream s gets out * w[:, s].
    """
    T, hc = inject_w.shape
    return hyper + (out[:, None, :] * inject_w[:, :, None]).reshape(T, -1)


# ----------------------------------------------------------------------------
# 3. Mixture of experts
# ----------------------------------------------------------------------------
def route(x: np.ndarray, router_w: np.ndarray, top_k: int, norm_topk: bool = True):
    """HF `Qwen4MoeTextTopKRouter`: softmax over all experts, keep the top k, renormalise.

    x (T, 2048), router_w (n_experts, 2048) = GGUF `ffn_gate_inp`.
    Returns (indices (T, k) int64, weights (T, k) float32), best expert first.

    Ties: torch.topk does not promise an order for equal scores. We use a stable
    sort, so among equal probabilities the lower expert id wins. This can only
    change the result when the tie straddles the k-th place (then any choice is
    as valid as the reference's); ties inside the top k give equal weights and
    therefore the same output in any order.
    """
    logits = linear(x, router_w)
    probs = softmax(logits.astype(F32), axis=-1)
    # stable descending sort: argsort of -p with kind="stable" keeps lower ids first on ties
    idx = np.argsort(-probs, axis=-1, kind="stable")[:, :top_k]
    w = np.take_along_axis(probs, idx, axis=-1)
    if norm_topk:                       # Qwen4's config leaves norm_topk_prob at its default, True
        w = w / w.sum(axis=-1, keepdims=True)
    return idx.astype(np.int64), w.astype(F32)


def swiglu(x: np.ndarray, gate_w: np.ndarray, up_w: np.ndarray, down_w: np.ndarray) -> np.ndarray:
    """One expert (or the shared expert): down( silu(gate x) * up x )."""
    return linear(silu(linear(x, gate_w)) * linear(x, up_w), down_w)


def swiglu_weight(x: np.ndarray, weights, gate_name: str, up_name: str, down_name: str,
                  use_kernels: bool = True) -> np.ndarray:
    """SwiGLU MLP using `weights`, preferring fused Q8_0 kernel when all three matrices are Q8_0."""
    if use_kernels and _kernels_enabled():
        get_raw = getattr(weights, "get_raw", None)
        if get_raw is not None:
            g_info = get_raw(gate_name)
            u_info = get_raw(up_name)
            d_info = get_raw(down_name)
            if g_info is not None and u_info is not None and d_info is not None:
                g_raw, g_type, g_shape = g_info
                u_raw, u_type, u_shape = u_info
                d_raw, d_type, d_shape = d_info
                if g_type == "Q8_0" and u_type == "Q8_0" and d_type == "Q8_0":
                    inter_dim, hidden_dim = g_shape
                    if u_shape == (inter_dim, hidden_dim) and d_shape == (hidden_dim, inter_dim):
                        from . import kernels
                        if (kernels.is_available()
                                and hidden_dim % kernels.QK8_0 == 0
                                and inter_dim % kernels.QK8_0 == 0):
                            return kernels.swiglu_q8_0(
                                x, g_raw, u_raw, d_raw, inter_dim, hidden_dim
                            )
    return swiglu(x, weights.get(gate_name), weights.get(up_name), weights.get(down_name))


def _try_swiglu_q4_k(x: np.ndarray, p: str, e: int, weights) -> np.ndarray | None:
    """Run the fused Q4_K expert kernel if raw Q4_K bytes and native kernels are available."""
    if not _kernels_enabled():
        return None
    expert_raw = getattr(weights, "expert_raw", None)
    if expert_raw is None:
        return None
    from . import kernels
    if not kernels.is_available():
        return None
    g_raw, g_type, g_shape = expert_raw(p + "ffn_gate_exps.weight", e)
    if g_type != "Q4_K":
        return None
    u_raw, u_type, u_shape = expert_raw(p + "ffn_up_exps.weight", e)
    d_raw, d_type, d_shape = expert_raw(p + "ffn_down_exps.weight", e)
    if u_type != "Q4_K" or d_type != "Q4_K":
        return None
    inter_dim, hidden_dim = g_shape
    if u_shape != (inter_dim, hidden_dim) or d_shape != (hidden_dim, inter_dim):
        return None
    if hidden_dim % kernels.QK_K or inter_dim % kernels.QK_K:
        return None
    return kernels.swiglu_q4_k(x, g_raw, u_raw, d_raw, inter_dim, hidden_dim)


def moe_block(x: np.ndarray, layer: int, weights, top_k: int = 8, norm_topk: bool = True,
              use_kernels: bool = True) -> np.ndarray:
    """HF `Qwen4MoeTextSparseMoeBlock` for T tokens: 8 routed experts + 1 gated shared expert.

    `weights` hands out float32 arrays: `.get(name)` for dense tensors and
    `.expert(name, e)` for one routed expert (a WeightStore, or OnDemandWeights).
    When `weights` also exposes `.expert_raw(name, e)` with Q4_K bytes and the
    compiled kernels are available, routed experts run through the fused Q4_K x Q8_K
    kernel without materializing float32 weight matrices.

    Tokens are grouped by expert, so each chosen expert's three matrices are read
    once per call, however many tokens chose it.
    """
    p = f"blk.{layer}."
    x = np.asarray(x, dtype=F32)
    T = x.shape[0]

    # shared expert, scaled by a per-token sigmoid gate (HF: shared_expert_gate is Linear(2048 -> 1))
    shared = swiglu_weight(
        x, weights,
        p + "ffn_gate_shexp.weight",
        p + "ffn_up_shexp.weight",
        p + "ffn_down_shexp.weight",
        use_kernels=use_kernels,
    )
    gate_w = weights.get(p + "ffn_gate_inp_shexp.weight")       # (2048,): one output, so 1-D in GGUF
    shared = sigmoid(x @ gate_w)[:, None] * shared

    idx, w = route(x, weights.get(p + "ffn_gate_inp.weight"), top_k, norm_topk)

    chosen = np.unique(idx)
    exp_names = (p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", p + "ffn_down_exps.weight")
    fetch = getattr(weights, "fetch_experts_raw", None)
    prefetched = fetch(exp_names, chosen) if fetch is not None else None
    if prefetched is not None:
        from . import dequant, kernels
        can_kernel = (
            use_kernels
            and _kernels_enabled()
            and kernels.is_available()
        )
        if can_kernel and len(chosen) > 0:
            first_g = prefetched[int(chosen[0])][0]
            inter_dim, hidden_dim = first_g[2]
            if (
                hidden_dim % kernels.QK_K == 0
                and inter_dim % kernels.QK_K == 0
                and all(
                    g_t == "Q4_K" and u_t == "Q4_K" and d_t == "Q4_K"
                    and g_s == (inter_dim, hidden_dim)
                    and u_s == (inter_dim, hidden_dim)
                    and d_s == (hidden_dim, inter_dim)
                    for e in chosen
                    for (_, g_t, g_s), (_, u_t, u_s), (_, d_t, d_s) in (prefetched[int(e)],)
                )
            ):
                if T == 1:
                    order = np.argsort(idx[0], kind="stable")
                    exp_ids = idx[0, order]
                    exp_offsets = np.arange(len(exp_ids) + 1, dtype=np.int32)
                    tok_ids = np.zeros(len(exp_ids), dtype=np.int32)
                    tok_weights = np.ascontiguousarray(w[0, order], dtype=F32)
                else:
                    flat_exp = idx.reshape(-1)
                    flat_tok = np.repeat(np.arange(T, dtype=np.int32), idx.shape[1])
                    flat_w = w.reshape(-1).astype(F32, copy=False)
                    order = np.argsort(flat_exp, kind="stable")
                    sorted_exp = flat_exp[order]
                    tok_ids = np.ascontiguousarray(flat_tok[order], dtype=np.int32)
                    tok_weights = np.ascontiguousarray(flat_w[order], dtype=F32)
                    exp_ids, counts = np.unique(sorted_exp, return_counts=True)
                    exp_offsets = np.empty(len(exp_ids) + 1, dtype=np.int32)
                    exp_offsets[0] = 0
                    np.cumsum(counts, dtype=np.int32, out=exp_offsets[1:])

                w_gates = [prefetched[int(e)][0][0] for e in exp_ids]
                w_ups = [prefetched[int(e)][1][0] for e in exp_ids]
                w_downs = [prefetched[int(e)][2][0] for e in exp_ids]
                out = kernels.moe_swiglu_q4_k(
                    x, w_gates, w_ups, w_downs,
                    exp_offsets, tok_ids, tok_weights,
                    inter_dim, hidden_dim,
                )
                return out + shared

    out = np.zeros_like(x)
    for e in chosen:                                             # each chosen expert once
        ei = int(e)
        tok, slot = np.nonzero(idx == e)                         # which tokens picked e, at which rank
        xt = x[tok]
        if prefetched is not None:
            (g_raw, g_type, g_shape), (u_raw, u_type, u_shape), (d_raw, d_type, d_shape) = prefetched[ei]
            inter_dim, hidden_dim = g_shape
            if (
                can_kernel
                and g_type == "Q4_K" and u_type == "Q4_K" and d_type == "Q4_K"
                and u_shape == (inter_dim, hidden_dim) and d_shape == (hidden_dim, inter_dim)
                and hidden_dim % kernels.QK_K == 0 and inter_dim % kernels.QK_K == 0
            ):
                y = kernels.swiglu_q4_k(xt, g_raw, u_raw, d_raw, inter_dim, hidden_dim)
            else:
                y = swiglu(
                    xt,
                    dequant.dequantize(g_raw, g_type, (g_shape[1], g_shape[0])),
                    dequant.dequantize(u_raw, u_type, (u_shape[1], u_shape[0])),
                    dequant.dequantize(d_raw, d_type, (d_shape[1], d_shape[0])),
                )
        else:
            y = _try_swiglu_q4_k(xt, p, ei, weights) if use_kernels else None
            if y is None:
                y = swiglu(xt,
                           weights.expert(p + "ffn_gate_exps.weight", ei),
                           weights.expert(p + "ffn_up_exps.weight", ei),
                           weights.expert(p + "ffn_down_exps.weight", ei))
        # a token appears at most once per expert (top-k ids are distinct), so += is safe
        out[tok] += y * w[tok, slot][:, None]
    return out + shared
