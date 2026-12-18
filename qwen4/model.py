"""The whole Qwen4-35B-A3B text model: embedding -> 40 decoder layers -> mixer -> output head.

Reference: HF `Qwen4MoeTextModel.forward`, `Qwen4MoeTextDecoderLayer.forward`
and `Qwen4MoeForCausalLM.forward` (transformers 5.27.1).

  embed   token_embd rows (kept quantized; only the rows needed are decoded)
  expand  4 identical copies -> 8192-wide hyper state
  layer i (i = 0..39):
      [layer 1 only] hyper += PLE(hyper, token ids)
      mix -> DeltaNet (3 of every 4 layers) or QSA attention (every 4th) -> inject
      mix -> MoE (8 routed + 1 shared expert) -> inject
  mix     final hyper-connection mixer (output_hc_*, no inject) -> (T, 2048)
  head    logits = mixed @ output.weight.T   (no other final norm in this model)

`weights` is a WeightStore (the engine) or OnDemandWeights (tests): anything with
`get(name)`, `rows(name, ids)` and `expert(name, e)`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .attention import AttentionCache, attention
from .config import CONFIG
from .deltanet import DeltaNetState, deltanet
from .layers import F32, hc_expand, hc_inject, hc_mix, linear, moe_block
from .ple import PLEState, ple

TOKEN_EMBD = "token_embd.weight"
OUTPUT = "output.weight"


# ----------------------------------------------------------------------------
# 7. embedding and output head
# ----------------------------------------------------------------------------
def embed(ids, weights) -> np.ndarray:
    """Token ids (T,) -> embeddings (T, 2048): just the needed rows of token_embd."""
    return weights.rows(TOKEN_EMBD, np.asarray(ids, dtype=np.int64)).astype(F32, copy=False)


def lm_head(hidden: np.ndarray, weights, name: str = OUTPUT) -> np.ndarray:
    """(T, 2048) -> logits (T, 248320). The head is NOT tied to the embedding
    (tie_word_embeddings = false); it is its own Q8_0 matrix."""
    return linear(np.asarray(hidden, dtype=F32), weights.get(name))


# ----------------------------------------------------------------------------
# 8. decoder layer and the model
# ----------------------------------------------------------------------------
@dataclass
class ModelCache:
    """All per-sequence state: one entry per layer, the PLE state, the token count."""
    layers: list = field(default_factory=lambda: [None] * CONFIG.n_layers)
    ple: dict = field(default_factory=dict)
    length: int = 0


def decoder_layer(hyper: np.ndarray, ids: np.ndarray, layer: int, weights, cache: ModelCache,
                  positions: np.ndarray, cfg=CONFIG) -> np.ndarray:
    """One decoder layer on the (T, 8192) hyper state; updates cache.layers[layer] (and PLE)."""
    p = f"blk.{layer}."
    eps = cfg.rms_norm_eps
    if layer in cfg.ple_layers:
        add, cache.ple[layer] = ple(hyper, ids, layer, weights, cache.ple.get(layer), cfg)
        hyper = hyper + add

    # token mixer: DeltaNet or QSA attention
    x, hyper, w = hc_mix(hyper, weights.get(p + "hc_attn_norm.weight"), weights.get(p + "hc_attn_down_inject.weight"),
                         weights.get(p + "hc_attn_up.weight"), eps, cfg.hc_count)
    if cfg.recurrent_layers[layer]:
        y, cache.layers[layer] = deltanet(x, layer, weights, cache.layers[layer], cfg)
    else:
        y, cache.layers[layer] = attention(x, layer, weights, cache.layers[layer], positions, cfg)
    hyper = hc_inject(hyper, y, w)

    # channel mixer: mixture of experts
    x, hyper, w = hc_mix(hyper, weights.get(p + "hc_ffn_norm.weight"), weights.get(p + "hc_ffn_down_inject.weight"),
                         weights.get(p + "hc_ffn_up.weight"), eps, cfg.hc_count)
    y = moe_block(x, layer, weights, cfg.n_experts_used)
    return hc_inject(hyper, y, w)


def forward(ids, weights, cache: ModelCache | None = None, cfg=CONFIG, logits: str = "last",
            progress=None):
    """Run T new tokens through the model, continuing `cache` (a new one if None).

    logits: "last" -> (1, vocab) for the last token only (all generation needs,
            and it skips a 248320 x 2048 matmul per extra token);
            "all" -> (T, vocab); "none" -> the mixed hidden state (T, 2048).
    progress: optional callable(layer, seconds) called after each layer, so a
              slow first pass can be watched.
    Returns (result, cache).
    """
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    T = ids.shape[0]
    if T == 0:
        raise ValueError("forward() needs at least one token")
    if cache is None:
        cache = ModelCache(layers=[None] * cfg.n_layers)
    positions = cache.length + np.arange(T)

    hyper = hc_expand(embed(ids, weights), cfg.hc_count)
    for layer in range(cfg.n_layers):
        t0 = time.perf_counter()
        hyper = decoder_layer(hyper, ids, layer, weights, cache, positions, cfg)
        if progress is not None:
            progress(layer, time.perf_counter() - t0)
    cache.length += T

    mixed = hc_mix(hyper, weights.get("output_hc_norm.weight"), weights.get("output_hc_down.weight"),
                   weights.get("output_hc_up.weight"), cfg.rms_norm_eps, cfg.hc_count, with_inject=False)
    if logits == "none":
        return mixed, cache
    if logits == "last":
        mixed = mixed[-1:]
    return lm_head(mixed, weights), cache
