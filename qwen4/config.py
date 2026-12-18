"""Hard-coded Qwen4-35B-A3B hyperparameters.

Every value below is copied from the metadata of the checkpoint we use
(ggml-org Qwen4-35B-A3B Q4_K_M, shard 00001-of-00003). The engine reads them
from here, not from the file. `check_metadata` compares them with a file's
metadata at load time, so a different checkpoint fails loudly instead of
running with wrong numbers.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, fields

_RECURRENT = (True, True, True, False) * 10   # 3 DeltaNet layers, then 1 attention layer
_COMPRESS = (0, 0, 0, 4) * 10                 # attention layers compress their KV by 4


@dataclass(frozen=True)
class Qwen4Config:
    # --- model as a whole ---
    architecture: str = "qwen4exp"
    n_layers: int = 40
    hidden_size: int = 2048
    vocab_size: int = 248_320                 # 248,044 BPE tokens + 276 special tokens
    context_length: int = 1_048_576
    rms_norm_eps: float = 1e-6

    # --- which kind of layer each one is ---
    recurrent_layers: tuple[bool, ...] = _RECURRENT   # True = Gated DeltaNet, False = attention
    full_attention_interval: int = 4

    # --- attention layers (Qwen Sparse Attention) ---
    n_heads: int = 16
    n_kv_heads: int = 2
    head_dim: int = 256                       # key length; value length is the same
    value_dim: int = 256
    rope_dims: int = 64                       # RoPE on the first 64 of 256 dims (partial 0.25)
    rope_theta: float = 10_000_000.0
    rope_sections: tuple[int, ...] = (11, 11, 10, 0)   # mRoPE split; matters only for images
    compress_ratios: tuple[int, ...] = _COMPRESS
    indexer_heads: int = 4
    indexer_head_dim: int = 128
    indexer_top_k: int = 2048

    # --- Gated DeltaNet layers (linear attention) ---
    ssm_conv_kernel: int = 4
    ssm_head_dim: int = 128                   # "state_size" in the file
    ssm_qk_heads: int = 16                    # "group_count" in the file
    ssm_v_heads: int = 32                     # "time_step_rank" in the file
    ssm_inner_size: int = 4096                # = ssm_v_heads * ssm_head_dim

    # --- mixture of experts ---
    n_experts: int = 256
    n_experts_used: int = 8
    expert_ffn_size: int = 512
    shared_expert_ffn_size: int = 512

    # --- hyper-connections (4 parallel residual streams) ---
    hc_count: int = 4
    hc_low_rank: int = 256

    # --- n-gram "engram" embedding (per-layer input, used at layer index 1) ---
    ple_layers: tuple[int, ...] = (1,)
    ple_dim: int = 128
    ple_ngram_size: int = 3
    ple_heads_per_ngram: int = 8
    ple_conv_kernel: int = 4
    ple_eos_token_id: int = 248_044
    ple_image_token_id: int = 248_056
    ple_layer_multipliers: tuple[int, ...] = (23703573157769, 20109073645365, 8052911324071)
    ple_head_offsets: tuple[int, ...] = (
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747)
    ple_head_vocab_sizes: tuple[int, ...] = (
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339)

    # --- tokenizer ids ---
    eos_token_id: int = 248_046               # <|im_end|>
    pad_token_id: int = 248_044               # <|endoftext|>


CONFIG = Qwen4Config()

# Where each field lives in the GGUF metadata. "A." stands for "qwen4exp.".
# "#tokenizer.ggml.tokens" means "the number of items in that array".
_KEYS = {
    "architecture": "general.architecture",
    "n_layers": "A.block_count",
    "hidden_size": "A.embedding_length",
    "vocab_size": "#tokenizer.ggml.tokens",
    "context_length": "A.context_length",
    "rms_norm_eps": "A.attention.layer_norm_rms_epsilon",
    "recurrent_layers": "A.attention.recurrent_layers",
    "full_attention_interval": "A.full_attention_interval",
    "n_heads": "A.attention.head_count",
    "n_kv_heads": "A.attention.head_count_kv",
    "head_dim": "A.attention.key_length",
    "value_dim": "A.attention.value_length",
    "rope_dims": "A.rope.dimension_count",
    "rope_theta": "A.rope.freq_base",
    "rope_sections": "A.rope.dimension_sections",
    "compress_ratios": "A.attention.compress_ratios",
    "indexer_heads": "A.attention.indexer.head_count",
    "indexer_head_dim": "A.attention.indexer.key_length",
    "indexer_top_k": "A.attention.indexer.top_k",
    "ssm_conv_kernel": "A.ssm.conv_kernel",
    "ssm_head_dim": "A.ssm.state_size",
    "ssm_qk_heads": "A.ssm.group_count",
    "ssm_v_heads": "A.ssm.time_step_rank",
    "ssm_inner_size": "A.ssm.inner_size",
    "n_experts": "A.expert_count",
    "n_experts_used": "A.expert_used_count",
    "expert_ffn_size": "A.expert_feed_forward_length",
    "shared_expert_ffn_size": "A.expert_shared_feed_forward_length",
    "hc_count": "A.hyper_connection.count",
    "hc_low_rank": "A.hyper_connection.low_rank",
    "ple_layers": "A.ple.layers",
    "ple_dim": "A.embedding_length_per_layer_input",
    "ple_ngram_size": "A.ple.ngram_size",
    "ple_heads_per_ngram": "A.ple.heads_per_ngram",
    "ple_conv_kernel": "A.ple.conv_kernel",
    "ple_eos_token_id": "A.ple.eos_token_id",
    "ple_image_token_id": "A.ple.image_token_id",
    "ple_layer_multipliers": "A.ple.layer_multipliers",
    "ple_head_offsets": "A.ple.head_offsets",
    "ple_head_vocab_sizes": "A.ple.head_vocab_sizes",
    "eos_token_id": "tokenizer.ggml.eos_token_id",
    "pad_token_id": "tokenizer.ggml.padding_token_id",
}


def _as_f32(x: float) -> float:
    """Round a Python float to float32, the precision the file stores."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def check_metadata(metadata: dict, config: Qwen4Config = CONFIG) -> None:
    """Raise ValueError listing every field where `config` and the file disagree.

    `metadata` is the dict from `qwen4.gguf`: scalars as Python values, short arrays
    as lists, long arrays (the vocab) as `SkippedArray` objects with a `count`.
    """
    problems = []
    for f in fields(config):
        key = _KEYS[f.name].replace("A.", config.architecture + ".", 1)
        want = getattr(config, f.name)
        if key.startswith("#"):                      # length of a (skipped) array
            item = metadata.get(key[1:])
            got = None if item is None else getattr(item, "count", None)
            if got is None and isinstance(item, list):
                got = len(item)
        else:
            got = metadata.get(key)
        if isinstance(want, tuple) and isinstance(got, list):
            got = tuple(got)
        if isinstance(want, float) and isinstance(got, float):
            want = _as_f32(want)
        if got != want:
            problems.append(f"{f.name}: config has {want!r}, file {key} has {got!r}")
    if problems:
        raise ValueError("checkpoint does not match the hard-coded config:\n  " + "\n  ".join(problems))
