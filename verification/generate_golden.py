"""Generate the offline bit-exactness golden dataset (`verification/golden.npz`).

Runs strictly against the pure NumPy reference path (with native kernels disabled)
to record exact float32 bit patterns and token ids across:
  1. All GGUF dequantizers (F32, F16, BF16, Q8_0, IQ4_NL, Q4_K) + take_rows
  2. Individual Qwen4 components:
       - rms_norm (plain, grouped, zero-row) & rms_norm_gated (sigmoid)
       - route (with exact tie-breaking)
       - deltanet (T=70 across 64-token chunk boundary + 3 decode steps)
       - attention (QSA prefill T=20 > indexer_top_k=8 + 4 decode steps)
       - ple (Engram n-gram hashing across EOS=500 + IQ4_NL rows + dilated conv)
  3. End-to-end 4-layer miniature Qwen4 model (DeltaNet, DeltaNet+PLE, DeltaNet, QSA)
     backed by genuine GGUF quantized byte formats (Q4_K routed experts, Q8_0 dense/
     embed/head, IQ4_NL engram), recording prefill + 4 greedy decode steps.

To keep `verification/golden.npz` compact (< 2 MB, ~450 KB), the mini-model's
quantized tensors are deterministically reconstructed from `MINI_SEED` and
integrity-checked against per-tensor SHA-256 digests saved in `golden.npz`.

Run from repo root:
    python3 verification/generate_golden.py
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from qwen4 import attention as A
from qwen4 import deltanet as D
from qwen4 import dequant as DQ
from qwen4 import generate as G
from qwen4 import layers as L
from qwen4 import model as M
from qwen4 import ple as P
from qwen4.config import CONFIG, Qwen4Config

OUT_PATH = Path(__file__).resolve().parent / "golden.npz"
MAIN_SEED = 20261219
MINI_SEED = 20261220


# ------------------------------------------------------------------ quant packers
def pack_q8_0(rng: np.random.Generator, n_rows: int, cols: int, scale: float = 0.04) -> np.ndarray:
    """Create valid deterministic Q8_0 raw uint8 bytes for shape (n_rows, cols)."""
    assert cols % 32 == 0
    n_blocks = n_rows * (cols // 32)
    b = np.empty(n_blocks, dtype=DQ.BLOCK_DTYPES["Q8_0"])
    b["d"] = (rng.uniform(0.2, 1.0, size=n_blocks) * scale).astype(np.float16)
    b["qs"] = rng.integers(-127, 128, size=(n_blocks, 32), dtype=np.int8)
    return b.view(np.uint8).copy()


def pack_iq4_nl(rng: np.random.Generator, n_rows: int, cols: int, scale: float = 0.01) -> np.ndarray:
    """Create valid deterministic IQ4_NL raw uint8 bytes for shape (n_rows, cols)."""
    assert cols % 32 == 0
    n_blocks = n_rows * (cols // 32)
    b = np.empty(n_blocks, dtype=DQ.BLOCK_DTYPES["IQ4_NL"])
    b["d"] = (rng.uniform(0.2, 1.0, size=n_blocks) * scale).astype(np.float16)
    b["qs"] = rng.integers(0, 256, size=(n_blocks, 16), dtype=np.uint8)
    return b.view(np.uint8).copy()


def pack_q4_k(rng: np.random.Generator, n_matrices: int, n_rows: int, cols: int,
              scale: float = 0.008) -> np.ndarray:
    """Create valid deterministic Q4_K raw uint8 bytes for (n_matrices, n_rows, cols).

    Uses centered scales/mins so dequantized weights are roughly zero-mean and realistic.
    """
    assert cols % 256 == 0
    n_blocks = n_matrices * n_rows * (cols // 256)
    b = np.empty(n_blocks, dtype=DQ.BLOCK_DTYPES["Q4_K"])
    b["d"] = (rng.uniform(0.3, 1.0, size=n_blocks) * scale).astype(np.float16)
    # dmin ~ 7.5 * d so mean(q) * d - dmin ~ 0 (zero-mean realistic weights)
    b["dmin"] = (b["d"].astype(np.float32) * rng.uniform(6.0, 9.0, size=n_blocks)).astype(np.float16)
    sc = rng.integers(1, 16, size=(n_blocks, 8), dtype=np.uint8)
    mn = rng.integers(1, 16, size=(n_blocks, 8), dtype=np.uint8)
    s = np.zeros((n_blocks, 12), dtype=np.uint8)
    s[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] >> 4) << 6)
    s[:, 4:8] = mn[:, 0:4] | ((mn[:, 4:8] >> 4) << 6)
    s[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    b["scales"] = s
    b["qs"] = rng.integers(0, 256, size=(n_blocks, 128), dtype=np.uint8)
    return b.view(np.uint8).copy()


def mini_config() -> Qwen4Config:
    """4-layer mini Qwen4 config preserving exact ratios (3x DeltaNet + 1x QSA, PLE@1, 4x HC)."""
    return dataclasses.replace(
        CONFIG,
        n_layers=4,
        hidden_size=256,
        vocab_size=512,
        recurrent_layers=(True, True, True, False),
        compress_ratios=(0, 0, 0, 4),
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        value_dim=64,
        rope_dims=16,
        rope_sections=(3, 3, 2, 0),
        indexer_heads=2,
        indexer_head_dim=32,
        indexer_top_k=8,
        ssm_conv_kernel=4,
        ssm_head_dim=32,
        ssm_qk_heads=4,
        ssm_v_heads=8,
        ssm_inner_size=256,
        n_experts=8,
        n_experts_used=2,
        expert_ffn_size=256,
        shared_expert_ffn_size=256,
        hc_count=4,
        hc_low_rank=32,
        ple_layers=(1,),
        ple_dim=32,
        ple_ngram_size=3,
        ple_heads_per_ngram=4,
        ple_conv_kernel=4,
        ple_eos_token_id=500,
        ple_head_offsets=(0, 64, 128, 192, 256, 320, 384, 448),
        ple_head_vocab_sizes=(64, 64, 64, 64, 64, 64, 64, 64),
        eos_token_id=501,
        pad_token_id=500,
    )


class QuantizedArchiveWeights:
    """In-memory weight store backed by raw GGUF-format arrays (mirrors WeightStore API)."""

    def __init__(self, tensors: dict[str, tuple[np.ndarray, str, tuple[int, ...]]]):
        self.tensors = tensors  # name -> (raw_uint8_or_f32, type_name, gguf_dims)
        self._dequant_cache: dict[str, np.ndarray] = {}

    def get(self, name: str) -> np.ndarray:
        cached = self._dequant_cache.get(name)
        if cached is not None:
            return cached
        raw, tname, dims = self.tensors[name]
        w = raw.astype(np.float32, copy=False) if tname == "F32" else DQ.dequantize(raw, tname, dims)
        self._dequant_cache[name] = w
        return w

    def rows(self, name: str, ids) -> np.ndarray:
        raw, tname, dims = self.tensors[name]
        return DQ.take_rows(raw, tname, dims, ids)

    def expert(self, name: str, e: int) -> np.ndarray:
        raw, tname, dims = self.tensors[name]
        cols, n_rows, _ = dims
        nb = DQ.row_nbytes(tname, cols) * n_rows
        return DQ.dequantize(raw[e * nb:(e + 1) * nb], tname, (cols, n_rows))

    def expert_raw(self, name: str, e: int):
        raw, tname, dims = self.tensors[name]
        cols, n_rows, _ = dims
        nb = DQ.row_nbytes(tname, cols) * n_rows
        return memoryview(raw[e * nb:(e + 1) * nb]), tname, (n_rows, cols)


def build_mini_model_tensors(
    cfg: Qwen4Config | None = None,
    seed: int = MINI_SEED,
) -> dict[str, tuple[np.ndarray, str, tuple[int, ...]]]:
    """Deterministically build the complete set of quantized GGUF tensors for `mini_config()`."""
    if cfg is None:
        cfg = mini_config()
    rng = np.random.default_rng(seed)
    H = cfg.hidden_size
    HC = cfg.hc_count
    HC_W = H * HC
    t: dict[str, tuple[np.ndarray, str, tuple[int, ...]]] = {}

    def add_f32(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        t[name] = (a, "F32", tuple(a.shape[::-1]))

    def add_q8(name: str, out_dim: int, in_dim: int, scale: float = 0.02):
        raw = pack_q8_0(rng, out_dim, in_dim, scale=scale)
        t[name] = (raw, "Q8_0", (in_dim, out_dim))

    def add_q4k_exps(name: str, n_exp: int, out_dim: int, in_dim: int, scale: float = 0.008):
        raw = pack_q4_k(rng, n_exp, out_dim, in_dim, scale=scale)
        t[name] = (raw, "Q4_K", (in_dim, out_dim, n_exp))

    # Embeddings & output head (Q8_0)
    add_q8(M.TOKEN_EMBD, cfg.vocab_size, H, scale=0.05)
    add_q8(M.OUTPUT, cfg.vocab_size, H, scale=0.03)

    # Engram table (IQ4_NL): 512 rows of ple_dim=32
    engram_rows = sum(cfg.ple_head_vocab_sizes)
    t[P.TABLE] = (
        pack_iq4_nl(rng, engram_rows, cfg.ple_dim, scale=0.01),
        "IQ4_NL",
        (cfg.ple_dim, engram_rows),
    )

    # Final HC mixer
    add_f32("output_hc_norm.weight", 1.0 + rng.normal(0, 0.1, HC_W))
    add_q8("output_hc_down.weight", cfg.hc_low_rank, HC_W, scale=0.02)
    add_q8("output_hc_up.weight", HC_W, cfg.hc_low_rank, scale=0.02)

    for i in range(cfg.n_layers):
        p = f"blk.{i}."
        # PLE at layer 1
        if i in cfg.ple_layers:
            ple_in = cfg.ple_dim * cfg.ple_heads_per_ngram * (cfg.ple_ngram_size - 1)
            add_q8(p + "ple_key.weight", HC_W, ple_in, scale=0.02)
            add_q8(p + "ple_value.weight", H, ple_in, scale=0.02)
            add_f32(p + "ple_norm_key.weight", 1.0 + rng.normal(0, 0.1, HC_W))
            add_f32(p + "ple_norm_query.weight", 1.0 + rng.normal(0, 0.1, HC_W))
            add_f32(p + "ple_norm_conv.weight", 1.0 + rng.normal(0, 0.1, HC_W))
            add_f32(p + "ple_conv1d.weight", rng.normal(0, 0.2, (HC_W, cfg.ple_conv_kernel)))

        # Hyper-connection mixers (attn + ffn)
        for sub in ("hc_attn", "hc_ffn"):
            add_f32(f"{p}{sub}_norm.weight", 1.0 + rng.normal(0, 0.1, HC_W))
            add_q8(f"{p}{sub}_down_inject.weight", cfg.hc_low_rank + HC, HC_W, scale=0.02)
            add_q8(f"{p}{sub}_up.weight", HC_W, cfg.hc_low_rank, scale=0.02)

        # Token mixer: DeltaNet or QSA
        if cfg.recurrent_layers[i]:
            kd = cfg.ssm_qk_heads * cfg.ssm_head_dim
            vd = cfg.ssm_inner_size
            add_q8(p + "attn_qkv_gate.weight", 2 * kd + 2 * vd, H, scale=0.02)
            add_f32(p + "ssm_beta_alpha.weight", rng.normal(0, 0.1, (2 * cfg.ssm_v_heads, H)))
            add_f32(p + "ssm_conv1d.weight", rng.normal(0, 0.2, (2 * kd + vd, cfg.ssm_conv_kernel)))
            add_f32(p + "ssm_a", -np.exp(rng.uniform(-2.0, -0.2, cfg.ssm_v_heads)))
            add_f32(p + "ssm_dt.bias", rng.normal(0, 0.2, cfg.ssm_v_heads))
            add_f32(p + "ssm_norm.weight", 1.0 + rng.normal(0, 0.1, cfg.ssm_head_dim))
            add_q8(p + "ssm_out.weight", H, vd, scale=0.02)
        else:
            q_out = 2 * cfg.n_heads * cfg.head_dim
            kv_out = cfg.n_kv_heads * cfg.head_dim
            idx_q = cfg.indexer_heads * cfg.indexer_head_dim
            idx_k = cfg.indexer_head_dim
            add_q8(p + "attn_q.weight", q_out, H, scale=0.02)
            add_q8(p + "attn_k.weight", kv_out, H, scale=0.02)
            add_q8(p + "attn_v.weight", kv_out, H, scale=0.02)
            add_q8(p + "attn_output.weight", H, cfg.n_heads * cfg.head_dim, scale=0.02)
            add_f32(p + "attn_q_norm.weight", 1.0 + rng.normal(0, 0.1, cfg.head_dim))
            add_f32(p + "attn_k_norm.weight", 1.0 + rng.normal(0, 0.1, cfg.head_dim))
            add_q8(p + "indexer.q_proj.weight", idx_q, H, scale=0.02)
            add_q8(p + "indexer.k_proj.weight", idx_k, H, scale=0.02)
            add_f32(p + "indexer.q_norm.weight", 1.0 + rng.normal(0, 0.1, cfg.indexer_head_dim))
            add_f32(p + "indexer.k_norm.weight", 1.0 + rng.normal(0, 0.1, cfg.indexer_head_dim))

        # MoE: shared expert (Q8_0) + router (F32) + routed experts (Q4_K)
        add_q8(p + "ffn_gate_shexp.weight", cfg.shared_expert_ffn_size, H, scale=0.02)
        add_q8(p + "ffn_up_shexp.weight", cfg.shared_expert_ffn_size, H, scale=0.02)
        add_q8(p + "ffn_down_shexp.weight", H, cfg.shared_expert_ffn_size, scale=0.02)
        add_f32(p + "ffn_gate_inp_shexp.weight", rng.normal(0, 0.1, H))
        add_f32(p + "ffn_gate_inp.weight", rng.normal(0, 0.1, (cfg.n_experts, H)))
        add_q4k_exps(p + "ffn_gate_exps.weight", cfg.n_experts, cfg.expert_ffn_size, H)
        add_q4k_exps(p + "ffn_up_exps.weight", cfg.n_experts, cfg.expert_ffn_size, H)
        add_q4k_exps(p + "ffn_down_exps.weight", cfg.n_experts, H, cfg.expert_ffn_size)

    return t


def _tensor_sha256(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    return hashlib.sha256(memoryview(c).cast("B")).hexdigest()


def load_mini_model(golden_path: Path | str = OUT_PATH) -> tuple[Qwen4Config, QuantizedArchiveWeights]:
    """Reconstruct the quantized 4-layer mini-model and verify every tensor against `golden.npz`."""
    cfg = mini_config()
    with np.load(golden_path, allow_pickle=False) as g:
        seed = int(g["mini_seed"])
        expected_names = list(g["mini_tensor_names"])
        expected_hashes = list(g["mini_tensor_sha256"])

    tensors = build_mini_model_tensors(cfg, seed=seed)
    got_names = sorted(tensors.keys())
    if got_names != expected_names:
        raise ValueError("mini-model tensor names mismatch golden manifest")
    for name, want_hash in zip(expected_names, expected_hashes):
        got_hash = _tensor_sha256(tensors[name][0])
        if got_hash != want_hash:
            raise ValueError(
                f"mini-model tensor {name!r} SHA-256 mismatch: got {got_hash}, expected {want_hash}"
            )
    return cfg, QuantizedArchiveWeights(tensors)


def generate(out_path: Path = OUT_PATH) -> Path:
    """Generate `golden.npz` using strictly the pure NumPy reference path."""
    prev_disable = os.environ.get("QWEN4_DISABLE_KERNELS")
    os.environ["QWEN4_DISABLE_KERNELS"] = "1"
    try:
        rng = np.random.default_rng(MAIN_SEED)
        data: dict[str, np.ndarray] = {}

        # ------------------------------------------------------------------ 1. Dequantizers
        f32_in = rng.standard_normal((8, 64)).astype(np.float32)
        f32_in[0] = 0.0
        f16_raw = rng.standard_normal((8, 64)).astype(np.float16).view(np.uint8)
        bf16_raw = (
            (rng.standard_normal((8, 64)).astype(np.float32).view(np.uint32) >> 16)
            .astype(np.uint16)
            .view(np.uint8)
        )
        q8_raw = pack_q8_0(rng, 16, 256, scale=0.05)
        iq4_raw = pack_iq4_nl(rng, 16, 128, scale=0.02)
        q4k_raw = pack_q4_k(rng, 1, 8, 512, scale=0.01)

        data["dq_f32_in"] = f32_in
        data["dq_f32_out"] = DQ.dequantize(f32_in.tobytes(), "F32", (64, 8))
        data["dq_f16_raw"] = f16_raw
        data["dq_f16_out"] = DQ.dequantize(f16_raw, "F16", (64, 8))
        data["dq_bf16_raw"] = bf16_raw
        data["dq_bf16_out"] = DQ.dequantize(bf16_raw, "BF16", (64, 8))
        data["dq_q8_raw"] = q8_raw
        data["dq_q8_out"] = DQ.dequantize(q8_raw, "Q8_0", (256, 16))
        data["dq_iq4_raw"] = iq4_raw
        data["dq_iq4_out"] = DQ.dequantize(iq4_raw, "IQ4_NL", (128, 16))
        data["dq_q4k_raw"] = q4k_raw
        data["dq_q4k_out"] = DQ.dequantize(q4k_raw, "Q4_K", (512, 8))

        # take_rows goldens (IQ4_NL + Q8_0, with duplicates & out-of-order ids)
        row_ids = np.array([[15, 0, 7, 7], [3, 12, 0, 9]], dtype=np.int64)
        data["dq_take_ids"] = row_ids
        data["dq_take_iq4_out"] = DQ.take_rows(iq4_raw, "IQ4_NL", (128, 16), row_ids)
        data["dq_take_q8_out"] = DQ.take_rows(q8_raw, "Q8_0", (256, 16), row_ids)

        # ------------------------------------------------------------------ 2. Norms & Router
        norm_x = rng.standard_normal((4, 1024)).astype(np.float32)
        norm_x[0] = 0.0
        norm_x[1, :256] = 1.0
        norm_x[1, 256:] = 0.0
        norm_w = (1.0 + rng.normal(0, 0.2, 1024)).astype(np.float32)
        norm_g = (rng.standard_normal((4, 1024)) * 3.0).astype(np.float32)
        data["norm_x"] = norm_x
        data["norm_w"] = norm_w
        data["norm_g"] = norm_g
        data["norm_plain_out"] = L.rms_norm(norm_x, norm_w, CONFIG.rms_norm_eps)
        data["norm_grouped_out"] = L.rms_norm(norm_x, norm_w, CONFIG.rms_norm_eps, group_size=256)
        data["norm_gated_out"] = L.rms_norm_gated(norm_x, norm_w, norm_g, CONFIG.rms_norm_eps)

        # Exact router tie-breaking case (experts 2, 5, 11 tie identically)
        route_x = np.ones((2, 64), dtype=np.float32)
        route_w = rng.normal(0, 0.1, (16, 64)).astype(np.float32)
        route_w[5] = route_w[2]
        route_w[11] = route_w[2]
        r_idx, r_w = L.route(route_x, route_w, top_k=4, norm_topk=True)
        data["route_x"] = route_x
        data["route_w"] = route_w
        data["route_idx"] = r_idx
        data["route_weights"] = r_w

        # ------------------------------------------------------------------ 3. Mini 4-layer model
        cfg = mini_config()
        tensors = build_mini_model_tensors(cfg, seed=MINI_SEED)
        store = QuantizedArchiveWeights(tensors)

        # Save deterministic seed + SHA-256 manifest of every mini-model weight tensor
        names = sorted(tensors.keys())
        data["mini_seed"] = np.array(MINI_SEED, dtype=np.int64)
        data["mini_tensor_names"] = np.array(names)
        data["mini_tensor_types"] = np.array([tensors[n][1] for n in names])
        data["mini_tensor_sha256"] = np.array([_tensor_sha256(tensors[n][0]) for n in names])

        # 3a. DeltaNet 70-token chunk-boundary test (T=70 > 64 + 3 decode steps)
        dn_prompt = (rng.standard_normal((70, cfg.hidden_size)) * 0.5).astype(np.float32)
        dn_dec = (rng.standard_normal((3, 1, cfg.hidden_size)) * 0.5).astype(np.float32)
        dn_y0, dn_state = D.deltanet(dn_prompt, 0, store, None, cfg)
        dn_ys = [dn_y0]
        for s in range(3):
            ys, dn_state = D.deltanet(dn_dec[s], 0, store, dn_state, cfg)
            dn_ys.append(ys)
        data["dn_prompt"] = dn_prompt
        data["dn_dec"] = dn_dec
        data["dn_out_prefill"] = dn_ys[0]
        data["dn_out_dec"] = np.concatenate(dn_ys[1:], axis=0)
        data["dn_state_conv"] = dn_state.conv
        data["dn_state_ssm"] = dn_state.ssm

        # 3b. QSA sparse-attention test (T=20 > indexer_top_k=8, + 4 decode steps)
        qsa_prompt = (rng.standard_normal((20, cfg.hidden_size)) * 0.5).astype(np.float32)
        qsa_dec = (rng.standard_normal((4, 1, cfg.hidden_size)) * 0.5).astype(np.float32)
        qsa_y0, qsa_cache = A.attention(qsa_prompt, 3, store, None, np.arange(20), cfg)
        qsa_ys = [qsa_y0]
        for s in range(4):
            ys, qsa_cache = A.attention(qsa_dec[s], 3, store, qsa_cache, np.array([20 + s]), cfg)
            qsa_ys.append(ys)
        data["qsa_prompt"] = qsa_prompt
        data["qsa_dec"] = qsa_dec
        data["qsa_out_prefill"] = qsa_ys[0]
        data["qsa_out_dec"] = np.concatenate(qsa_ys[1:], axis=0)
        data["qsa_cache_k"] = qsa_cache.k
        data["qsa_cache_v"] = qsa_cache.v
        data["qsa_cache_idx_groups"] = qsa_cache.idx_groups
        data["qsa_cache_idx_tail"] = qsa_cache.idx_tail

        # 3c. Full 4-layer forward() + 4 greedy decode steps (includes mid-prompt EOS=500 for PLE)
        prompt_ids = np.array([12, 47, 103, 500, 8, 255, 19, 311, 77, 42, 99, 5], dtype=np.int64)
        logits_prefill, cache = M.forward(prompt_ids, store, None, cfg=cfg, logits="all")
        dec_ids = []
        dec_logits = []
        cur_logits = logits_prefill[-1]
        for _ in range(4):
            nxt = G.sample(cur_logits, temperature=0.0)
            dec_ids.append(nxt)
            lg, cache = M.forward([nxt], store, cache, cfg=cfg, logits="last")
            dec_logits.append(lg[0])
            cur_logits = lg[0]

        data["model_prompt_ids"] = prompt_ids
        data["model_logits_prefill"] = logits_prefill
        data["model_dec_ids"] = np.array(dec_ids, dtype=np.int64)
        data["model_dec_logits"] = np.stack(dec_logits, axis=0)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **data)
        print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(data)} arrays)")
        return out_path
    finally:
        if prev_disable is None:
            os.environ.pop("QWEN4_DISABLE_KERNELS", None)
        else:
            os.environ["QWEN4_DISABLE_KERNELS"] = prev_disable


if __name__ == "__main__":
    generate()
