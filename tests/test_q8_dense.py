"""Tests for fused multi-ISA Q8_0 kernels, quantized-dense WeightStore, and layer wiring."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from qwen4 import attention as attn_mod
from qwen4 import deltanet as dn_mod
from qwen4 import dequant, kernels, layers, model as model_mod, ple as ple_mod
from qwen4.config import CONFIG
from qwen4.gguf import TensorInfo
from qwen4.weights import OUTPUT, TOKEN_EMBD, OnDemandWeights, WeightStore


def make_q8_0_bytes(rows: int, cols: int, seed: int = 0,
                    d_scale: float = 0.02, include_minus128: bool = False) -> np.ndarray:
    """Create valid random Q8_0 raw bytes for a (rows, cols) weight matrix."""
    assert cols % 32 == 0
    rng = np.random.default_rng(seed)
    n_blocks = rows * (cols // 32)
    raw = np.empty((n_blocks, 34), dtype=np.uint8)
    d = (rng.uniform(0.25, 1.0, n_blocks) * d_scale).astype(np.float16)
    raw[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    qs = rng.integers(-128, 128, (n_blocks, 32), dtype=np.int8)
    if include_minus128:
        qs[:, :8] = -128
    raw[:, 2:34] = qs.view(np.uint8)
    return raw.reshape(-1)


def make_q4_k_bytes(rows: int, cols: int, seed: int = 0,
                    d_scale: float = 0.0004, dmin_scale: float = 0.003) -> np.ndarray:
    """Create valid random Q4_K raw bytes for a (rows, cols) weight matrix."""
    assert cols % 256 == 0
    rng = np.random.default_rng(seed)
    n_blocks = rows * (cols // 256)
    raw = np.empty((n_blocks, 144), dtype=np.uint8)
    d = (rng.uniform(0.25, 1.0, n_blocks) * d_scale).astype(np.float16)
    dmin = (rng.uniform(0.25, 1.0, n_blocks) * dmin_scale).astype(np.float16)
    raw[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    raw[:, 2:4] = dmin.view(np.uint8).reshape(-1, 2)
    raw[:, 4:16] = rng.integers(0, 256, (n_blocks, 12), dtype=np.uint8)
    raw[:, 16:144] = rng.integers(0, 256, (n_blocks, 128), dtype=np.uint8)
    return raw.reshape(-1)


def make_bf16_bytes(shape: tuple[int, ...], seed: int = 0, scale: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f32 = (rng.standard_normal(shape) * scale).astype(np.float32)
    u16 = (f32.view(np.uint32) >> 16).astype("<u2")
    return u16.view(np.uint8).reshape(-1)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(np.dot(a64, b64) / (na * nb))


def rel_l2_err(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a64 - b64) / max(float(np.linalg.norm(b64)), 1e-30))


@pytest.fixture(autouse=True)
def _restore_isa(monkeypatch):
    monkeypatch.delenv("QWEN4_DISABLE_KERNELS", raising=False)
    yield
    if kernels.is_available():
        kernels.set_isa("auto")


# ----------------------------------------------------------------------------
# 1. Q8_0 kernel unit tests (exactness, accuracy, ISA parity, edge cases)
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("M,K,T", [
    (19, 32, 1),    # single block (odd nb=1), non-mul-4 M
    (19, 96, 5),    # odd nb=3, T > 4
    (33, 256, 67),  # T > 64 tile boundary
])
def test_q8_0_exact_integer_activations(M, K, T):
    """Integer-valued activations in [-127, 127] * c quantize losslessly in Q8_0,
    including when weights contain -128."""
    rng = np.random.default_rng(42 + M + K + T)
    w_raw = make_q8_0_bytes(M, K, seed=7 + K, include_minus128=True)
    w_f32 = dequant.dequantize(w_raw, "Q8_0", (K, M))

    q_int = rng.integers(-127, 128, (T, K // 32, 32), dtype=np.int32)
    q_int[:, :, 0] = 127  # guarantees amax == 127 * scale per 32-element block
    scales = rng.choice([0.125, 0.25, 0.5, 1.0, 2.0, 4.0], size=(1, K // 32, 1)).astype(np.float32)
    x = (q_int.astype(np.float32) * scales).reshape(T, K)

    ref = x @ w_f32.T

    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.q8_0_matmul(x, w_raw, M, K)
        assert got.shape == (T, M) and got.dtype == np.float32
        assert rel_l2_err(got, ref) < 1e-5, f"ISA={isa}: rel_l2={rel_l2_err(got, ref)}"


def test_q8_0_minus128_saturation_boundary():
    """Explicitly test w=-128 paired with x=-127 and x=+127 on every element of a block.
    Catches signed*signed wraparound or vpmaddubsw 16-bit saturation bugs."""
    M, K = 5, 64
    raw = np.empty((M * (K // 32), 34), dtype=np.uint8)
    raw[:, 0:2] = np.array([1.0], dtype=np.float16).view(np.uint8)
    raw[:, 2:34] = np.array([-128], dtype=np.int8).view(np.uint8)
    w_raw = raw.reshape(-1)
    w_f32 = dequant.dequantize(w_raw, "Q8_0", (K, M))

    for sign in (-1.0, 1.0):
        x = np.full((5, K), sign * 127.0, dtype=np.float32)
        ref = x @ w_f32.T  # each entry = +- 64 * 128 * 127 = +- 1,040,384
        for isa in kernels.available_isas():
            kernels.set_isa(isa)
            got1 = kernels.q8_0_matmul(x[:1], w_raw, M, K)
            got5 = kernels.q8_0_matmul(x, w_raw, M, K)
            assert np.allclose(got1, ref[:1], rtol=1e-6, atol=0), f"ISA={isa} T=1 sign={sign}"
            assert np.allclose(got5, ref, rtol=1e-6, atol=0), f"ISA={isa} T=5 sign={sign}"


@pytest.mark.parametrize("T", [1, 4, 17])
@pytest.mark.parametrize("M,K", [
    (17, 128),
    (256, 256),
    (512, 512),
    (512, 2048),
    (2048, 4096),
    (260, 8192),
])
def test_q8_0_matmul_accuracy_and_isa_parity(T, M, K):
    """Compare every available ISA against NumPy reference and against scalar on Qwen4 shapes."""
    rng = np.random.default_rng(100 + T + M + K)
    w_raw = make_q8_0_bytes(M, K, seed=M + K, d_scale=0.01)
    w_f32 = dequant.dequantize(w_raw, "Q8_0", (K, M))
    x = rng.standard_normal((T, K)).astype(np.float32)
    ref = x @ w_f32.T

    outputs = {}
    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.q8_0_matmul(x, w_raw, M, K)
        assert got.shape == (T, M) and got.dtype == np.float32
        rerr = rel_l2_err(got, ref)
        csim = cosine_sim(got, ref)
        assert rerr < 1e-2, f"ISA={isa} T={T} ({M},{K}): rel_l2={rerr}"
        assert csim > 0.9999, f"ISA={isa} T={T} ({M},{K}): cos={csim}"
        outputs[isa] = got

    scalar_out = outputs["scalar"]
    for isa, out in outputs.items():
        if isa != "scalar":
            assert rel_l2_err(out, scalar_out) < 1e-5, f"ISA={isa} diverged from scalar"


def test_q8_0_large_m_lm_head_style():
    """Large-M decode projection (lm_head-style: M=16384, K=2048, T=1)."""
    M, K = 16384, 2048
    rng = np.random.default_rng(999)
    w_raw = make_q8_0_bytes(M, K, seed=999, d_scale=0.005)
    w_f32 = dequant.dequantize(w_raw, "Q8_0", (K, M))
    x = rng.standard_normal((1, K)).astype(np.float32)
    ref = x @ w_f32.T

    outputs = {}
    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.q8_0_matmul(x, w_raw, M, K)
        assert got.shape == (1, M)
        assert rel_l2_err(got, ref) < 1e-2
        assert cosine_sim(got, ref) > 0.9999
        outputs[isa] = got

    for isa, out in outputs.items():
        if isa != "scalar":
            assert rel_l2_err(out, outputs["scalar"]) < 1e-5


def test_q8_0_edge_cases():
    """Zeros, mixed zero+negative blocks, tiny/large scales, 1-D input, memoryview."""
    M, K = 33, 96  # odd nb=3, non-mul-4 M
    w_raw = make_q8_0_bytes(M, K, seed=99, include_minus128=True)
    w_f32 = dequant.dequantize(w_raw, "Q8_0", (K, M))

    # 1. All-zero activations -> exact zeros
    x_zero = np.zeros((5, K), dtype=np.float32)
    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got1 = kernels.q8_0_matmul(x_zero[:1], memoryview(w_raw), M, K)
        got5 = kernels.q8_0_matmul(x_zero, memoryview(w_raw), M, K)
        assert np.array_equal(got1, np.zeros((1, M), dtype=np.float32))
        assert np.array_equal(got5, np.zeros((5, M), dtype=np.float32))

    # 2. Mixed zero block + negative-only blocks
    rng = np.random.default_rng(123)
    x_neg = np.zeros((5, K), dtype=np.float32)
    x_neg[:, 32:] = -np.abs(rng.standard_normal((5, K - 32)).astype(np.float32)) - 0.1
    ref_neg = x_neg @ w_f32.T
    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.q8_0_matmul(x_neg, w_raw, M, K)
        assert rel_l2_err(got, ref_neg) < 1e-2
        assert cosine_sim(got, ref_neg) > 0.9999

    # 3. Tiny & large scales + 1-D input
    for scale in (1e-4, 1e2):
        w_sc = make_q8_0_bytes(M, K, seed=5, d_scale=scale)
        w_sc_f32 = dequant.dequantize(w_sc, "Q8_0", (K, M))
        x_1d = (rng.standard_normal(K) * scale).astype(np.float32)
        ref_1d = x_1d @ w_sc_f32.T
        for isa in kernels.available_isas():
            kernels.set_isa(isa)
            got_1d = kernels.q8_0_matmul(x_1d, w_sc, M, K)
            assert got_1d.shape == (M,)
            assert rel_l2_err(got_1d, ref_1d) < 1e-2
            assert cosine_sim(got_1d, ref_1d) > 0.9999


@pytest.mark.parametrize("T", [1, 4, 17])
@pytest.mark.parametrize("hidden,inter", [(96, 32), (2048, 512)])
def test_swiglu_q8_0_accuracy_and_isa_parity(T, hidden, inter):
    """Fused Q8_0 SwiGLU on both odd-block small shapes and full Qwen4 shared-expert shapes."""
    rng = np.random.default_rng(2026 + T + hidden)

    g_raw = make_q8_0_bytes(inter, hidden, seed=1, d_scale=0.005)
    u_raw = make_q8_0_bytes(inter, hidden, seed=2, d_scale=0.005)
    d_raw = make_q8_0_bytes(hidden, inter, seed=3, d_scale=0.005)

    g_f32 = dequant.dequantize(g_raw, "Q8_0", (hidden, inter))
    u_f32 = dequant.dequantize(u_raw, "Q8_0", (hidden, inter))
    d_f32 = dequant.dequantize(d_raw, "Q8_0", (inter, hidden))

    x = rng.standard_normal((T, hidden)).astype(np.float32)
    ref = layers.swiglu(x, g_f32, u_f32, d_f32)

    outputs = {}
    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.swiglu_q8_0(x, g_raw, u_raw, d_raw, inter, hidden)
        assert got.shape == (T, hidden) and got.dtype == np.float32
        rerr = rel_l2_err(got, ref)
        csim = cosine_sim(got, ref)
        assert rerr < 1.5e-2, f"ISA={isa} T={T} ({hidden},{inter}): rel_l2={rerr}"
        assert csim > 0.9998, f"ISA={isa} T={T} ({hidden},{inter}): cos={csim}"
        outputs[isa] = got

    for isa, out in outputs.items():
        if isa != "scalar":
            assert rel_l2_err(out, outputs["scalar"]) < 1e-5

    # Also check 1-D input
    if T == 1:
        got_1d = kernels.swiglu_q8_0(x[0], g_raw, u_raw, d_raw, inter, hidden)
        assert got_1d.shape == (hidden,)
        assert np.allclose(got_1d, outputs[kernels.active_isa()][0], rtol=1e-6, atol=1e-6)


def test_q8_0_validation_errors():
    w = make_q8_0_bytes(4, 32, seed=0)
    x = np.zeros((1, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="multiple of 32"):
        kernels.q8_0_matmul(np.zeros((1, 24), np.float32), w, 4, 24)
    with pytest.raises(ValueError, match="expected"):
        kernels.q8_0_matmul(x, w[:-1], 4, 32)
    with pytest.raises(ValueError, match="1-D or 2-D"):
        kernels.q8_0_matmul(np.zeros((1, 1, 32), np.float32), w, 4, 32)
    with pytest.raises(ValueError, match="multiple of 32"):
        kernels.swiglu_q8_0(x, w, w, w, 24, 32)


# ----------------------------------------------------------------------------
# 2. Fake file-backed & in-memory GGUFModel helpers for WeightStore + layers
# ----------------------------------------------------------------------------

class _FileBackedGGUFModel:
    """Minimal GGUFModel backed by a real temporary file so WeightStore._read_bytes works."""

    def __init__(self, path: Path, tensors_data: dict[str, tuple[np.ndarray, str, tuple[int, ...]]]):
        self.tensors: dict[str, TensorInfo] = {}
        self._buf = bytearray()
        for name, (arr, tname, dims) in tensors_data.items():
            b = memoryview(np.ascontiguousarray(arr)).cast("B")
            offset = len(self._buf)
            self._buf.extend(b)
            self.tensors[name] = TensorInfo(name, tname, dims, str(path), offset, len(b))
        path.write_bytes(self._buf)
        self._mv = memoryview(bytes(self._buf))

    def raw(self, name: str) -> memoryview:
        t = self.tensors[name]
        return self._mv[t.offset:t.offset + t.nbytes]


def test_weight_store_quantized_dense_policy(tmp_path, monkeypatch):
    """WeightStore keeps 2-D Q8_0 dense/shared_expert/output in packed RAM,
    decodes small F32/BF16 tensors to resident float32, and opts out cleanly."""
    rng = np.random.default_rng(7)
    data = {
        # Shared expert (Q8_0) + gate (F32 1-D)
        "blk.0.ffn_gate_shexp.weight": (make_q8_0_bytes(64, 128, seed=1), "Q8_0", (128, 64)),
        "blk.0.ffn_up_shexp.weight": (make_q8_0_bytes(64, 128, seed=2), "Q8_0", (128, 64)),
        "blk.0.ffn_down_shexp.weight": (make_q8_0_bytes(128, 64, seed=3), "Q8_0", (64, 128)),
        "blk.0.ffn_gate_inp_shexp.weight": (rng.standard_normal(128).astype(np.float32), "F32", (128,)),
        # Dense projections (Q8_0) + BF16 + F32 norms
        "blk.0.attn_qkv_gate.weight": (make_q8_0_bytes(256, 128, seed=4), "Q8_0", (128, 256)),
        "blk.0.hc_attn_up.weight": (make_bf16_bytes((256, 64), seed=5), "BF16", (64, 256)),
        "blk.0.hc_attn_norm.weight": (np.ones(256, dtype=np.float32), "F32", (256,)),
        # Output head (Q8_0) and token embedding (Q8_0)
        OUTPUT: (make_q8_0_bytes(512, 128, seed=6), "Q8_0", (128, 512)),
        TOKEN_EMBD: (make_q8_0_bytes(512, 128, seed=7), "Q8_0", (128, 512)),
        # Routed expert (Q4_K, 3-D -> neither resident nor packed)
        "blk.0.ffn_gate_exps.weight": (make_q4_k_bytes(256, 256, seed=8), "Q4_K", (256, 256, 1)),
    }
    model = _FileBackedGGUFModel(tmp_path / "mini.gguf", data)

    # Default mode: quantized_dense=True (since kernels are available)
    store = WeightStore(model, budget_bytes=10 * 10**9)
    assert store.quantized_dense is True

    q8_dense_names = {
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.0.attn_qkv_gate.weight",
        OUTPUT,
    }
    non_q8_dense_names = {
        "blk.0.ffn_gate_inp_shexp.weight",
        "blk.0.hc_attn_up.weight",
        "blk.0.hc_attn_norm.weight",
    }

    assert set(store.resident) == non_q8_dense_names
    assert set(store.packed) == q8_dense_names | {TOKEN_EMBD}
    assert "blk.0.ffn_gate_exps.weight" not in store.resident
    assert "blk.0.ffn_gate_exps.weight" not in store.packed

    # Resident float32 footprint is ONLY the small F32/BF16 tensors, much smaller than float32-expanded
    store_f32 = WeightStore(model, budget_bytes=10 * 10**9, quantized_dense=False)
    assert store_f32.quantized_dense is False
    assert set(store_f32.resident) == q8_dense_names | non_q8_dense_names
    assert set(store_f32.packed) == {TOKEN_EMBD}
    assert store.resident_bytes < store_f32.resident_bytes / 4
    assert store.packed_bytes + store.resident_bytes < store_f32.packed_bytes + store_f32.resident_bytes

    # get_raw returns raw Q8_0 bytes for packed Q8_0 dense tensors and None for resident / token_embd
    for name in q8_dense_names:
        raw_info = store.get_raw(name)
        assert raw_info is not None
        raw_mv, tname, shape = raw_info
        t = model.tensors[name]
        assert tname == "Q8_0" and shape == (t.dims[1], t.dims[0]) and raw_mv.nbytes == t.nbytes
        # get() remains 100% backward compatible and bit-identical
        assert np.array_equal(store.get(name), store_f32.get(name))
        assert store_f32.get_raw(name) is None

    for name in non_q8_dense_names:
        assert store.get_raw(name) is None
    assert store.get_raw(TOKEN_EMBD) is None
    assert store.get_raw("blk.0.ffn_gate_exps.weight") is None

    rep = store.report()
    assert "budget" in rep and "quantized in RAM" in rep

    # QWEN4_DISABLE_KERNELS=1 forces quantized_dense=False by default
    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    store_disabled = WeightStore(model, budget_bytes=10 * 10**9)
    assert store_disabled.quantized_dense is False
    assert set(store_disabled.resident) == set(store_f32.resident)


# ----------------------------------------------------------------------------
# 3. End-to-end layer / component tests: Q8_0 kernel path vs NumPy reference
# ----------------------------------------------------------------------------

def _f32_arr(rng, shape, scale=0.05):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def test_lm_head_and_hc_mix_q8_0(tmp_path, monkeypatch):
    """lm_head and hc_mix_weights use Q8_0 kernels and match disabled-kernel float32 reference."""
    rng = np.random.default_rng(11)
    H, HC, LOW, V = 64, 4, 32, 128
    W = H * HC  # 256
    data = {
        OUTPUT: (make_q8_0_bytes(V, H, seed=1, d_scale=0.01), "Q8_0", (H, V)),
        "blk.0.hc_attn_norm.weight": (1.0 + _f32_arr(rng, (W,), 0.1), "F32", (W,)),
        "blk.0.hc_attn_down_inject.weight": (make_q8_0_bytes(LOW + HC, W, seed=2, d_scale=0.01), "Q8_0", (W, LOW + HC)),
        "blk.0.hc_attn_up.weight": (make_q8_0_bytes(W, LOW, seed=3, d_scale=0.01), "Q8_0", (LOW, W)),
        "output_hc_norm.weight": (1.0 + _f32_arr(rng, (W,), 0.1), "F32", (W,)),
        "output_hc_down.weight": (make_q8_0_bytes(LOW, W, seed=4, d_scale=0.01), "Q8_0", (W, LOW)),
        "output_hc_up.weight": (make_bf16_bytes((W, LOW), seed=5, scale=0.05), "BF16", (LOW, W)),
    }
    store = WeightStore(_FileBackedGGUFModel(tmp_path / "hc.gguf", data))

    h = rng.standard_normal((5, W)).astype(np.float32)
    x = rng.standard_normal((5, H)).astype(np.float32)

    # Kernel path
    logits_k = model_mod.lm_head(x, store)
    mixed_k, _, inj_k = layers.hc_mix_weights(h, store, "blk.0.hc_attn_", CONFIG.rms_norm_eps, HC, with_inject=True)
    final_k = layers.hc_mix_weights(h, store, "output_hc_", CONFIG.rms_norm_eps, HC, with_inject=False)

    # Disabled-kernel reference
    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    logits_ref = model_mod.lm_head(x, store)
    mixed_ref, _, inj_ref = layers.hc_mix_weights(h, store, "blk.0.hc_attn_", CONFIG.rms_norm_eps, HC, with_inject=True)
    final_ref = layers.hc_mix_weights(h, store, "output_hc_", CONFIG.rms_norm_eps, HC, with_inject=False)

    # Exact bit-for-bit match against plain linear / hc_mix when kernels disabled
    assert np.array_equal(logits_ref, layers.linear(x, store.get(OUTPUT)))
    m_plain, _, i_plain = layers.hc_mix(
        h, store.get("blk.0.hc_attn_norm.weight"),
        store.get("blk.0.hc_attn_down_inject.weight"),
        store.get("blk.0.hc_attn_up.weight"), CONFIG.rms_norm_eps, HC, with_inject=True,
    )
    assert np.array_equal(mixed_ref, m_plain) and np.array_equal(inj_ref, i_plain)

    # Kernel path accuracy
    assert rel_l2_err(logits_k, logits_ref) < 1e-2 and cosine_sim(logits_k, logits_ref) > 0.9999
    assert rel_l2_err(mixed_k, mixed_ref) < 1e-2 and cosine_sim(mixed_k, mixed_ref) > 0.9999
    assert rel_l2_err(inj_k, inj_ref) < 1e-2 and cosine_sim(inj_k, inj_ref) > 0.9999
    assert rel_l2_err(final_k, final_ref) < 1e-2 and cosine_sim(final_k, final_ref) > 0.9999


def test_deltanet_q8_0_end_to_end(tmp_path, monkeypatch):
    """DeltaNet with Q8_0 dense projections matches float32 reference on prompt + decode."""
    rng = np.random.default_rng(21)
    cfg = dataclasses.replace(CONFIG, hidden_size=64, ssm_qk_heads=2, ssm_v_heads=4,
                              ssm_head_dim=32, ssm_inner_size=128)
    key_dim, val_dim = 2 * 32, 128
    qkv_dim = 2 * key_dim + val_dim  # 256
    p = "blk.0."
    data = {
        p + "attn_qkv_gate.weight": (make_q8_0_bytes(qkv_dim + val_dim, 64, seed=1, d_scale=0.01), "Q8_0", (64, qkv_dim + val_dim)),
        p + "ssm_beta_alpha.weight": (make_q8_0_bytes(8, 64, seed=2, d_scale=0.01), "Q8_0", (64, 8)),
        p + "ssm_a": (-np.exp(_f32_arr(rng, (4,), 0.3)), "F32", (4,)),
        p + "ssm_dt.bias": (_f32_arr(rng, (4,), 0.3), "F32", (4,)),
        p + "ssm_conv1d.weight": (_f32_arr(rng, (qkv_dim, 4), 0.3), "F32", (4, qkv_dim)),
        p + "ssm_norm.weight": (1.0 + _f32_arr(rng, (32,), 0.1), "F32", (32,)),
        p + "ssm_out.weight": (make_q8_0_bytes(64, val_dim, seed=3, d_scale=0.01), "Q8_0", (val_dim, 64)),
    }
    store = WeightStore(_FileBackedGGUFModel(tmp_path / "dn.gguf", data))
    x_prefill = rng.standard_normal((5, 64)).astype(np.float32)
    x_decode = rng.standard_normal((1, 64)).astype(np.float32)

    y_p_k, st_k = dn_mod.deltanet(x_prefill, 0, store, cfg=cfg)
    y_d_k, _ = dn_mod.deltanet(x_decode, 0, store, st_k, cfg=cfg)

    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    y_p_ref, st_ref = dn_mod.deltanet(x_prefill, 0, store, cfg=cfg)
    y_d_ref, _ = dn_mod.deltanet(x_decode, 0, store, st_ref, cfg=cfg)

    assert rel_l2_err(y_p_k, y_p_ref) < 2e-2 and cosine_sim(y_p_k, y_p_ref) > 0.9995
    assert rel_l2_err(y_d_k, y_d_ref) < 2e-2 and cosine_sim(y_d_k, y_d_ref) > 0.9995


def test_attention_q8_0_end_to_end(tmp_path, monkeypatch):
    """QSA attention + indexer with Q8_0 projections matches float32 reference on prompt + decode."""
    rng = np.random.default_rng(31)
    cfg = dataclasses.replace(CONFIG, hidden_size=128, n_heads=4, n_kv_heads=2, head_dim=256,
                              value_dim=256, rope_dims=64, indexer_heads=2, indexer_head_dim=128)
    p = "blk.3."
    data = {
        p + "attn_q.weight": (make_q8_0_bytes(4 * 512, 128, seed=1, d_scale=0.01), "Q8_0", (128, 4 * 512)),
        p + "attn_k.weight": (make_q8_0_bytes(2 * 256, 128, seed=2, d_scale=0.01), "Q8_0", (128, 2 * 256)),
        p + "attn_v.weight": (make_q8_0_bytes(2 * 256, 128, seed=3, d_scale=0.01), "Q8_0", (128, 2 * 256)),
        p + "attn_output.weight": (make_q8_0_bytes(128, 4 * 256, seed=4, d_scale=0.01), "Q8_0", (4 * 256, 128)),
        p + "attn_q_norm.weight": (1.0 + _f32_arr(rng, (256,), 0.1), "F32", (256,)),
        p + "attn_k_norm.weight": (1.0 + _f32_arr(rng, (256,), 0.1), "F32", (256,)),
        p + "indexer.q_proj.weight": (make_q8_0_bytes(2 * 128, 128, seed=5, d_scale=0.01), "Q8_0", (128, 2 * 128)),
        p + "indexer.k_proj.weight": (make_q8_0_bytes(128, 128, seed=6, d_scale=0.01), "Q8_0", (128, 128)),
        p + "indexer.q_norm.weight": (1.0 + _f32_arr(rng, (128,), 0.1), "F32", (128,)),
        p + "indexer.k_norm.weight": (1.0 + _f32_arr(rng, (128,), 0.1), "F32", (128,)),
    }
    store = WeightStore(_FileBackedGGUFModel(tmp_path / "attn.gguf", data))
    x_prefill = rng.standard_normal((6, 128)).astype(np.float32)
    x_decode = rng.standard_normal((1, 128)).astype(np.float32)

    y_p_k, c_k = attn_mod.attention(x_prefill, 3, store, cfg=cfg)
    y_d_k, _ = attn_mod.attention(x_decode, 3, store, c_k, cfg=cfg)

    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    y_p_ref, c_ref = attn_mod.attention(x_prefill, 3, store, cfg=cfg)
    y_d_ref, _ = attn_mod.attention(x_decode, 3, store, c_ref, cfg=cfg)

    assert rel_l2_err(y_p_k, y_p_ref) < 2e-2 and cosine_sim(y_p_k, y_p_ref) > 0.9998
    assert rel_l2_err(y_d_k, y_d_ref) < 2e-2 and cosine_sim(y_d_k, y_d_ref) > 0.9998


def test_ple_q8_0_end_to_end(tmp_path, monkeypatch):
    """PLE with Q8_0 key/value projections matches float32 reference."""
    rng = np.random.default_rng(41)
    H, HC = 2048, 4
    p = "blk.1."
    data = {
        p + "ple_key.weight": (make_q8_0_bytes(HC * H, H, seed=1, d_scale=0.005), "Q8_0", (H, HC * H)),
        p + "ple_value.weight": (make_q8_0_bytes(H, H, seed=2, d_scale=0.005), "Q8_0", (H, H)),
        p + "ple_norm_key.weight": (1.0 + _f32_arr(rng, (HC * H,), 0.1), "F32", (HC * H,)),
        p + "ple_norm_query.weight": (1.0 + _f32_arr(rng, (HC * H,), 0.1), "F32", (HC * H,)),
        p + "ple_norm_conv.weight": (1.0 + _f32_arr(rng, (HC * H,), 0.1), "F32", (HC * H,)),
        p + "ple_conv1d.weight": (_f32_arr(rng, (HC * H, 4), 0.3), "F32", (4, HC * H)),
    }
    base_store = WeightStore(_FileBackedGGUFModel(tmp_path / "ple.gguf", data))
    table = _f32_arr(rng, (257, 128), 0.5)

    class _TableWrappedStore:
        def get(self, name):
            return base_store.get(name)

        def get_raw(self, name):
            return base_store.get_raw(name)

        def rows(self, name, ids):
            assert name == ple_mod.TABLE
            return table[np.asarray(ids) % len(table)]

    w = _TableWrappedStore()
    hyper = rng.standard_normal((3, HC * H)).astype(np.float32)
    ids = np.array([10, 20, 30], dtype=np.int64)

    y_k, _ = ple_mod.ple(hyper, ids, 1, w)
    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    y_ref, _ = ple_mod.ple(hyper, ids, 1, w)

    assert rel_l2_err(y_k, y_ref) < 2e-2 and cosine_sim(y_k, y_ref) > 0.9998


@pytest.mark.parametrize("T", [1, 5])
def test_moe_block_q8_0_shared_and_q4_k_routed(tmp_path, T, monkeypatch):
    """End-to-end moe_block with Q8_0 shared expert + Q4_K routed experts via WeightStore."""
    hidden, inter, sh_inter, n_experts, top_k = 512, 256, 256, 6, 3
    rng = np.random.default_rng(51 + T)

    def pack_q4k_experts(n_rows, cols, seed_base):
        return np.concatenate([make_q4_k_bytes(n_rows, cols, seed=seed_base + e) for e in range(n_experts)])

    p = "blk.0."
    data = {
        p + "ffn_gate_inp.weight": (_f32_arr(rng, (n_experts, hidden), 0.1), "F32", (hidden, n_experts)),
        p + "ffn_gate_shexp.weight": (make_q8_0_bytes(sh_inter, hidden, seed=1, d_scale=0.01), "Q8_0", (hidden, sh_inter)),
        p + "ffn_up_shexp.weight": (make_q8_0_bytes(sh_inter, hidden, seed=2, d_scale=0.01), "Q8_0", (hidden, sh_inter)),
        p + "ffn_down_shexp.weight": (make_q8_0_bytes(hidden, sh_inter, seed=3, d_scale=0.01), "Q8_0", (sh_inter, hidden)),
        p + "ffn_gate_inp_shexp.weight": (_f32_arr(rng, (hidden,), 0.1), "F32", (hidden,)),
        p + "ffn_gate_exps.weight": (pack_q4k_experts(inter, hidden, 10), "Q4_K", (hidden, inter, n_experts)),
        p + "ffn_up_exps.weight": (pack_q4k_experts(inter, hidden, 20), "Q4_K", (hidden, inter, n_experts)),
        p + "ffn_down_exps.weight": (pack_q4k_experts(hidden, inter, 30), "Q4_K", (inter, hidden, n_experts)),
    }
    store = WeightStore(_FileBackedGGUFModel(tmp_path / f"moe_{T}.gguf", data))
    assert store.quantized_dense is True
    assert p + "ffn_gate_shexp.weight" in store.packed

    x = rng.standard_normal((T, hidden)).astype(np.float32)
    got_kernel = layers.moe_block(x, 0, store, top_k=top_k, use_kernels=True)
    got_numpy = layers.moe_block(x, 0, store, top_k=top_k, use_kernels=False)

    assert rel_l2_err(got_kernel, got_numpy) < 2e-2
    assert cosine_sim(got_kernel, got_numpy) > 0.9998

    # QWEN4_DISABLE_KERNELS=1 reproduces pure NumPy float32 path bit-for-bit
    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    got_disabled = layers.moe_block(x, 0, store, top_k=top_k)
    assert np.array_equal(got_disabled, got_numpy)


def test_mini_forward_q8_0_end_to_end(tmp_path, monkeypatch):
    """Mini 2-layer model forward (layer 0 DeltaNet+MoE, layer 1 Attention+MoE, final mix, lm_head)
    comparing Q8_0 quantized-dense WeightStore against float32 QWEN4_DISABLE_KERNELS=1 reference."""
    rng = np.random.default_rng(77)
    H, HC, LOW, V = 256, 4, 32, 128
    W = H * HC  # 1024
    n_exp, top_k, inter = 4, 2, 256
    cfg = dataclasses.replace(
        CONFIG,
        n_layers=2,
        hidden_size=H,
        vocab_size=V,
        recurrent_layers=(True, False),
        compress_ratios=(0, 0, 0, 4),
        ple_layers=(),
        n_heads=4,
        n_kv_heads=2,
        head_dim=256,
        value_dim=256,
        rope_dims=64,
        indexer_heads=2,
        indexer_head_dim=128,
        ssm_qk_heads=2,
        ssm_v_heads=4,
        ssm_head_dim=64,
        ssm_inner_size=256,
        n_experts=n_exp,
        n_experts_used=top_k,
        expert_ffn_size=inter,
        shared_expert_ffn_size=inter,
        hc_count=HC,
        hc_low_rank=LOW,
    )

    def pack_q4k(n_rows, cols, seed_base):
        return np.concatenate([make_q4_k_bytes(n_rows, cols, seed=seed_base + e) for e in range(n_exp)])

    data = {
        TOKEN_EMBD: (make_q8_0_bytes(V, H, seed=1, d_scale=0.01), "Q8_0", (H, V)),
        OUTPUT: (make_q8_0_bytes(V, H, seed=2, d_scale=0.001), "Q8_0", (H, V)),
        "output_hc_norm.weight": (1.0 + _f32_arr(rng, (W,), 0.1), "F32", (W,)),
        "output_hc_down.weight": (make_q8_0_bytes(LOW, W, seed=3, d_scale=0.001), "Q8_0", (W, LOW)),
        "output_hc_up.weight": (make_bf16_bytes((W, LOW), seed=4, scale=0.05), "BF16", (LOW, W)),
    }

    for layer in range(2):
        p = f"blk.{layer}."
        for sub in ("hc_attn_", "hc_ffn_"):
            data[p + sub + "norm.weight"] = (1.0 + _f32_arr(rng, (W,), 0.1), "F32", (W,))
            data[p + sub + "down_inject.weight"] = (make_q8_0_bytes(LOW + HC, W, seed=10 + layer, d_scale=0.001), "Q8_0", (W, LOW + HC))
            data[p + sub + "up.weight"] = (make_bf16_bytes((W, LOW), seed=20 + layer, scale=0.05), "BF16", (LOW, W))
        # MoE
        data[p + "ffn_gate_inp.weight"] = (_f32_arr(rng, (n_exp, H), 0.1), "F32", (H, n_exp))
        data[p + "ffn_gate_shexp.weight"] = (make_q8_0_bytes(inter, H, seed=30 + layer, d_scale=0.001), "Q8_0", (H, inter))
        data[p + "ffn_up_shexp.weight"] = (make_q8_0_bytes(inter, H, seed=40 + layer, d_scale=0.001), "Q8_0", (H, inter))
        data[p + "ffn_down_shexp.weight"] = (make_q8_0_bytes(H, inter, seed=50 + layer, d_scale=0.001), "Q8_0", (inter, H))
        data[p + "ffn_gate_inp_shexp.weight"] = (_f32_arr(rng, (H,), 0.1), "F32", (H,))
        data[p + "ffn_gate_exps.weight"] = (pack_q4k(inter, H, 60 + 10 * layer), "Q4_K", (H, inter, n_exp))
        data[p + "ffn_up_exps.weight"] = (pack_q4k(inter, H, 70 + 10 * layer), "Q4_K", (H, inter, n_exp))
        data[p + "ffn_down_exps.weight"] = (pack_q4k(H, inter, 80 + 10 * layer), "Q4_K", (inter, H, n_exp))

    # Layer 0: DeltaNet
    p0 = "blk.0."
    qkv_dim = 2 * (2 * 64) + 256  # 512
    data[p0 + "attn_qkv_gate.weight"] = (make_q8_0_bytes(qkv_dim + 256, H, seed=100, d_scale=0.001), "Q8_0", (H, qkv_dim + 256))
    data[p0 + "ssm_beta_alpha.weight"] = (make_q8_0_bytes(8, H, seed=101, d_scale=0.001), "Q8_0", (H, 8))
    data[p0 + "ssm_a"] = (-np.exp(_f32_arr(rng, (4,), 0.3)), "F32", (4,))
    data[p0 + "ssm_dt.bias"] = (_f32_arr(rng, (4,), 0.3), "F32", (4,))
    data[p0 + "ssm_conv1d.weight"] = (_f32_arr(rng, (qkv_dim, 4), 0.3), "F32", (4, qkv_dim))
    data[p0 + "ssm_norm.weight"] = (1.0 + _f32_arr(rng, (64,), 0.1), "F32", (64,))
    data[p0 + "ssm_out.weight"] = (make_q8_0_bytes(H, 256, seed=102, d_scale=0.001), "Q8_0", (256, H))

    # Layer 1: Attention
    p1 = "blk.1."
    data[p1 + "attn_q.weight"] = (make_q8_0_bytes(4 * 512, H, seed=200, d_scale=0.001), "Q8_0", (H, 4 * 512))
    data[p1 + "attn_k.weight"] = (make_q8_0_bytes(2 * 256, H, seed=201, d_scale=0.001), "Q8_0", (H, 2 * 256))
    data[p1 + "attn_v.weight"] = (make_q8_0_bytes(2 * 256, H, seed=202, d_scale=0.001), "Q8_0", (H, 2 * 256))
    data[p1 + "attn_output.weight"] = (make_q8_0_bytes(H, 4 * 256, seed=203, d_scale=0.001), "Q8_0", (4 * 256, H))
    data[p1 + "attn_q_norm.weight"] = (1.0 + _f32_arr(rng, (256,), 0.1), "F32", (256,))
    data[p1 + "attn_k_norm.weight"] = (1.0 + _f32_arr(rng, (256,), 0.1), "F32", (256,))
    data[p1 + "indexer.q_proj.weight"] = (make_q8_0_bytes(2 * 128, H, seed=204, d_scale=0.001), "Q8_0", (H, 2 * 128))
    data[p1 + "indexer.k_proj.weight"] = (make_q8_0_bytes(128, H, seed=205, d_scale=0.001), "Q8_0", (H, 128))
    data[p1 + "indexer.q_norm.weight"] = (1.0 + _f32_arr(rng, (128,), 0.1), "F32", (128,))
    data[p1 + "indexer.k_norm.weight"] = (1.0 + _f32_arr(rng, (128,), 0.1), "F32", (128,))

    gguf = _FileBackedGGUFModel(tmp_path / "mini_model.gguf", data)
    store_q8 = WeightStore(gguf)
    store_f32 = WeightStore(gguf, quantized_dense=False)

    # Prefill + 1 decode step with Q8_0 kernels
    logits_p_k, cache_k = model_mod.forward([3, 7, 11, 19], store_q8, cfg=cfg, logits="all")
    logits_d_k, _ = model_mod.forward([23], store_q8, cache_k, cfg=cfg, logits="last")

    # Same run with QWEN4_DISABLE_KERNELS=1 on BOTH store_q8 and store_f32
    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    logits_p_ref, cache_ref = model_mod.forward([3, 7, 11, 19], store_f32, cfg=cfg, logits="all")
    logits_d_ref, _ = model_mod.forward([23], store_f32, cache_ref, cfg=cfg, logits="last")

    logits_p_dis, cache_dis = model_mod.forward([3, 7, 11, 19], store_q8, cfg=cfg, logits="all")
    logits_d_dis, _ = model_mod.forward([23], store_q8, cache_dis, cfg=cfg, logits="last")

    # Bit-for-bit identical when QWEN4_DISABLE_KERNELS=1
    assert np.array_equal(logits_p_dis, logits_p_ref)
    assert np.array_equal(logits_d_dis, logits_d_ref)

    # Close agreement between Q8_0 kernel path and float32 reference across 2 full layers
    assert rel_l2_err(logits_p_k, logits_p_ref) < 2e-2 and cosine_sim(logits_p_k, logits_p_ref) > 0.9998
    assert rel_l2_err(logits_d_k, logits_d_ref) < 2e-2 and cosine_sim(logits_d_k, logits_d_ref) > 0.9998
    assert np.array_equal(np.argmax(logits_p_k, axis=-1), np.argmax(logits_p_ref, axis=-1))
    assert np.array_equal(np.argmax(logits_d_k, axis=-1), np.argmax(logits_d_ref, axis=-1))
