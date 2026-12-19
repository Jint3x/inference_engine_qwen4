"""Tests for compiled quantized Q4_K x Q8_K kernels and MoE integration."""
from __future__ import annotations

import numpy as np
import pytest

from qwen4 import dequant, kernels, layers
from qwen4.gguf import TensorInfo
from qwen4.weights import OnDemandWeights


def make_q4_k_bytes(rows: int, cols: int, seed: int = 0,
                    d_scale: float = 0.02, dmin_scale: float = 0.02) -> np.ndarray:
    """Create valid random Q4_K raw bytes for a (rows, cols) weight matrix."""
    assert cols % 256 == 0
    rng = np.random.default_rng(seed)
    n_blocks = rows * (cols // 256)
    raw = np.empty((n_blocks, 144), dtype=np.uint8)
    d = (rng.uniform(0.25, 1.0, n_blocks) * d_scale).astype(np.float16)
    dmin = (rng.uniform(0.0, 1.0, n_blocks) * dmin_scale).astype(np.float16)
    raw[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    raw[:, 2:4] = dmin.view(np.uint8).reshape(-1, 2)
    raw[:, 4:16] = rng.integers(0, 256, (n_blocks, 12), dtype=np.uint8)
    raw[:, 16:144] = rng.integers(0, 256, (n_blocks, 128), dtype=np.uint8)
    return raw.reshape(-1)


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
def _restore_isa():
    yield
    if kernels.is_available():
        kernels.set_isa("auto")


def test_library_loads_and_reports_isas():
    assert kernels.is_available(), kernels.load_error()
    avail = kernels.available_isas()
    compiled = kernels.compiled_isas()
    assert "scalar" in avail
    assert kernels.active_isa() == avail[0]
    assert set(avail).issubset(set(compiled))
    # On x86_64 all x86 backends including avx512_vnni are compiled into _kernels.so
    if kernels._is_x86_64():
        assert "avx512_vnni" in compiled
        assert "avx512" in compiled
        assert "avx2" in compiled


def test_exact_when_activations_have_no_quantization_error():
    """Integer-valued activations in [-127, 127] * c quantize losslessly in Q8_K,
    so every backend must agree with NumPy dequant._q4_k + float32 matmul to fp32 precision."""
    rng = np.random.default_rng(42)
    M, K, T = 19, 512, 3  # M=19 hits both 4-row unrolled loop and 3-row tail
    w_raw = make_q4_k_bytes(M, K, seed=7)
    w_f32 = dequant.dequantize(w_raw, "Q4_K", (K, M))

    # Activations whose max abs per 256-block is 127 * scale -> exact Q8_K representation
    q_int = rng.integers(-127, 128, (T, K // 256, 256), dtype=np.int32)
    q_int[:, :, 0] = 127  # guarantees amax == 127 * scale
    scales = np.array([0.25, 4.0], dtype=np.float32)[None, :, None]
    x = (q_int.astype(np.float32) * scales).reshape(T, K)

    ref = x @ w_f32.T

    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.q4_k_matmul(x, w_raw, M, K)
        assert got.shape == (T, M) and got.dtype == np.float32
        assert rel_l2_err(got, ref) < 1e-5, f"ISA={isa}: rel_l2={rel_l2_err(got, ref)}"


@pytest.mark.parametrize("T", [1, 4, 17])
@pytest.mark.parametrize("M,K", [(17, 256), (512, 2048), (2048, 512)])
def test_q4_k_matmul_accuracy_and_isa_parity(T, M, K):
    """Compare every available ISA against NumPy reference and against scalar."""
    rng = np.random.default_rng(100 + T + M)
    w_raw = make_q4_k_bytes(M, K, seed=M + K)
    w_f32 = dequant.dequantize(w_raw, "Q4_K", (K, M))
    x = rng.standard_normal((T, K)).astype(np.float32)
    ref = x @ w_f32.T

    outputs = {}
    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.q4_k_matmul(x, w_raw, M, K)
        assert got.shape == (T, M) and got.dtype == np.float32
        rerr = rel_l2_err(got, ref)
        csim = cosine_sim(got, ref)
        assert rerr < 1.5e-2, f"ISA={isa} T={T} ({M},{K}): rel_l2={rerr}"
        assert csim > 0.9998, f"ISA={isa} T={T} ({M},{K}): cos={csim}"
        outputs[isa] = got

    scalar_out = outputs["scalar"]
    for isa, out in outputs.items():
        if isa != "scalar":
            assert rel_l2_err(out, scalar_out) < 1e-5, f"ISA={isa} diverged from scalar"


def test_q4_k_edge_cases():
    """Zero activations, negative-only activations, tiny/large scales, 1-D input, memoryview."""
    M, K = 33, 512
    w_raw = make_q4_k_bytes(M, K, seed=99)
    w_f32 = dequant.dequantize(w_raw, "Q4_K", (K, M))

    # 1. All-zero activations -> exact zeros
    x_zero = np.zeros((2, K), dtype=np.float32)
    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.q4_k_matmul(x_zero, memoryview(w_raw), M, K)
        assert np.array_equal(got, np.zeros((2, M), dtype=np.float32))

    # 2. Mixed zero block + negative-only block
    rng = np.random.default_rng(123)
    x_neg = np.zeros((3, K), dtype=np.float32)
    x_neg[:, 256:] = -np.abs(rng.standard_normal((3, 256)).astype(np.float32)) - 0.1
    ref_neg = x_neg @ w_f32.T
    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.q4_k_matmul(x_neg, w_raw, M, K)
        assert rel_l2_err(got, ref_neg) < 1.5e-2
        assert cosine_sim(got, ref_neg) > 0.9999

    # 3. Large & tiny scales + 1-D input
    for scale in (1e-4, 1e2):
        w_sc = make_q4_k_bytes(M, K, seed=5, d_scale=scale, dmin_scale=scale)
        w_sc_f32 = dequant.dequantize(w_sc, "Q4_K", (K, M))
        x_1d = (rng.standard_normal(K) * scale).astype(np.float32)
        ref_1d = x_1d @ w_sc_f32.T
        for isa in kernels.available_isas():
            kernels.set_isa(isa)
            got_1d = kernels.q4_k_matmul(x_1d, w_sc, M, K)
            assert got_1d.shape == (M,)
            assert rel_l2_err(got_1d, ref_1d) < 1.5e-2
            assert cosine_sim(got_1d, ref_1d) > 0.9998


@pytest.mark.parametrize("T", [1, 4, 17])
def test_swiglu_q4_k_qwen4_shapes(T):
    """Full Qwen4 expert shapes: hidden=2048, inter=512."""
    hidden, inter = 2048, 512
    rng = np.random.default_rng(2026 + T)

    g_raw = make_q4_k_bytes(inter, hidden, seed=1, d_scale=0.005, dmin_scale=0.005)
    u_raw = make_q4_k_bytes(inter, hidden, seed=2, d_scale=0.005, dmin_scale=0.005)
    d_raw = make_q4_k_bytes(hidden, inter, seed=3, d_scale=0.005, dmin_scale=0.005)

    g_f32 = dequant.dequantize(g_raw, "Q4_K", (hidden, inter))
    u_f32 = dequant.dequantize(u_raw, "Q4_K", (hidden, inter))
    d_f32 = dequant.dequantize(d_raw, "Q4_K", (inter, hidden))

    x = rng.standard_normal((T, hidden)).astype(np.float32)
    ref = layers.swiglu(x, g_f32, u_f32, d_f32)

    outputs = {}
    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        got = kernels.swiglu_q4_k(x, g_raw, u_raw, d_raw, inter, hidden)
        assert got.shape == (T, hidden) and got.dtype == np.float32
        rerr = rel_l2_err(got, ref)
        csim = cosine_sim(got, ref)
        assert rerr < 2e-2, f"ISA={isa} T={T}: rel_l2={rerr}"
        assert csim > 0.9998, f"ISA={isa} T={T}: cos={csim}"
        outputs[isa] = got

    for isa, out in outputs.items():
        if isa != "scalar":
            assert rel_l2_err(out, outputs["scalar"]) < 1e-5


class _FakeQ4KGGUFModel:
    """In-memory GGUFModel-like object for testing OnDemandWeights + moe_block."""

    def __init__(self, tensors_data: dict[str, tuple[np.ndarray, str, tuple[int, ...]]]):
        self.tensors: dict[str, TensorInfo] = {}
        self._raw: dict[str, memoryview] = {}
        for name, (arr, tname, dims) in tensors_data.items():
            mv = memoryview(arr).cast("B")
            self._raw[name] = mv
            self.tensors[name] = TensorInfo(name, tname, dims, "<mem>", 0, mv.nbytes)

    def raw(self, name: str) -> memoryview:
        return self._raw[name]


@pytest.mark.parametrize("T", [1, 5])
def test_moe_block_q4_k_end_to_end(T, monkeypatch):
    """End-to-end moe_block with OnDemandWeights(fake Q4_K GGUF) matches NumPy float32 path."""
    hidden, inter, sh_inter, n_experts, top_k = 512, 256, 256, 6, 3
    rng = np.random.default_rng(77 + T)

    def pack_experts(n_rows, cols, seed_base):
        slices = [make_q4_k_bytes(n_rows, cols, seed=seed_base + e, d_scale=0.005, dmin_scale=0.005)
                  for e in range(n_experts)]
        return np.concatenate(slices)

    def f32_tensor(shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    p = "blk.0."
    data = {
        p + "ffn_gate_inp.weight": (f32_tensor((n_experts, hidden), 0.1), "F32", (hidden, n_experts)),
        p + "ffn_gate_shexp.weight": (f32_tensor((sh_inter, hidden)), "F32", (hidden, sh_inter)),
        p + "ffn_up_shexp.weight": (f32_tensor((sh_inter, hidden)), "F32", (hidden, sh_inter)),
        p + "ffn_down_shexp.weight": (f32_tensor((hidden, sh_inter)), "F32", (sh_inter, hidden)),
        p + "ffn_gate_inp_shexp.weight": (f32_tensor((hidden,), 0.1), "F32", (hidden,)),
        p + "ffn_gate_exps.weight": (pack_experts(inter, hidden, 10), "Q4_K", (hidden, inter, n_experts)),
        p + "ffn_up_exps.weight": (pack_experts(inter, hidden, 20), "Q4_K", (hidden, inter, n_experts)),
        p + "ffn_down_exps.weight": (pack_experts(hidden, inter, 30), "Q4_K", (inter, hidden, n_experts)),
    }
    weights = OnDemandWeights(_FakeQ4KGGUFModel(data))
    x = rng.standard_normal((T, hidden)).astype(np.float32)

    got_kernel = layers.moe_block(x, 0, weights, top_k=top_k, use_kernels=True)
    got_numpy = layers.moe_block(x, 0, weights, top_k=top_k, use_kernels=False)

    assert got_kernel.shape == (T, hidden)
    assert rel_l2_err(got_kernel, got_numpy) < 2e-2
    assert cosine_sim(got_kernel, got_numpy) > 0.9998

    # Env var opt-out must reproduce the exact float32 NumPy path bit-for-bit
    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    got_disabled = layers.moe_block(x, 0, weights, top_k=top_k)
    assert np.array_equal(got_disabled, got_numpy)


def test_validation_errors():
    w = make_q4_k_bytes(4, 256, seed=0)
    x = np.zeros((1, 256), dtype=np.float32)
    with pytest.raises(ValueError, match="multiple of 256"):
        kernels.q4_k_matmul(np.zeros((1, 128), np.float32), w, 4, 128)
    with pytest.raises(ValueError, match="expected"):
        kernels.q4_k_matmul(x, w[:-1], 4, 256)
    with pytest.raises(ValueError, match="not supported"):
        kernels.set_isa("nonexistent_isa")
