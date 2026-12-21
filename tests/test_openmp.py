"""Tests for multi-threaded C/OpenMP execution and batched MoE kernel."""
from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from qwen4 import kernels, layers
from qwen4.gguf import GGUFModel
from qwen4.weights import WeightStore


TYPE_CODES = {"F32": 0, "Q8_0": 8, "Q4_K": 12}


def _pack_str(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_gguf(
    path: Path,
    tensors: list[tuple[str, tuple[int, ...], str, bytes]],
    alignment: int = 32,
) -> Path:
    data = bytearray()
    entries = []
    for name, dims, type_name, payload in tensors:
        pad = (-len(data)) % alignment
        if pad:
            data.extend(b"\0" * pad)
        rel_off = len(data)
        data.extend(payload)
        entries.append((name, dims, TYPE_CODES[type_name], rel_off))

    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(entries), 0))
    for name, dims, tcode, rel_off in entries:
        out.extend(_pack_str(name))
        out.extend(struct.pack("<I", len(dims)))
        out.extend(struct.pack(f"<{len(dims)}Q", *dims))
        out.extend(struct.pack("<IQ", tcode, rel_off))
    header_pad = (-len(out)) % alignment
    if header_pad:
        out.extend(b"\0" * header_pad)
    out.extend(data)
    path.write_bytes(out)
    return path


def make_q4_k_bytes(
    rows: int, cols: int, seed: int = 0,
    d_scale: float = 0.01, dmin_scale: float = 0.01,
) -> np.ndarray:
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


def make_q8_0_bytes(rows: int, cols: int, seed: int = 0, d_scale: float = 0.01) -> np.ndarray:
    assert cols % 32 == 0
    rng = np.random.default_rng(seed)
    n_blocks = rows * (cols // 32)
    raw = np.empty((n_blocks, 34), dtype=np.uint8)
    d = (rng.uniform(0.25, 1.0, n_blocks) * d_scale).astype(np.float16)
    qs = rng.integers(-128, 128, (n_blocks, 32), dtype=np.int8)
    raw[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    raw[:, 2:34] = qs.view(np.uint8)
    return raw.reshape(-1)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a64 - b64) / max(float(np.linalg.norm(b64)), 1e-30))


@pytest.fixture(autouse=True)
def _restore_kernel_state():
    prev_threads = kernels.get_num_threads() if kernels.is_available() else None
    yield
    if kernels.is_available():
        kernels.set_isa("auto")
        if prev_threads is not None:
            kernels.set_num_threads(prev_threads)


def test_openmp_enabled_and_thread_control():
    assert kernels.is_available(), kernels.load_error()
    assert kernels.has_openmp() is True

    default_t = kernels.get_num_threads()
    assert 1 <= default_t <= max(4, os.cpu_count() or 1)

    for n in (1, 2, 4):
        assert kernels.set_num_threads(n) == n
        assert kernels.get_num_threads() == n

    # None resets back to default
    reset_t = kernels.set_num_threads(None)
    assert reset_t == kernels.get_num_threads()
    assert reset_t >= 1

    with pytest.raises(ValueError):
        kernels.set_num_threads(0)
    with pytest.raises(ValueError):
        kernels.set_num_threads(-3)


def test_env_var_thread_precedence():
    """QWEN4_THREADS overrides OMP_NUM_THREADS; OMP_NUM_THREADS overrides default."""
    base_env = {k: v for k, v in os.environ.items() if k not in ("QWEN4_THREADS", "OMP_NUM_THREADS")}

    def query(extra_env: dict[str, str]) -> int:
        env = {**base_env, **extra_env}
        out = subprocess.check_output(
            [sys.executable, "-c", "from qwen4 import kernels; print(kernels.get_num_threads())"],
            env=env,
            text=True,
        )
        return int(out.strip())

    assert query({"QWEN4_THREADS": "2", "OMP_NUM_THREADS": "3"}) == 2
    assert query({"OMP_NUM_THREADS": "3"}) == 3
    assert query({}) == min(4, os.cpu_count() or 1)


@pytest.mark.parametrize("T", [1, 4, 17])
@pytest.mark.parametrize("M,K", [
    (64, 2048),     # below T=1 OpenMP row threshold, parallel for T>1
    (19, 2048),     # non-multiple of 8, hits tail rows
    (515, 2048),    # non-multiple of 8 & 16, above threshold for all T
    (2048, 512),    # medium dense projection
    (16384, 256),   # large M projection
])
def test_q8_0_matmul_0ulp_determinism(T, M, K):
    rng = np.random.default_rng(1000 + T * 31 + M)
    w_raw = make_q8_0_bytes(M, K, seed=M + K)
    x = rng.standard_normal((T, K)).astype(np.float32)

    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        kernels.set_num_threads(1)
        ref_1t = kernels.q8_0_matmul(x, w_raw, M, K)

        for n_threads in (2, 4):
            kernels.set_num_threads(n_threads)
            got = kernels.q8_0_matmul(x, w_raw, M, K)
            assert np.array_equal(got, ref_1t), (
                f"q8_0_matmul mismatch ISA={isa} T={T} ({M},{K}) threads={n_threads}"
            )


@pytest.mark.parametrize("T", [1, 4, 17])
@pytest.mark.parametrize("M,K", [
    (19, 2048),     # non-multiple of 8, tail rows
    (512, 2048),    # expert gate/up shape
    (515, 512),     # non-multiple of 8 & 16
    (2048, 512),    # expert down shape
])
def test_q4_k_matmul_0ulp_determinism(T, M, K):
    rng = np.random.default_rng(2000 + T * 31 + M)
    w_raw = make_q4_k_bytes(M, K, seed=M + K)
    x = rng.standard_normal((T, K)).astype(np.float32)

    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        kernels.set_num_threads(1)
        ref_1t = kernels.q4_k_matmul(x, w_raw, M, K)

        for n_threads in (2, 4):
            kernels.set_num_threads(n_threads)
            got = kernels.q4_k_matmul(x, w_raw, M, K)
            assert np.array_equal(got, ref_1t), (
                f"q4_k_matmul mismatch ISA={isa} T={T} ({M},{K}) threads={n_threads}"
            )


@pytest.mark.parametrize("T", [1, 5])
def test_swiglu_q8_0_and_q4_k_0ulp_determinism(T):
    inter, hidden = 512, 2048
    rng = np.random.default_rng(3000 + T)
    x = rng.standard_normal((T, hidden)).astype(np.float32)

    g8 = make_q8_0_bytes(inter, hidden, seed=11)
    u8 = make_q8_0_bytes(inter, hidden, seed=12)
    d8 = make_q8_0_bytes(hidden, inter, seed=13)

    g4 = make_q4_k_bytes(inter, hidden, seed=21)
    u4 = make_q4_k_bytes(inter, hidden, seed=22)
    d4 = make_q4_k_bytes(hidden, inter, seed=23)

    for isa in kernels.available_isas():
        kernels.set_isa(isa)

        kernels.set_num_threads(1)
        ref8 = kernels.swiglu_q8_0(x, g8, u8, d8, inter, hidden)
        ref4 = kernels.swiglu_q4_k(x, g4, u4, d4, inter, hidden)

        for n_threads in (2, 4):
            kernels.set_num_threads(n_threads)
            got8 = kernels.swiglu_q8_0(x, g8, u8, d8, inter, hidden)
            got4 = kernels.swiglu_q4_k(x, g4, u4, d4, inter, hidden)
            assert np.array_equal(got8, ref8), f"swiglu_q8_0 mismatch ISA={isa} T={T} threads={n_threads}"
            assert np.array_equal(got4, ref4), f"swiglu_q4_k mismatch ISA={isa} T={T} threads={n_threads}"


def _sequential_moe_ref(
    x: np.ndarray,
    w_gates: list[np.ndarray],
    w_ups: list[np.ndarray],
    w_downs: list[np.ndarray],
    exp_offsets: np.ndarray,
    tok_ids: np.ndarray,
    tok_weights: np.ndarray,
    inter_dim: int,
    hidden_dim: int,
) -> np.ndarray:
    """Reference sequential swiglu_q4_k loop in strict ascending expert order."""
    out = np.zeros_like(x, dtype=np.float32)
    for e in range(len(w_gates)):
        p0, p1 = int(exp_offsets[e]), int(exp_offsets[e + 1])
        if p0 == p1:
            continue
        tids = tok_ids[p0:p1]
        tws = tok_weights[p0:p1]
        y = kernels.swiglu_q4_k(x[tids], w_gates[e], w_ups[e], w_downs[e], inter_dim, hidden_dim)
        for j in range(len(tids)):
            out[tids[j]] += y[j] * tws[j]
    return out


def test_moe_swiglu_q4_k_decode_8_experts_0ulp_and_seq_parity():
    inter, hidden = 512, 2048
    n_experts = 8
    rng = np.random.default_rng(4001)
    x = rng.standard_normal((1, hidden)).astype(np.float32)

    w_gates = [make_q4_k_bytes(inter, hidden, seed=100 + e) for e in range(n_experts)]
    w_ups = [make_q4_k_bytes(inter, hidden, seed=200 + e) for e in range(n_experts)]
    w_downs = [make_q4_k_bytes(hidden, inter, seed=300 + e) for e in range(n_experts)]

    exp_offsets = np.arange(n_experts + 1, dtype=np.int32)
    tok_ids = np.zeros(n_experts, dtype=np.int32)
    tok_weights = rng.uniform(0.05, 0.25, n_experts).astype(np.float32)
    tok_weights /= tok_weights.sum()

    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        kernels.set_num_threads(1)
        seq_ref = _sequential_moe_ref(
            x, w_gates, w_ups, w_downs, exp_offsets, tok_ids, tok_weights, inter, hidden
        )
        batched_1t = kernels.moe_swiglu_q4_k(
            x, w_gates, w_ups, w_downs, exp_offsets, tok_ids, tok_weights, inter, hidden
        )
        assert np.array_equal(batched_1t, seq_ref), f"1T batched != seq on ISA={isa}"

        for n_threads in (2, 4):
            kernels.set_num_threads(n_threads)
            got = kernels.moe_swiglu_q4_k(
                x, w_gates, w_ups, w_downs, exp_offsets, tok_ids, tok_weights, inter, hidden
            )
            assert np.array_equal(got, batched_1t), (
                f"moe_swiglu_q4_k T=1 mismatch ISA={isa} threads={n_threads}"
            )

    # 1-D input shape convenience
    got_1d = kernels.moe_swiglu_q4_k(
        x[0], w_gates, w_ups, w_downs, exp_offsets, tok_ids, tok_weights, inter, hidden
    )
    assert got_1d.shape == (hidden,)
    assert np.array_equal(got_1d, got[0])


def test_moe_swiglu_q4_k_prefill_uneven_12_experts_0ulp_and_seq_parity():
    inter, hidden = 512, 2048
    T, n_experts, top_k = 16, 12, 4
    rng = np.random.default_rng(4002)
    x = rng.standard_normal((T, hidden)).astype(np.float32)

    w_gates = [make_q4_k_bytes(inter, hidden, seed=400 + e) for e in range(n_experts)]
    w_ups = [make_q4_k_bytes(inter, hidden, seed=500 + e) for e in range(n_experts)]
    w_downs = [make_q4_k_bytes(hidden, inter, seed=600 + e) for e in range(n_experts)]

    # Skewed routing so experts have uneven token counts (including 0, 1, and many tokens)
    probs = np.array([0.25, 0.20, 0.15, 0.10, 0.08, 0.07, 0.06, 0.04, 0.03, 0.02, 0.0, 0.0])
    idx = np.empty((T, top_k), dtype=np.int32)
    weights = np.empty((T, top_k), dtype=np.float32)
    for t in range(T):
        chosen = rng.choice(n_experts, size=top_k, replace=False, p=probs)
        idx[t] = chosen
        w = rng.uniform(0.1, 1.0, top_k).astype(np.float32)
        weights[t] = w / w.sum()

    # Build CSR with all 12 experts (including empty ones at the end!)
    tok_ids_list: list[int] = []
    tok_w_list: list[float] = []
    offsets = [0]
    for e in range(n_experts):
        ts, slots = np.nonzero(idx == e)
        for ti, si in zip(ts, slots):
            tok_ids_list.append(int(ti))
            tok_w_list.append(float(weights[ti, si]))
        offsets.append(len(tok_ids_list))

    exp_offsets = np.array(offsets, dtype=np.int32)
    tok_ids = np.array(tok_ids_list, dtype=np.int32)
    tok_weights = np.array(tok_w_list, dtype=np.float32)

    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        kernels.set_num_threads(1)
        seq_ref = _sequential_moe_ref(
            x, w_gates, w_ups, w_downs, exp_offsets, tok_ids, tok_weights, inter, hidden
        )
        batched_1t = kernels.moe_swiglu_q4_k(
            x, w_gates, w_ups, w_downs, exp_offsets, tok_ids, tok_weights, inter, hidden
        )
        assert np.array_equal(batched_1t, seq_ref), f"T=16 1T batched != seq on ISA={isa}"

        for n_threads in (2, 4):
            kernels.set_num_threads(n_threads)
            got = kernels.moe_swiglu_q4_k(
                x, w_gates, w_ups, w_downs, exp_offsets, tok_ids, tok_weights, inter, hidden
            )
            assert np.array_equal(got, batched_1t), (
                f"moe_swiglu_q4_k T=16 mismatch ISA={isa} threads={n_threads}"
            )


@pytest.mark.parametrize("T", [1, 5])
def test_moe_swiglu_q4_k_single_expert_and_edge_cases(T):
    inter, hidden = 256, 512
    rng = np.random.default_rng(4003 + T)
    x = rng.standard_normal((T, hidden)).astype(np.float32)

    wg = [make_q4_k_bytes(inter, hidden, seed=1)]
    wu = [make_q4_k_bytes(inter, hidden, seed=2)]
    wd = [make_q4_k_bytes(hidden, inter, seed=3)]

    exp_offsets = np.array([0, T], dtype=np.int32)
    tok_ids = np.arange(T, dtype=np.int32)
    tok_weights = rng.uniform(0.2, 0.8, T).astype(np.float32)

    kernels.set_num_threads(1)
    seq_ref = _sequential_moe_ref(x, wg, wu, wd, exp_offsets, tok_ids, tok_weights, inter, hidden)
    got_1t = kernels.moe_swiglu_q4_k(x, wg, wu, wd, exp_offsets, tok_ids, tok_weights, inter, hidden)
    assert np.array_equal(got_1t, seq_ref)

    for n_threads in (2, 4):
        kernels.set_num_threads(n_threads)
        got = kernels.moe_swiglu_q4_k(x, wg, wu, wd, exp_offsets, tok_ids, tok_weights, inter, hidden)
        assert np.array_equal(got, got_1t)

    # Zero active experts -> exact zeros
    empty_out = kernels.moe_swiglu_q4_k(
        x, [], [], [], np.array([0], dtype=np.int32),
        np.array([], dtype=np.int32), np.array([], dtype=np.float32),
        inter, hidden,
    )
    assert np.array_equal(empty_out, np.zeros((T, hidden), dtype=np.float32))

    # Validation errors
    with pytest.raises(ValueError):
        kernels.moe_swiglu_q4_k(
            x, wg, wu, wd, np.array([0, 1], dtype=np.int32),
            np.array([T], dtype=np.int32), np.array([1.0], dtype=np.float32),
            inter, hidden,
        )
    with pytest.raises(ValueError):
        kernels.moe_swiglu_q4_k(
            x, wg, wu, wd, np.array([1, 1], dtype=np.int32),
            np.array([0], dtype=np.int32), np.array([1.0], dtype=np.float32),
            inter, hidden,
        )


def test_moe_block_end_to_end_weightstore_opt_a_b_c(tmp_path, monkeypatch):
    """Verify Opt A (Q8_0 shared expert) + Opt B (OpenMP batched MoE) + Opt C (bulk pread)
    work together on a real GGUF file with WeightStore, with 0-ULP thread determinism and
    bit-exact QWEN4_DISABLE_KERNELS=1 fallback to NumPy float32."""
    hidden, inter, n_experts, top_k = 512, 256, 12, 4
    rng = np.random.default_rng(777)

    # Shared expert in Q8_0 (Opt A), routed experts in Q4_K (Opt B + C), gates in F32
    sh_g = make_q8_0_bytes(inter, hidden, seed=1)
    sh_u = make_q8_0_bytes(inter, hidden, seed=2)
    sh_d = make_q8_0_bytes(hidden, inter, seed=3)
    sh_gate_inp = rng.standard_normal(hidden).astype(np.float32) * 0.1
    router_w = rng.standard_normal((n_experts, hidden)).astype(np.float32) * 0.1

    exp_g = b"".join(
        make_q4_k_bytes(inter, hidden, seed=10 + e, d_scale=0.002, dmin_scale=0.015).tobytes()
        for e in range(n_experts)
    )
    exp_u = b"".join(
        make_q4_k_bytes(inter, hidden, seed=40 + e, d_scale=0.002, dmin_scale=0.015).tobytes()
        for e in range(n_experts)
    )
    exp_d = b"".join(
        make_q4_k_bytes(hidden, inter, seed=70 + e, d_scale=0.002, dmin_scale=0.015).tobytes()
        for e in range(n_experts)
    )

    p = "blk.0."
    gguf_path = _write_gguf(
        tmp_path / "moe_abc.gguf",
        [
            (p + "ffn_gate_shexp.weight", (hidden, inter), "Q8_0", sh_g.tobytes()),
            (p + "ffn_up_shexp.weight", (hidden, inter), "Q8_0", sh_u.tobytes()),
            (p + "ffn_down_shexp.weight", (inter, hidden), "Q8_0", sh_d.tobytes()),
            (p + "ffn_gate_inp_shexp.weight", (hidden,), "F32", sh_gate_inp.tobytes()),
            (p + "ffn_gate_inp.weight", (hidden, n_experts), "F32", router_w.tobytes()),
            (p + "ffn_gate_exps.weight", (hidden, inter, n_experts), "Q4_K", exp_g),
            (p + "ffn_up_exps.weight", (hidden, inter, n_experts), "Q4_K", exp_u),
            (p + "ffn_down_exps.weight", (inter, hidden, n_experts), "Q4_K", exp_d),
        ],
    )

    with GGUFModel(str(gguf_path)) as model:
        store = WeightStore(model, quantized_dense=True)
        assert p + "ffn_gate_shexp.weight" in store.packed
        assert p + "ffn_up_shexp.weight" in store.packed
        assert p + "ffn_down_shexp.weight" in store.packed
        for T in (1, 8):
            x = rng.standard_normal((T, hidden)).astype(np.float32)

            # Reference pure NumPy float32 path (use_kernels=False)
            ref_f32 = layers.moe_block(x, 0, store, top_k=top_k, use_kernels=False)

            # QWEN4_DISABLE_KERNELS=1 must match pure NumPy float32 bit-for-bit
            monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
            got_disabled = layers.moe_block(x, 0, store, top_k=top_k, use_kernels=True)
            assert np.array_equal(got_disabled, ref_f32)
            monkeypatch.delenv("QWEN4_DISABLE_KERNELS")

            # Multi-threaded fused path: 0-ULP deterministic across 1, 2, 4 threads
            kernels.set_num_threads(1)
            out_1t = layers.moe_block(x, 0, store, top_k=top_k, use_kernels=True)
            for n_threads in (2, 4):
                kernels.set_num_threads(n_threads)
                out_nt = layers.moe_block(x, 0, store, top_k=top_k, use_kernels=True)
                assert np.array_equal(out_nt, out_1t), f"moe_block T={T} mismatch at threads={n_threads}"

            # Accuracy against float32 dequantized reference
            assert _rel_l2(out_1t, ref_f32) < 2e-2
            assert _cosine(out_1t, ref_f32) > 0.9998


def _deltanet_recurrence_numpy(q, k, v, beta, decay, s_in):
    t, nk, dk = q.shape
    nv = v.shape[1]
    q_tiled = np.tile(q, (1, nv // nk, 1))
    k_tiled = np.tile(k, (1, nv // nk, 1))
    s = s_in.copy()
    out = np.empty((t, nv, dk), dtype=np.float32)
    for step in range(t):
        s *= decay[step][:, None, None]
        kv_mem = np.einsum("hk,hkv->hv", k_tiled[step], s)
        delta = (v[step] - kv_mem) * beta[step][:, None]
        s += k_tiled[step][:, :, None] * delta[:, None, :]
        out[step] = np.einsum("hk,hkv->hv", q_tiled[step], s)
    return out, s


@pytest.mark.parametrize("T,nk,nv,dk", [
    (1, 16, 32, 128),    # Qwen4 decode exact shape (hits AVX-512 dk==128 fast path)
    (8, 16, 32, 128),    # Qwen4 prefill exact shape
    (5, 4, 8, 37),       # non-multiple-of-16 head_dim (scalar tail)
    (3, 4, 4, 16),       # nk == nv
])
def test_deltanet_recurrence_accuracy_isa_and_determinism(T, nk, nv, dk):
    """Fused C/OpenMP DeltaNet recurrence matches NumPy reference across all ISAs
    and is 0-ULP deterministic across thread counts 1, 2, 4 without mutating s_in."""
    rng = np.random.default_rng(1000 + T + nv + dk)
    q = (rng.standard_normal((T, nk, dk)) * 0.1).astype(np.float32)
    k = (rng.standard_normal((T, nk, dk)) * 0.1).astype(np.float32)
    v = (rng.standard_normal((T, nv, dk)) * 0.5).astype(np.float32)
    beta = rng.uniform(0.05, 0.95, (T, nv)).astype(np.float32)
    decay = rng.uniform(0.7, 0.99, (T, nv)).astype(np.float32)
    s_in = (rng.standard_normal((nv, dk, dk)) * 0.2).astype(np.float32)
    s_in_copy = s_in.copy()

    ref_out, ref_s = _deltanet_recurrence_numpy(q, k, v, beta, decay, s_in)

    for isa in kernels.available_isas():
        kernels.set_isa(isa)
        kernels.set_num_threads(1)
        out_1t, s_1t = kernels.deltanet_recurrence(q, k, v, beta, decay, s_in)
        assert np.array_equal(s_in, s_in_copy), "s_in must not be mutated"
        assert _rel_l2(out_1t, ref_out) < 1e-5, f"ISA={isa} out rel_l2={_rel_l2(out_1t, ref_out)}"
        assert _rel_l2(s_1t, ref_s) < 1e-5, f"ISA={isa} state rel_l2={_rel_l2(s_1t, ref_s)}"

        for n_threads in (2, 4):
            kernels.set_num_threads(n_threads)
            out_nt, s_nt = kernels.deltanet_recurrence(q, k, v, beta, decay, s_in)
            assert np.array_equal(out_nt, out_1t), f"ISA={isa} T={T} out mismatch at {n_threads}T"
            assert np.array_equal(s_nt, s_1t), f"ISA={isa} T={T} state mismatch at {n_threads}T"


def test_deltanet_split_prompt_and_disable_kernels(monkeypatch):
    """Split prompt equals whole prompt in C/OpenMP DeltaNet, and QWEN4_DISABLE_KERNELS=1
    falls back to the pure NumPy recurrence."""
    from qwen4.config import Qwen4Config
    from qwen4.deltanet import deltanet

    cfg = Qwen4Config(
        hidden_size=256,
        ssm_qk_heads=4,
        ssm_v_heads=8,
        ssm_head_dim=32,
        ssm_inner_size=256,
        ssm_conv_kernel=4,
    )
    rng = np.random.default_rng(777)
    p = "blk.0."
    w_dict = {
        p + "attn_qkv_gate.weight": (rng.standard_normal((128 + 128 + 256 + 256, 256)) * 0.05).astype(np.float32),
        p + "ssm_beta_alpha.weight": (rng.standard_normal((16, 256)) * 0.05).astype(np.float32),
        p + "ssm_a": -np.exp(rng.standard_normal(8) * 0.5).astype(np.float32),
        p + "ssm_dt.bias": (rng.standard_normal(8) * 0.5).astype(np.float32),
        p + "ssm_conv1d.weight": (rng.standard_normal((512, 4)) * 0.3).astype(np.float32),
        p + "ssm_norm.weight": (1.0 + rng.standard_normal(32) * 0.1).astype(np.float32),
        p + "ssm_out.weight": (rng.standard_normal((256, 256)) * 0.05).astype(np.float32),
    }

    class _W:
        def get(self, name):
            return w_dict[name]

    x = rng.standard_normal((9, 256)).astype(np.float32)

    kernels.set_num_threads(4)
    whole, s_whole = deltanet(x, 0, _W(), None, cfg)
    y_a, st = deltanet(x[:3], 0, _W(), None, cfg)
    y_b, s_split = deltanet(x[3:], 0, _W(), st, cfg)
    assert _rel_l2(np.concatenate([y_a, y_b], axis=0), whole) < 1e-5
    assert _rel_l2(s_split.ssm, s_whole.ssm) < 1e-5

    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    ref_whole, ref_s = deltanet(x, 0, _W(), None, cfg)
    assert _rel_l2(whole, ref_whole) < 1e-5
    assert _rel_l2(s_whole.ssm, ref_s.ssm) < 1e-5

