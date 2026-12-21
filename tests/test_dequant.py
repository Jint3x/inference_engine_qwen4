"""Tests for qwen4/dequant.py and qwen4/weights.py.

Every value is compared bit for bit with the `gguf` package's reference,
`gguf.quants.dequantize`: the float32 bit patterns must be equal, so NaNs (and
their payloads) and signed zeros must match too. A few blocks are also checked
against a line-for-line Python copy of llama.cpp's C dequantizers.

Real-file tests skip when the model is missing (QWEN4_MODEL_DIR). The default
run samples a few blocks of every tensor; QWEN4_SLOW=1 adds a larger sweep.
Never dequantize the big tensors whole here: the experts, the engram table and
the two vocab matrices are 2-82 GB each as float32.
"""
import gc
import os

import numpy as np
import pytest

from qwen4 import dequant
from qwen4.dequant import BLOCK_DTYPES, BLOCK_LEN, dequantize
from qwen4.gguf import GGUFModel
from qwen4.weights import (DEFAULT_BUDGET, ENGRAM, OUTPUT, PRIORITY, TOKEN_EMBD,
                           WeightStore, kind, load_order)

gguf = pytest.importorskip("gguf")
quants, GGMLQuantizationType = gguf.quants, gguf.GGMLQuantizationType

MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", "/home/user/models/qwen4-35b-a3b-q4_k_m")
FIRST = os.path.join(MODEL_DIR, "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
need_model = pytest.mark.skipif(not os.path.exists(FIRST), reason="model files not found")
slow = pytest.mark.skipif(os.environ.get("QWEN4_SLOW") != "1", reason="set QWEN4_SLOW=1")

TYPES = ["F32", "F16", "BF16", "Q8_0", "Q4_K", "IQ4_NL"]
QUANTIZED = ["Q8_0", "Q4_K", "IQ4_NL"]


# ------------------------------------------------------------------- helpers

def reference(raw, type_name):
    """gguf-py's dequantization of a run of whole blocks, flat float32."""
    b = np.frombuffer(memoryview(raw).cast("B"), dtype=np.uint8).reshape(1, -1)
    with np.errstate(all="ignore"):
        return quants.dequantize(b, GGMLQuantizationType[type_name]).reshape(-1)


def ours(raw, type_name):
    """Our dequantization of the same run of blocks, flat."""
    n_blocks = memoryview(raw).nbytes // BLOCK_DTYPES[type_name].itemsize
    with np.errstate(all="ignore"):
        return dequantize(raw, type_name, (BLOCK_LEN[type_name], n_blocks)).reshape(-1)


def assert_same(a, b, where=""):
    """Same shape and the same float32 bit patterns."""
    assert a.dtype == b.dtype == np.float32, where
    assert a.shape == b.shape, where
    a, b = np.ascontiguousarray(a).view(np.uint32), np.ascontiguousarray(b).view(np.uint32)
    assert np.array_equal(a, b), f"{where}: {np.count_nonzero(a != b)} of {a.size} values differ"


def block_ranges(t, count, length, rng=None):
    """Byte ranges of `length` blocks: start, middle, end, plus `count` random ones."""
    nb = BLOCK_DTYPES[t.type_name].itemsize
    n = t.nbytes // nb
    length = min(length, n)
    starts = [0, (n - length) // 2, n - length]
    if rng is not None:
        starts += list(rng.integers(0, n - length + 1, count))
    return [(s * nb, (s + length) * nb) for s in starts]


@pytest.fixture(scope="module")
def model():
    if not os.path.exists(FIRST):
        pytest.skip("model files not found")
    with GGUFModel(FIRST) as m:
        yield m


# ------------------------------------------------------ random bytes, no model

# f16 bit patterns for scales: ±0, subnormals, smallest normal, ±max, ±inf,
# quiet / signalling / negative NaN, 1.0.
SPECIAL_F16 = np.array([0x0000, 0x8000, 0x0001, 0x03FF, 0x8001, 0x0400, 0x7BFF, 0xFBFF,
                        0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFFFF, 0x3C00], dtype="<u2")
SPECIAL_BF16 = np.array([0x0000, 0x8000, 0x0001, 0x007F, 0x0080, 0x7F7F, 0x7F80, 0xFF80,
                         0x7FC0, 0x7F81, 0xFFFF, 0x3F80], dtype="<u2")


def random_blocks(type_name, n_blocks, seed):
    """Random block bytes; the first blocks get special scale values."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (n_blocks, BLOCK_DTYPES[type_name].itemsize), dtype=np.uint8)
    k = len(SPECIAL_F16)
    if type_name == "Q4_K":                        # every special d with every special dmin
        b[:k * k, 0:2] = np.repeat(SPECIAL_F16, k).view(np.uint8).reshape(-1, 2)
        b[:k * k, 2:4] = np.tile(SPECIAL_F16, k).view(np.uint8).reshape(-1, 2)
    elif type_name in ("Q8_0", "IQ4_NL"):
        b[:k, 0:2] = SPECIAL_F16.view(np.uint8).reshape(-1, 2)
    elif type_name == "F16":
        b[:k] = SPECIAL_F16.view(np.uint8).reshape(-1, 2)
    elif type_name == "BF16":
        b[:len(SPECIAL_BF16)] = SPECIAL_BF16.view(np.uint8).reshape(-1, 2)
    return b


@pytest.mark.parametrize("type_name", TYPES)
def test_random_blocks(type_name):
    n = 20_000 if BLOCK_LEN[type_name] == 1 else 4_000
    for seed in range(3):
        raw = random_blocks(type_name, n, seed)
        assert_same(ours(raw, type_name), reference(raw, type_name))


def test_random_blocks_hit_special_values():
    """The random tests really do produce NaN, inf, subnormal and signed-zero weights."""
    w = ours(random_blocks("Q4_K", 4_000, 0), "Q4_K")
    assert np.isnan(w).any() and np.isinf(w).any()
    assert np.signbit(w[w == 0]).any() and (~np.signbit(w[w == 0])).any()
    w = ours(random_blocks("Q8_0", 4_000, 0), "Q8_0")              # w = d*q with |q| >= 1, so
    assert ((w != 0) & (np.abs(w) < 2.0**-14)).any()               # tiny w means a subnormal d


# Line-for-line copies of llama.cpp's ggml-quants.c, one block, one weight at a
# time, with numpy float32 scalars so every operation rounds as in C.

def _f16(two_bytes):
    return np.frombuffer(two_bytes, dtype="<f2")[0].astype(np.float32)


def c_q8_0(block):
    d = _f16(block[0:2])
    qs = np.frombuffer(block[2:34], dtype=np.int8)
    return [np.float32(qs[j]) * d for j in range(32)]


def c_iq4_nl(block):
    kvalues = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    d, qs, y = _f16(block[0:2]), block[2:18], [None] * 32
    for j in range(16):
        y[j] = d * np.float32(kvalues[qs[j] & 0xF])
        y[j + 16] = d * np.float32(kvalues[qs[j] >> 4])
    return y


def c_q4_k(block):
    d, dmin = _f16(block[0:2]), _f16(block[2:4])
    scales, q = block[4:16], block[16:144]

    def get_scale_min_k4(j):
        if j < 4:
            return scales[j] & 63, scales[j + 4] & 63
        return ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
                (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))

    y, i, is_ = [], 0, 0
    for _ in range(0, 256, 64):
        sc, m = get_scale_min_k4(is_)
        d1, m1 = d * np.float32(sc), dmin * np.float32(m)
        sc, m = get_scale_min_k4(is_ + 1)
        d2, m2 = d * np.float32(sc), dmin * np.float32(m)
        y += [d1 * np.float32(q[i + l] & 0xF) - m1 for l in range(32)]
        y += [d2 * np.float32(q[i + l] >> 4) - m2 for l in range(32)]
        i, is_ = i + 32, is_ + 2
    return y


@pytest.mark.parametrize("type_name, c_version", [("Q8_0", c_q8_0), ("IQ4_NL", c_iq4_nl),
                                                  ("Q4_K", c_q4_k)])
def test_matches_llama_cpp_c_code(type_name, c_version):
    blocks = random_blocks(type_name, 300, seed=7)            # special scales, then random ones
    for block in blocks:
        with np.errstate(all="ignore"):
            expected = np.array(c_version(bytes(block)), dtype=np.float32)
        assert_same(ours(block, type_name), expected)


@pytest.mark.parametrize("type_name", ["Q8_0", "BF16", "F16"])
def test_round_trip_with_gguf_quantizer(type_name):
    """Quantize with gguf-py, dequantize with both. (gguf 0.19 has no Q4_K or IQ4_NL quantizer.)"""
    rng = np.random.default_rng(1)
    data = (rng.standard_normal((64, 512)) * rng.uniform(1e-3, 10, (64, 1))).astype(np.float32)
    q = quants.quantize(data, GGMLQuantizationType[type_name])
    w = dequantize(q, type_name, (512, 64))
    assert_same(w, quants.dequantize(q, GGMLQuantizationType[type_name]))
    assert np.allclose(w, data, rtol=1e-2, atol=np.abs(data).max() / 100)


def test_shape_and_dims_order():
    # F32 dims (3, 2): 2 rows of 3, row-major.
    w = dequantize(np.arange(6, dtype=np.float32).tobytes(), "F32", (3, 2))
    assert w.shape == (2, 3) and np.array_equal(w, [[0, 1, 2], [3, 4, 5]])
    # Q8_0 dims (64, 3): 3 rows of 2 blocks each, blocks stored row after row.
    b = np.zeros((6, 34), dtype=np.uint8)
    b[:, 0:2] = np.array([0x3C00], dtype="<u2").view(np.uint8)     # d = 1.0
    q = np.arange(6 * 32) % 200 - 100
    b[:, 2:] = q.astype(np.int8).view(np.uint8).reshape(6, 32)
    w = dequantize(b, "Q8_0", (64, 3))
    assert w.shape == (3, 64) and np.array_equal(w, q.reshape(3, 64))
    # 1-D and 3-D tensors, and memoryview / bytes inputs.
    assert dequantize(memoryview(b.tobytes()), "Q8_0", (192,)).shape == (192,)
    assert dequantize(bytes(b), "Q8_0", (32, 2, 3)).shape == (3, 2, 32)


def test_iq4_nl_nibble_order():
    b = np.zeros(18, dtype=np.uint8)
    b[0:2] = np.array([0x3C00], dtype="<u2").view(np.uint8)        # d = 1.0
    b[2] = 0x5A                                                    # low nibble 0xA, high 0x5
    w = dequantize(b, "IQ4_NL", (32,))
    assert w[0] == 25 and w[16] == -35                             # T[10], T[5]
    assert (w[1:16] == -127).all() and (w[17:] == -127).all()      # T[0]


def test_q4_k_scale_unpacking():
    """Sub-block j gets scale j, min j, so weight q=1 of sub-block j is d*sc_j - dmin*m_j."""
    sc = np.array([1, 2, 3, 63, 17, 33, 48, 63])
    mn = np.array([5, 0, 62, 1, 40, 9, 63, 21])
    s = np.zeros(12, dtype=np.int64)                               # pack as llama.cpp does
    s[0:4] = sc[:4] | (sc[4:] >> 4) << 6
    s[4:8] = mn[:4] | (mn[4:] >> 4) << 6
    s[8:12] = (sc[4:] & 0xF) | (mn[4:] & 0xF) << 4
    b = np.zeros(144, dtype=np.uint8)
    b[0:4] = np.array([0x3C00, 0x3800], dtype="<u2").view(np.uint8)   # d = 1, dmin = 0.5
    b[4:16] = s
    b[16:] = 0x21                                                  # low nibble 1, high nibble 2
    w = dequantize(b, "Q4_K", (256,)).reshape(8, 32)
    q = np.array([1, 2] * 4)[:, None]                              # even sub-blocks: low nibbles
    assert np.array_equal(w, np.broadcast_to(sc[:, None] * q - 0.5 * mn[:, None], (8, 32)))


@pytest.mark.parametrize("args, error, message", [
    ((b"", "Q5_K", (32,)), ValueError, "unsupported tensor type 'Q5_K'"),
    ((b"\0" * 33, "Q8_0", (32,)), ValueError, "needs 34 bytes, got 33"),
    ((b"\0" * 144, "Q4_K", (256, 2)), ValueError, "needs 288 bytes"),
    ((b"\0" * 34, "Q8_0", (16, 2)), ValueError, "not a whole number of Q8_0 blocks"),
    ((b"\0" * 8, "F32", (4,)), ValueError, "needs 16 bytes"),
])
def test_bad_input_is_rejected(args, error, message):
    with pytest.raises(error, match=message):
        dequantize(*args)


def test_take_rows_bounds():
    raw = np.zeros((4, 34), dtype=np.uint8)
    assert dequant.take_rows(raw, "Q8_0", (32, 4), [[3, 0]]).shape == (1, 2, 32)
    for ids, error in [([-1], IndexError), ([4], IndexError), ([1.0], TypeError)]:
        with pytest.raises(error):
            dequant.take_rows(raw, "Q8_0", (32, 4), ids)
    with pytest.raises(ValueError, match="needs 136 bytes"):
        dequant.take_rows(raw[:3], "Q8_0", (32, 4), [0])
    with pytest.raises(ValueError, match="2-D"):
        dequant.take_rows(raw, "Q8_0", (32, 2, 2), [0])


# ---------------------------------------------------------------- real tensors

@need_model
def test_blocks_of_every_tensor(model):
    """Start, middle and end of all 882 tensors (every type, both data shards)."""
    for name, t in model.tensors.items():
        raw = model.raw(name)
        length = 512 if BLOCK_LEN[t.type_name] == 1 else 16
        for a, b in block_ranges(t, 0, length):
            assert_same(ours(raw[a:b], t.type_name), reference(raw[a:b], t.type_name), name)


@need_model
def test_small_tensors_whole(model):
    """All F32 and BF16 tensors, and every Q8_0 tensor up to 2.5 MB, completely."""
    names = [n for n, t in model.tensors.items()
             if t.type_name in ("F32", "BF16") or (t.type_name == "Q8_0" and t.nbytes <= 2_500_000)]
    assert len(names) == 324 + 133 + 220
    for name in names:
        t = model.tensors[name]
        w = dequant.dequantize_tensor(model, name)
        assert w.shape == t.shape
        assert_same(w, reference(model.raw(name), t.type_name).reshape(t.shape))


@need_model
@pytest.mark.parametrize("name, e", [("blk.0.ffn_gate_exps.weight", 0),
                                     ("blk.0.ffn_down_exps.weight", 137),
                                     ("blk.39.ffn_up_exps.weight", 255)])  # shards 2, 2, 3
def test_expert_slice(model, name, e):
    t = model.tensors[name]
    w = dequant.expert(model, name, e)
    assert w.shape == t.shape[1:]
    # Compare with the reference on a region that also holds the neighbouring experts.
    per = t.nbytes // t.dims[2]
    lo, hi = max(e - 1, 0), min(e + 2, t.dims[2])
    region = reference(model.raw(name)[lo * per:hi * per], "Q4_K").reshape(hi - lo, *t.shape[1:])
    assert_same(w, region[e - lo])


def ref_rows(model, name, ids):
    """Reference rows, each dequantized from a region of 3 rows around it."""
    t = model.tensors[name]
    nb = dequant.row_nbytes(t.type_name, t.dims[0])
    out = []
    for i in np.ravel(ids):
        lo, hi = max(i - 1, 0), min(i + 2, t.dims[1])
        region = reference(model.raw(name)[lo * nb:hi * nb], t.type_name).reshape(hi - lo, -1)
        out.append(region[i - lo])
    return np.stack(out).reshape(*np.shape(ids), t.dims[0])


ENGRAM_USED = 160_003_086                  # rows the 16 hash heads can reach; the rest is padding


@need_model
@pytest.mark.parametrize("name, ids", [
    (TOKEN_EMBD, [[0, 1, 248_319], [151_643, 248_046, 12_345]]),
    (ENGRAM, [0, 10_000_019, 99_999_999, ENGRAM_USED - 1, ENGRAM_USED, 160_003_583]),
])
def test_scattered_rows(model, name, ids):
    t = model.tensors[name]
    w = dequant.take_rows(model.raw(name), t.type_name, t.dims, ids)
    assert w.shape == (*np.shape(ids), t.dims[0])
    assert_same(w, ref_rows(model, name, ids))


@need_model
@pytest.mark.parametrize("name, start, stop", [
    (TOKEN_EMBD, 0, 4), (TOKEN_EMBD, 100_000, 100_037), (TOKEN_EMBD, 248_310, 248_320),
    (ENGRAM, 0, 64), (ENGRAM, 80_000_000, 80_000_100), (ENGRAM, 160_003_000, 160_003_584),
    ("blk.3.attn_q.weight", 5, 9), ("blk.0.ffn_gate_inp.weight", 0, 4),       # Q8_0, F32
    ("blk.32.hc_ffn_up.weight", 250, 260),                                        # BF16
])
def test_row_ranges(model, name, start, stop):
    t = model.tensors[name]
    w = dequant.rows(model, name, start, stop)
    assert w.shape == (stop - start, t.dims[0])
    nb = dequant.row_nbytes(t.type_name, t.dims[0])
    lo, hi = max(start - 3, 0), min(stop + 3, t.dims[1])       # a slightly larger region
    region = reference(model.raw(name)[lo * nb:hi * nb], t.type_name).reshape(hi - lo, -1)
    assert_same(w, region[start - lo:stop - lo])
    assert_same(w, dequant.take_rows(model.raw(name), t.type_name, t.dims, np.arange(start, stop)))


@need_model
def test_helper_errors(model):
    with pytest.raises(IndexError):
        dequant.rows(model, TOKEN_EMBD, 248_319, 248_321)
    with pytest.raises(IndexError):
        dequant.expert(model, "blk.0.ffn_up_exps.weight", 256)
    with pytest.raises(ValueError, match="2-D"):
        dequant.rows(model, "blk.0.ffn_up_exps.weight", 0, 1)
    with pytest.raises(ValueError, match="3-D"):
        dequant.expert(model, TOKEN_EMBD, 0)


# ------------------------------------------------------------------ WeightStore

def check_store(model, store, rng):
    """Budget, priority order, and results identical to plain dequantization."""
    order = load_order(model)
    assert [PRIORITY.index(kind(n)) for n in order] == sorted(PRIORITY.index(kind(n)) for n in order)
    flags = [n in store.resident for n in order]
    k = flags.count(True)
    assert flags == [True] * k + [False] * (len(order) - k)         # a prefix of the order
    assert store.resident_bytes <= store.budget
    if k < len(order):                                              # and as long as it could be
        assert store.resident_bytes + 4 * model.tensors[order[k]].n_elements > store.budget
    assert set(store.packed) == set(order[k:]) | {TOKEN_EMBD}       # experts, engram: neither

    # Same values whatever the budget: the boundary, a sample of each group, 1-D tensors.
    names = set(order[max(k - 2, 0):k + 2]) | {order[0], order[-1], "output_hc_norm.weight",
                                               "blk.0.ssm_a", "blk.39.attn_q.weight"}
    names |= set(rng.choice(order, 12, replace=False))
    for name in sorted(names):
        expected = dequant.dequantize_tensor(model, name)
        assert_same(store.get(name), expected)
        if expected.ndim == 2:
            ids = rng.integers(0, expected.shape[0], (2, 3))
            assert_same(store.rows(name, ids), expected[ids])
    ids = np.array([[7, 248_319], [151_643, 0]])
    assert_same(store.rows(TOKEN_EMBD, ids), ref_rows(model, TOKEN_EMBD, ids))
    assert_same(store.rows(ENGRAM, [ENGRAM_USED + 5]), ref_rows(model, ENGRAM, [ENGRAM_USED + 5]))
    assert_same(store.expert("blk.5.ffn_down_exps.weight", 17),
                dequant.expert(model, "blk.5.ffn_down_exps.weight", 17))
    assert "budget" in store.report()


@need_model
@pytest.mark.parametrize("budget", [0, 300_000_000, 1_500_000_000])
def test_weight_store(model, budget):
    store = WeightStore(model, budget, quantized_dense=False)
    try:
        check_store(model, store, np.random.default_rng(budget))
        if budget == 0:
            assert not store.resident
        with pytest.raises(ValueError, match="routed_expert"):
            store.get("blk.0.ffn_gate_exps.weight")
        with pytest.raises(ValueError, match="token_embd"):
            store.get(TOKEN_EMBD)
        with pytest.raises(ValueError, match="not a routed expert"):
            store.expert(OUTPUT, 0)
        with pytest.raises(ValueError, match="2-D"):
            store.rows("blk.0.ssm_dt.bias", [0])
        resident = next(iter(store.resident.values()), None)
        if resident is not None:
            assert not resident.flags.writeable
    finally:
        del store
        gc.collect()


def test_kind():
    assert kind("blk.3.ffn_gate_exps.weight") == "routed_expert"
    assert kind("blk.3.ffn_gate_shexp.weight") == "shared_expert"
    assert kind("blk.3.ffn_gate_inp_shexp.weight") == "shared_expert"
    assert kind("blk.3.ffn_gate_inp.weight") == "dense"
    assert kind(OUTPUT) == "output" and kind(TOKEN_EMBD) == "token_embd" and kind(ENGRAM) == "engram"


# ----------------------------------------------------------- slow sweep (QWEN4_SLOW=1)

@slow
@need_model
def test_slow_every_dense_tensor_completely(model):
    """Every byte of every tensor except the routed experts and the engram table (~3.3 GB),
    in pieces of at most 8 MB so memory stays small."""
    piece = 8 << 20
    for name, t in model.tensors.items():
        if kind(name) in ("routed_expert", "engram"):
            continue
        nb = BLOCK_DTYPES[t.type_name].itemsize
        step = piece // nb * nb
        raw = model.raw(name)
        for a in range(0, t.nbytes, step):
            chunk = raw[a:a + step]
            assert_same(ours(chunk, t.type_name), reference(chunk, t.type_name), name)


@slow
@need_model
def test_slow_experts_and_engram(model):
    """4 random experts of each of the 120 expert tensors; 32 random 1024-row ranges and
    1,000 scattered rows of the engram table. (Bytes never read before come off this
    machine's disk slowly, ~30-150 ms per random read, so the sample stays modest.)"""
    rng = np.random.default_rng(2026)
    for name, t in model.tensors.items():
        if kind(name) != "routed_expert":
            continue
        per = t.nbytes // t.dims[2]
        for e in rng.choice(t.dims[2], 4, replace=False):
            expected = reference(model.raw(name)[e * per:(e + 1) * per], "Q4_K")
            assert_same(dequant.expert(model, name, int(e)), expected.reshape(t.shape[1:]))
    t = model.tensors[ENGRAM]
    for start in rng.integers(0, t.dims[1] - 1024, 32):
        nb = dequant.row_nbytes("IQ4_NL", 128)
        expected = reference(model.raw(ENGRAM)[start * nb:(start + 1024) * nb], "IQ4_NL")
        assert_same(dequant.rows(model, ENGRAM, start, start + 1024), expected.reshape(1024, 128))
    ids = rng.integers(0, t.dims[1], 1_000)
    got = dequant.take_rows(model.raw(ENGRAM), "IQ4_NL", t.dims, ids)
    assert_same(got, ref_rows(model, ENGRAM, ids))


@slow
@need_model
def test_slow_weight_store_default_budget(model):
    store = WeightStore(model, DEFAULT_BUDGET, quantized_dense=False)
    try:
        check_store(model, store, np.random.default_rng(10))
        assert OUTPUT in store.resident                            # everything fits in 10 GB
    finally:
        del store
        gc.collect()
