"""Tests for explicit bulk & parallel disk I/O (os.pread / MADV_WILLNEED).

Covers:
  1. GGUFModel per-shard FDs, pread / pread_into / pread_ranges / pread_batch,
     short reads, coalescing, sorted offsets, multi-shard batching, MADV_WILLNEED,
     and FD/pool cleanup (including partial-load failure).
  2. Bit-exactness (0 ULP, uint32 view equality) of WeightStore.rows() and
     OnDemandWeights.rows() via deduplicated sorted pread on IQ4_NL, Q8_0, and F32,
     plus spy checks verifying deduplication, coalescing, and sorted offsets.
  3. Bit-exactness of expert(), expert_raw(), and batched fetch_experts_raw()
     on real single- and multi-shard GGUF files and fake in-memory models.
  4. End-to-end moe_block with real GGUFModel + WeightStore/OnDemandWeights under
     both use_kernels=True, use_kernels=False, and QWEN4_DISABLE_KERNELS=1.
"""
from __future__ import annotations

import errno
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from qwen4 import dequant, layers
from qwen4.gguf import GGUFModel, TensorInfo
from qwen4.weights import ENGRAM, TOKEN_EMBD, OnDemandWeights, WeightStore


# ---------------------------------------------------------------- GGUF builder

TYPE_CODES = {"F32": 0, "F16": 1, "Q8_0": 8, "Q4_K": 12, "IQ4_NL": 20, "BF16": 30}


def _pack_str(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(
    path: Path,
    tensors: list[tuple[str, tuple[int, ...], str, bytes]],
    kv: list[tuple[str, int, bytes]] = (),
    alignment: int = 32,
) -> Path:
    """Write a valid GGUF v3 file with aligned tensor payloads."""
    data = bytearray()
    entries = []
    for name, dims, type_name, payload in tensors:
        pad = (-len(data)) % alignment
        if pad:
            data.extend(b"\0" * pad)
        rel_off = len(data)
        data.extend(payload)
        entries.append((name, dims, TYPE_CODES[type_name], rel_off))

    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(kv)))
    for key, vtype, packed in kv:
        out.extend(_pack_str(key))
        out.extend(struct.pack("<I", vtype))
        out.extend(packed)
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


def write_sharded_gguf(
    tmp_path: Path,
    stem: str,
    shard_tensors: list[list[tuple[str, tuple[int, ...], str, bytes]]],
) -> Path:
    """Write a multi-shard GGUF checkpoint and return the first shard's path."""
    count = len(shard_tensors)
    total = sum(len(s) for s in shard_tensors)
    first = None
    for idx, tensors in enumerate(shard_tensors):
        p = tmp_path / f"{stem}-{idx + 1:05d}-of-{count:05d}.gguf"
        kv = [
            ("split.no", 2, struct.pack("<H", idx)),
            ("split.count", 2, struct.pack("<H", count)),
            ("split.tensors.count", 4, struct.pack("<I", total)),
        ]
        write_gguf(p, tensors, kv=kv)
        if idx == 0:
            first = p
    assert first is not None
    return first


def make_q4_k_bytes(rows: int, cols: int, seed: int = 0,
                    d_scale: float = 0.01, dmin_scale: float = 0.01) -> np.ndarray:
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


def make_quant_table_bytes(
    type_name: str, row_len: int, n_rows: int, seed: int = 0, *, include_special: bool = True
) -> bytes:
    """Random bytes for a 2-D quantized/F32 table, optionally including special bit patterns."""
    rng = np.random.default_rng(seed)
    nb = dequant.row_nbytes(type_name, row_len)
    if type_name == "F32":
        arr = rng.standard_normal((n_rows, row_len)).astype(np.float32)
        # Inject signed zeros, inf, subnormal, and distinct NaN payloads to verify 0-ULP bit preservation
        if include_special and n_rows >= 2 and row_len >= 6:
            bits = arr.view(np.uint32)
            bits[0, :6] = np.array(
                [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC01234, 0x00000001],
                dtype=np.uint32,
            )
        return arr.tobytes()
    raw = rng.integers(0, 256, (n_rows, nb), dtype=np.uint8)
    # Give valid finite f16 scales in most blocks, plus optional special scales (0, -0, NaN, inf)
    block_bytes = dequant.BLOCK_DTYPES[type_name].itemsize
    n_blocks_per_row = nb // block_bytes
    blocks = raw.reshape(n_rows * n_blocks_per_row, block_bytes)
    scales = (rng.uniform(0.01, 2.0, len(blocks))).astype(np.float16)
    blocks[:, 0:2] = scales.view(np.uint8).reshape(-1, 2)
    if include_special and len(blocks) >= 4:
        special = np.array([0x0000, 0x8000, 0x7C00, 0x7E01], dtype="<u2")
        blocks[:4, 0:2] = special.view(np.uint8).reshape(-1, 2)
    return raw.tobytes()


def assert_bit_exact(a: np.ndarray, b: np.ndarray) -> None:
    assert a.dtype == b.dtype == np.float32
    assert a.shape == b.shape
    ua = np.ascontiguousarray(a).view(np.uint32)
    ub = np.ascontiguousarray(b).view(np.uint32)
    assert np.array_equal(ua, ub), f"{np.count_nonzero(ua != ub)} of {ua.size} float32 bit patterns differ"


def _assert_fd_closed(fd: int) -> None:
    with pytest.raises(OSError) as exc:
        os.fstat(fd)
    assert exc.value.errno == errno.EBADF


# ------------------------------------------------ 1. GGUFModel pread & FDs

def test_gguf_pread_and_pread_into_match_raw(tmp_path):
    rng = np.random.default_rng(11)
    payload_a = rng.integers(0, 256, 4096, dtype=np.uint8).tobytes()
    payload_b = rng.integers(0, 256, 34 * 16, dtype=np.uint8).tobytes()
    path = write_gguf(tmp_path / "m.gguf", [
        ("a", (1024,), "F32", payload_a),
        ("b", (32, 16), "Q8_0", payload_b),
    ])

    with GGUFModel(str(path)) as m:
        fds = list(m._fds.values())
        assert len(fds) == 1
        os.fstat(fds[0])  # open while model is open

        raw_a = np.frombuffer(m.raw("a"), dtype=np.uint8)
        raw_b = np.frombuffer(m.raw("b"), dtype=np.uint8)

        # Full, partial, and 0-byte pread
        assert np.array_equal(m.pread("a", 0, len(payload_a)), raw_a)
        assert np.array_equal(m.pread("a", 137, 999), raw_a[137:137 + 999])
        assert np.array_equal(m.pread("b", 34 * 5, 34 * 3), raw_b[34 * 5:34 * 8])
        empty = m.pread("a", 100, 0)
        assert empty.dtype == np.uint8 and empty.size == 0

        # pread_into: bytearray, memoryview, and ndarray targets
        ba = bytearray(512)
        mv_ret = m.pread_into("a", 256, ba)
        assert bytes(mv_ret) == bytes(raw_a[256:768])
        assert bytes(ba) == bytes(raw_a[256:768])

        arr = np.empty(34 * 4, dtype=np.uint8)
        m.pread_into("b", 34 * 2, arr)
        assert np.array_equal(arr, raw_b[34 * 2:34 * 6])

        # 0-byte pread_into
        mv0 = m.pread_into("a", 0, bytearray(0))
        assert mv0.nbytes == 0

        # MADV_WILLNEED on unaligned slice, full tensor, and 0 bytes
        m.advise_willneed("a", 13, 200)
        m.advise_willneed("b")
        m.advise_willneed("a", 0, 0)

        # Bounds checks
        with pytest.raises(ValueError, match="outside tensor size"):
            m.pread("a", -1, 10)
        with pytest.raises(ValueError, match="outside tensor size"):
            m.pread("a", 0, len(payload_a) + 1)
        with pytest.raises(ValueError, match="outside tensor size"):
            m.pread("a", 10, -5)
        with pytest.raises(ValueError, match="outside tensor size"):
            m.pread_into("a", len(payload_a) - 4, bytearray(8))
        with pytest.raises(ValueError, match="outside tensor size"):
            m.advise_willneed("a", len(payload_a) - 4, 8)

    # Context exit closed FD cleanly and double-close is safe
    assert m._fds == {}
    assert m._io_pool is None
    _assert_fd_closed(fds[0])
    m.close()
    with pytest.raises(ValueError, match="closed"):
        m.pread("a", 0, 4)


def test_gguf_short_reads_and_eof(tmp_path, monkeypatch):
    rng = np.random.default_rng(22)
    payload = rng.integers(0, 256, 1024, dtype=np.uint8).tobytes()
    path = write_gguf(tmp_path / "short.gguf", [("w", (256,), "F32", payload)])

    real_pread = os.pread
    call_count = 0

    def short_pread(fd, n, offset):
        nonlocal call_count
        call_count += 1
        return real_pread(fd, min(n, 17), offset)

    with GGUFModel(str(path)) as m:
        monkeypatch.setattr(os, "pread", short_pread)
        got = m.pread("w", 37, 250)
        assert call_count == -(-250 // 17)
        assert np.array_equal(got, np.frombuffer(m.raw("w")[37:287], dtype=np.uint8))

        buf = bytearray(100)
        m.pread_into("w", 500, buf)
        assert bytes(buf) == bytes(m.raw("w")[500:600])

        # Unexpected EOF must raise OSError
        monkeypatch.setattr(os, "pread", lambda fd, n, off: b"")
        with pytest.raises(OSError, match="unexpected EOF"):
            m.pread("w", 0, 16)
        with pytest.raises(OSError, match="unexpected EOF"):
            m.pread_into("w", 0, bytearray(16))


def test_gguf_partial_load_failure_closes_fds(tmp_path, monkeypatch):
    """If shard 2 fails to load, shard 1's FD must be closed (no FD leak)."""
    s1 = tmp_path / "bad-00001-of-00002.gguf"
    s2 = tmp_path / "bad-00002-of-00002.gguf"
    kv1 = [
        ("split.no", 2, struct.pack("<H", 0)),
        ("split.count", 2, struct.pack("<H", 2)),
        ("split.tensors.count", 4, struct.pack("<I", 2)),
    ]
    write_gguf(s1, [("a", (32,), "F32", b"\x01" * 128)], kv=kv1)
    s2.write_bytes(b"NOT_GGUF_DATA_AT_ALL")

    opened_fds: list[int] = []
    real_open = os.open

    def track_open(p, flags, *args):
        fd = real_open(p, flags, *args)
        if str(p) in (str(s1), str(s2)):
            opened_fds.append(fd)
        return fd

    monkeypatch.setattr(os, "open", track_open)
    with pytest.raises(ValueError, match="not a GGUF file"):
        GGUFModel(str(s1))

    assert len(opened_fds) == 2
    for fd in opened_fds:
        _assert_fd_closed(fd)


def test_gguf_pread_ranges_coalescing_sorting_and_multishard(tmp_path, monkeypatch):
    rng = np.random.default_rng(33)
    p1 = rng.integers(0, 256, 8192, dtype=np.uint8).tobytes()
    p2 = rng.integers(0, 256, 4096, dtype=np.uint8).tobytes()
    first = write_sharded_gguf(tmp_path, "multi", [
        [("t1", (2048,), "F32", p1)],
        [("t2", (1024,), "F32", p2)],
    ])

    real_pread = os.pread
    recorded: list[tuple[int, int, int]] = []

    def spy_pread(fd, n, offset):
        recorded.append((fd, offset, n))
        return real_pread(fd, n, offset)

    # Unsorted, duplicate, adjacent, overlapping, contained, and empty ranges
    ranges = [
        (2000, 100),   # 0: standalone
        (100, 50),     # 1: merges with 2, 3, 4 into [100, 220)
        (150, 50),     # 2: adjacent to 1
        (120, 100),    # 3: overlaps 1 & 2, extends to 220
        (130, 10),     # 4: strictly contained in [100, 220)
        (2000, 100),   # 5: exact duplicate of 0
        (500, 0),      # 6: 0-byte range
        (5000, 300),   # 7: standalone
    ]

    with GGUFModel(str(first), io_workers=1) as m:
        raw1 = np.frombuffer(m.raw("t1"), dtype=np.uint8)
        raw2 = np.frombuffer(m.raw("t2"), dtype=np.uint8)

        assert m.pread_ranges("t1", []) == []
        with pytest.raises(KeyError):
            m.pread_ranges("missing", [])

        monkeypatch.setattr(os, "pread", spy_pread)
        got = m.pread_ranges("t1", ranges, parallel=False)
        assert len(got) == len(ranges)
        for arr, (off, nb) in zip(got, ranges):
            assert np.array_equal(arr, raw1[off:off + nb])

        # Only 3 coalesced spans: [100,220), [2000,2100), [5000,5300), in ascending order!
        base = m.tensors["t1"].offset
        assert [(off - base, nb) for _, off, nb in recorded] == [
            (100, 120),
            (2000, 100),
            (5000, 300),
        ]

        # Test coalesce_gap merges nearby spans within gap
        recorded.clear()
        got_gap = m.pread_ranges("t1", [(600, 20), (0, 20), (50, 20)], coalesce_gap=40, parallel=False)
        assert np.array_equal(got_gap[0], raw1[600:620])
        assert np.array_equal(got_gap[1], raw1[0:20])
        assert np.array_equal(got_gap[2], raw1[50:70])
        assert [(off - base, nb) for _, off, nb in recorded] == [(0, 70), (600, 20)]

        # Test max_coalesce_bytes splits large adjacent runs
        recorded.clear()
        adj = [(i * 100, 100) for i in range(6)]
        got_cap = m.pread_ranges("t1", adj, max_coalesce_bytes=250, parallel=False)
        for arr, (off, nb) in zip(got_cap, adj):
            assert np.array_equal(arr, raw1[off:off + nb])
        assert [(off - base, nb) for _, off, nb in recorded] == [(0, 200), (200, 200), (400, 200)]

        # Multi-shard pread_batch sorted by (shard, abs_offset)
        recorded.clear()
        reqs = [
            ("t2", 1000, 128),
            ("t1", 4000, 256),
            ("t2", 100, 64),
            ("t1", 200, 64),
        ]
        got_batch = m.pread_batch(reqs, parallel=False)
        assert np.array_equal(got_batch[0], raw2[1000:1128])
        assert np.array_equal(got_batch[1], raw1[4000:4256])
        assert np.array_equal(got_batch[2], raw2[100:164])
        assert np.array_equal(got_batch[3], raw1[200:264])
        # Verify per-shard monotonic order
        per_fd: dict[int, list[int]] = {}
        for fd, off, _ in recorded:
            per_fd.setdefault(fd, []).append(off)
        assert len(per_fd) == 2
        for offs in per_fd.values():
            assert offs == sorted(offs)

    # Parallel multi-worker stress test across 2 shards
    with GGUFModel(str(first), io_workers=4) as m:
        raw1 = np.frombuffer(m.raw("t1"), dtype=np.uint8)
        raw2 = np.frombuffer(m.raw("t2"), dtype=np.uint8)
        reqs = []
        for i in range(40):
            if i % 2 == 0:
                reqs.append(("t1", int(rng.integers(0, len(p1) - 64)), 64))
            else:
                reqs.append(("t2", int(rng.integers(0, len(p2) - 64)), 64))
        got_par = m.pread_batch(reqs, parallel=True)
        for arr, (name, off, nb) in zip(got_par, reqs):
            ref_raw = raw1 if name == "t1" else raw2
            assert np.array_equal(arr, ref_raw[off:off + nb])
        assert m._io_pool is not None  # thread pool was initialized
    assert m._io_pool is None          # and shut down on close


# -------------------------------------------- 2. rows() deduplicated pread

@pytest.mark.parametrize("type_name,row_len", [
    ("IQ4_NL", 128),
    ("Q8_0", 64),
    ("F32", 32),
])
def test_rows_pread_bit_exact_and_edge_cases(tmp_path, type_name, row_len):
    n_rows = 48
    engram_bytes = make_quant_table_bytes(type_name, row_len, n_rows, seed=101)
    tok_bytes = make_quant_table_bytes("Q8_0", 32, 16, seed=102)
    path = write_gguf(tmp_path / f"rows_{type_name}.gguf", [
        (TOKEN_EMBD, (32, 16), "Q8_0", tok_bytes),
        (ENGRAM, (row_len, n_rows), type_name, engram_bytes),
        ("dense_1d.weight", (32,), "F32", b"\0" * 128),
    ])

    id_cases = [
        7,                                                              # 0-D scalar
        [40, 2, 40, 0, 2, 40, 15],                                      # unsorted + duplicates
        [[10, 11, 12, 13], [13, 12, 11, 10], [0, 47, 0, 47]],          # 2-D with contiguous run & dups
        np.arange(24, dtype=np.int64).reshape(2, 3, 4) % 7,            # 3-D heavy duplicates
        [5, 5, 5, 5],                                                   # single unique ID repeated
        np.empty((0, 4), dtype=np.int64),                               # empty 2-D
        np.array([], dtype=np.int64),                                   # empty 1-D
    ]

    with GGUFModel(str(path)) as m:
        store = WeightStore(m, budget_bytes=0)
        ondemand = OnDemandWeights(m)
        t = m.tensors[ENGRAM]

        for ids in id_cases:
            ref = dequant.take_rows(m.raw(ENGRAM), t.type_name, t.dims, ids)
            got_store = store.rows(ENGRAM, ids)
            got_od = ondemand.rows(ENGRAM, ids)
            assert_bit_exact(got_store, ref)
            assert_bit_exact(got_od, ref)

        # token_embd is packed in RAM on WeightStore; must also remain bit-exact
        tok_t = m.tensors[TOKEN_EMBD]
        tok_ids = [[15, 0, 3], [3, 7, 15]]
        assert_bit_exact(
            store.rows(TOKEN_EMBD, tok_ids),
            dequant.take_rows(m.raw(TOKEN_EMBD), tok_t.type_name, tok_t.dims, tok_ids),
        )

        # dequant.rows contiguous slice via pread matches take_rows bit-for-bit
        assert_bit_exact(
            dequant.rows(m, ENGRAM, 5, 17),
            dequant.take_rows(m.raw(ENGRAM), t.type_name, t.dims, np.arange(5, 17)),
        )

        # Error handling matches check_ids / take_rows
        for w in (store, ondemand):
            with pytest.raises(IndexError):
                w.rows(ENGRAM, [-1])
            with pytest.raises(IndexError):
                w.rows(ENGRAM, [0, n_rows])
            with pytest.raises(TypeError):
                w.rows(ENGRAM, [1.5])
            with pytest.raises(TypeError):
                w.rows(ENGRAM, [])
            with pytest.raises(ValueError, match="2-D"):
                w.rows("dense_1d.weight", [0])


def test_rows_pread_deduplicates_sorts_and_coalesces(tmp_path, monkeypatch):
    """Spy on os.pread to prove duplicate IDs are read once, sorted, and adjacent runs coalesce."""
    row_len, n_rows = 128, 100
    nb = dequant.row_nbytes("IQ4_NL", row_len)
    path = write_gguf(tmp_path / "engram_spy.gguf", [
        (TOKEN_EMBD, (32, 8), "Q8_0", make_quant_table_bytes("Q8_0", 32, 8, seed=1)),
        (ENGRAM, (row_len, n_rows), "IQ4_NL", make_quant_table_bytes("IQ4_NL", row_len, n_rows, seed=2)),
    ])

    real_pread = os.pread
    calls: list[tuple[int, int]] = []

    def spy_pread(fd, n, offset):
        calls.append((offset, n))
        return real_pread(fd, n, offset)

    with GGUFModel(str(path), io_workers=1) as m:
        store = WeightStore(m, budget_bytes=0)
        base = m.tensors[ENGRAM].offset
        monkeypatch.setattr(os, "pread", spy_pread)

        # Unsorted IDs with duplicates AND a contiguous run (20, 21, 22)
        ids = [[50, 21, 5, 50, 22, 20, 5, 80]]
        got = store.rows(ENGRAM, ids)
        ref = dequant.take_rows(m.raw(ENGRAM), "IQ4_NL", (row_len, n_rows), ids)
        assert_bit_exact(got, ref)

        # Unique rows are {5, 20, 21, 22, 50, 80} -> 4 coalesced reads: [5], [20..22], [50], [80]
        rel_calls = [(off - base, n) for off, n in calls]
        assert rel_calls == [
            (5 * nb, nb),
            (20 * nb, 3 * nb),
            (50 * nb, nb),
            (80 * nb, nb),
        ]
        # Strictly ascending offsets
        assert [off for off, _ in rel_calls] == sorted(off for off, _ in rel_calls)

        # Reading token_embd (packed in RAM) must NOT issue any os.pread
        calls.clear()
        _ = store.rows(TOKEN_EMBD, [0, 3, 7])
        assert calls == []


# ------------------------------------ 3. Experts pread & fetch_experts_raw

def test_experts_pread_and_batched_fetch_bit_exact_and_sorted(tmp_path, monkeypatch):
    hidden, inter, n_experts = 256, 256, 8
    gate = np.concatenate([make_q4_k_bytes(inter, hidden, seed=10 + e) for e in range(n_experts)])
    up = np.concatenate([make_q4_k_bytes(inter, hidden, seed=20 + e) for e in range(n_experts)])
    down = np.concatenate([make_q4_k_bytes(hidden, inter, seed=30 + e) for e in range(n_experts)])

    # Split gate/up in shard 1 and down in shard 2 to verify cross-shard sorting!
    first = write_sharded_gguf(tmp_path, "exp", [
        [
            (TOKEN_EMBD, (32, 8), "Q8_0", make_quant_table_bytes("Q8_0", 32, 8, seed=1)),
            ("blk.0.ffn_gate_exps.weight", (hidden, inter, n_experts), "Q4_K", gate.tobytes()),
            ("blk.0.ffn_up_exps.weight", (hidden, inter, n_experts), "Q4_K", up.tobytes()),
        ],
        [
            ("blk.0.ffn_down_exps.weight", (inter, hidden, n_experts), "Q4_K", down.tobytes()),
        ],
    ])

    names = ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight")
    real_pread = os.pread
    calls: list[tuple[int, int, int]] = []

    def spy_pread(fd, n, offset):
        calls.append((fd, offset, n))
        return real_pread(fd, n, offset)

    with GGUFModel(str(first), io_workers=1) as m:
        store = WeightStore(m, budget_bytes=0)
        ondemand = OnDemandWeights(m)
        nb = dequant.row_nbytes("Q4_K", hidden) * inter

        # Single expert() and expert_raw() match mmap path bit-for-bit in 1 pread
        monkeypatch.setattr(os, "pread", spy_pread)
        for e in (0, 3, 7):
            calls.clear()
            w_exp = store.expert(names[0], e)
            assert len(calls) == 1 and calls[0][2] == nb
            ref_w = dequant.dequantize(m.raw(names[0])[e * nb:(e + 1) * nb], "Q4_K", (hidden, inter))
            assert_bit_exact(w_exp, ref_w)

            calls.clear()
            raw_mv, tname, shape = store.expert_raw(names[2], e)
            assert len(calls) == 1 and calls[0][2] == nb
            assert tname == "Q4_K" and shape == (hidden, inter)
            assert bytes(raw_mv) == bytes(m.raw(names[2])[e * nb:(e + 1) * nb])

        # Batched fetch_experts_raw with unsorted + duplicate IDs (and adjacent 5, 6)
        calls.clear()
        fetched = store.fetch_experts_raw(names, [6, 1, 5, 1, 6])
        assert set(fetched) == {1, 5, 6}
        for e in (1, 5, 6):
            for j, name in enumerate(names):
                mv, tname, shape = fetched[e][j]
                assert tname == "Q4_K" and shape == (inter, hidden)
                assert bytes(mv) == bytes(m.raw(name)[e * nb:(e + 1) * nb])

        # Per shard, offsets are strictly ascending and adjacent experts (5, 6) coalesced!
        per_fd: dict[int, list[tuple[int, int]]] = {}
        for fd, off, n in calls:
            per_fd.setdefault(fd, []).append((off, n))
        assert len(per_fd) == 2
        for spans in per_fd.values():
            offs = [off for off, _ in spans]
            assert offs == sorted(offs)
        # Shard 1 has gate (e=1, e=5..6) and up (e=1, e=5..6) = 4 reads; shard 2 has down (e=1, e=5..6) = 2 reads
        assert len(calls) == 6
        assert sorted(n for _, _, n in calls) == [nb, nb, nb, 2 * nb, 2 * nb, 2 * nb]

        # OnDemandWeights.fetch_experts_raw matches too
        fetched_od = ondemand.fetch_experts_raw(names, [2, 0])
        assert set(fetched_od) == {0, 2}
        for e in (0, 2):
            for j, name in enumerate(names):
                assert bytes(fetched_od[e][j][0]) == bytes(m.raw(name)[e * nb:(e + 1) * nb])

        # Empty expert_ids
        assert store.fetch_experts_raw(names, []) == {}

        # Validation errors
        with pytest.raises(ValueError, match="not a routed expert"):
            store.fetch_experts_raw((TOKEN_EMBD,), [0])
        with pytest.raises(IndexError):
            store.fetch_experts_raw(names, [-1])
        with pytest.raises(IndexError):
            store.fetch_experts_raw(names, [0, n_experts])


def test_fake_in_memory_models_without_pread_still_work():
    """Fallback paths for models with only raw() or only single pread() (no pread_batch)."""
    rng = np.random.default_rng(55)
    table = make_quant_table_bytes("Q8_0", 32, 8, seed=5)
    exp_raw = np.concatenate([make_q4_k_bytes(256, 256, seed=60 + e) for e in range(4)])

    class _RawOnlyModel:
        def __init__(self):
            self._data = {
                ENGRAM: memoryview(table),
                "blk.0.ffn_gate_exps.weight": memoryview(exp_raw).cast("B"),
            }
            self.tensors = {
                ENGRAM: TensorInfo(ENGRAM, "Q8_0", (32, 8), "<mem>", 0, len(table)),
                "blk.0.ffn_gate_exps.weight": TensorInfo(
                    "blk.0.ffn_gate_exps.weight", "Q4_K", (256, 256, 4), "<mem>", 0, exp_raw.nbytes
                ),
            }

        def raw(self, name: str) -> memoryview:
            return self._data[name]

    class _PreadOnlyModel(_RawOnlyModel):
        def pread(self, name: str, rel_offset: int, nbytes: int) -> np.ndarray:
            return np.frombuffer(self._data[name][rel_offset:rel_offset + nbytes], dtype=np.uint8).copy()

    ids = [[7, 0, 7], [2, 5, 2]]
    for cls in (_RawOnlyModel, _PreadOnlyModel):
        m = cls()
        w = OnDemandWeights(m)
        assert_bit_exact(
            w.rows(ENGRAM, ids),
            dequant.take_rows(m.raw(ENGRAM), "Q8_0", (32, 8), ids),
        )
        fetched = w.fetch_experts_raw(("blk.0.ffn_gate_exps.weight",), [3, 1])
        assert set(fetched) == {1, 3}
        nb = exp_raw.nbytes // 4
        for e in (1, 3):
            assert bytes(fetched[e][0][0]) == bytes(m.raw("blk.0.ffn_gate_exps.weight")[e * nb:(e + 1) * nb])


# ----------------------------------------- 4. End-to-end moe_block on real GGUF

def _write_moe_gguf(tmp_path: Path, exp_type: str = "Q4_K") -> tuple[Path, int, int, int]:
    hidden, inter, sh_inter, n_experts, top_k = 512, 256, 256, 6, 3
    rng = np.random.default_rng(777)

    def f32(shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32).tobytes()

    def make_exps(n_rows, cols, seed_base):
        if exp_type == "Q4_K":
            return np.concatenate([
                make_q4_k_bytes(n_rows, cols, seed=seed_base + e, d_scale=0.005, dmin_scale=0.005)
                for e in range(n_experts)
            ]).tobytes()
        return make_quant_table_bytes(
            exp_type, cols, n_rows * n_experts, seed=seed_base, include_special=False
        )

    p = "blk.0."
    path = write_gguf(tmp_path / f"moe_{exp_type}.gguf", [
        (TOKEN_EMBD, (32, 8), "Q8_0", make_quant_table_bytes("Q8_0", 32, 8, seed=1, include_special=False)),
        (p + "ffn_gate_inp.weight", (hidden, n_experts), "F32", f32((n_experts, hidden), 0.1)),
        (p + "ffn_gate_shexp.weight", (hidden, sh_inter), "F32", f32((sh_inter, hidden))),
        (p + "ffn_up_shexp.weight", (hidden, sh_inter), "F32", f32((sh_inter, hidden))),
        (p + "ffn_down_shexp.weight", (sh_inter, hidden), "F32", f32((hidden, sh_inter))),
        (p + "ffn_gate_inp_shexp.weight", (hidden,), "F32", f32((hidden,), 0.1)),
        (p + "ffn_gate_exps.weight", (hidden, inter, n_experts), exp_type, make_exps(inter, hidden, 10)),
        (p + "ffn_up_exps.weight", (hidden, inter, n_experts), exp_type, make_exps(inter, hidden, 20)),
        (p + "ffn_down_exps.weight", (inter, hidden, n_experts), exp_type, make_exps(hidden, inter, 30)),
    ])
    return path, hidden, n_experts, top_k


class _NoBatchWrapper:
    """Wraps WeightStore without fetch_experts_raw to exercise the fallback reference path."""

    def __init__(self, inner):
        self._inner = inner

    def get(self, name):
        return self._inner.get(name)

    def expert(self, name, e):
        return self._inner.expert(name, e)

    def expert_raw(self, name, e):
        return self._inner.expert_raw(name, e)


@pytest.mark.parametrize("T", [1, 5])
def test_moe_block_real_gguf_weightstore_and_ondemand(tmp_path, T, monkeypatch):
    path, hidden, _, top_k = _write_moe_gguf(tmp_path, exp_type="Q4_K")
    rng = np.random.default_rng(88 + T)
    x = rng.standard_normal((T, hidden)).astype(np.float32)

    with GGUFModel(str(path)) as m:
        for weights in (WeightStore(m, budget_bytes=10**8), WeightStore(m, budget_bytes=0), OnDemandWeights(m)):
            fallback = _NoBatchWrapper(weights)

            got_k = layers.moe_block(x, 0, weights, top_k=top_k, use_kernels=True)
            ref_k = layers.moe_block(x, 0, fallback, top_k=top_k, use_kernels=True)
            assert_bit_exact(got_k, ref_k)

            got_np = layers.moe_block(x, 0, weights, top_k=top_k, use_kernels=False)
            ref_np = layers.moe_block(x, 0, fallback, top_k=top_k, use_kernels=False)
            assert_bit_exact(got_np, ref_np)

            # Kernel vs NumPy accuracy check (Q8_K activation quant vs fp32)
            a64, b64 = got_k.astype(np.float64).ravel(), got_np.astype(np.float64).ravel()
            cos = float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))
            assert cos > 0.999

            # QWEN4_DISABLE_KERNELS=1 reproduces the exact float32 NumPy path bit-for-bit
            monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
            got_dis = layers.moe_block(x, 0, weights, top_k=top_k, use_kernels=True)
            assert_bit_exact(got_dis, got_np)
            monkeypatch.delenv("QWEN4_DISABLE_KERNELS")

        # Verify moe_block reads routed experts via batched os.pread (not mmap)
        store = WeightStore(m, budget_bytes=10**8)
        idx, _ = layers.route(x, store.get("blk.0.ffn_gate_inp.weight"), top_k)
        n_chosen = int(np.unique(idx).size)
        exp_bytes = m.tensors["blk.0.ffn_gate_exps.weight"].nbytes // 6

        real_pread = os.pread
        pread_calls: list[int] = []

        def count_pread(fd, n, offset):
            pread_calls.append(n)
            return real_pread(fd, n, offset)

        monkeypatch.setattr(os, "pread", count_pread)
        _ = layers.moe_block(x, 0, store, top_k=top_k, use_kernels=True)
        assert len(pread_calls) >= 1
        assert sum(pread_calls) == 3 * n_chosen * exp_bytes


def test_moe_block_non_q4k_experts_via_batched_fetch(tmp_path):
    """Non-Q4_K routed experts still use batched fetch_experts_raw and match fallback bit-for-bit."""
    path, hidden, _, top_k = _write_moe_gguf(tmp_path, exp_type="Q8_0")
    x = np.random.default_rng(99).standard_normal((3, hidden)).astype(np.float32)

    with GGUFModel(str(path)) as m:
        store = WeightStore(m, budget_bytes=10**8)
        got = layers.moe_block(x, 0, store, top_k=top_k, use_kernels=True)
        ref = layers.moe_block(x, 0, _NoBatchWrapper(store), top_k=top_k, use_kernels=False)
        assert_bit_exact(got, ref)
