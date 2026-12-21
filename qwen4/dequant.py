"""Dequantizers: turn a tensor's GGUF bytes back into float32 numbers.

A quantized tensor is a run of fixed-size blocks. Each block holds a few scale
numbers plus small integers, and every weight is rebuilt as scale x integer
(minus an offset, for Q4_K). Blocks never cross rows: a row of `dims[0]` weights
is always a whole number of blocks, so any range of rows, or one expert's
matrix out of a packed expert tensor, is a contiguous range of bytes that can
be dequantized on its own.

Block layouts, from llama.cpp's ggml-common.h (all fields little-endian):
    Q8_0    32 weights,  34 bytes: f16 d | 32 x int8 q                 w = d * q
    IQ4_NL  32 weights,  18 bytes: f16 d | 16 bytes of 4-bit indices   w = d * KVALUES_IQ4NL[q]
    Q4_K   256 weights, 144 bytes: f16 d | f16 dmin | 12 bytes packed 6-bit
            scales and mins | 128 bytes of 4-bit q, in 8 sub-blocks of 32:
                                                    w = (d * scale_j) * q - (dmin * min_j)
    BF16, F16: one 2-byte number per weight. F32: the numbers themselves.

Arithmetic follows the `gguf` Python package's `gguf/quants.py` step for step:
f16 scales widened to float32, every product and difference rounded to float32,
nothing fused. Results are bit-identical to `gguf.quants.dequantize`.
"""
from __future__ import annotations

from math import prod

import numpy as np

from .gguf import TENSOR_TYPES

# One block of each type as a NumPy record: field for field the C structs in
# ggml-common.h (block_q8_0, block_q4_K, block_iq4_nl). BF16 is read as raw bits.
BLOCK_DTYPES = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "Q8_0": np.dtype([("d", "<f2"), ("qs", "i1", 32)]),
    "Q4_K": np.dtype([("d", "<f2"), ("dmin", "<f2"), ("scales", "u1", 12), ("qs", "u1", 128)]),
    "IQ4_NL": np.dtype([("d", "<f2"), ("qs", "u1", 16)]),
}
# Weights per block, from the parser's table; the record sizes must agree with it.
BLOCK_LEN = {name: block for name, block, _ in TENSOR_TYPES.values()}
for _name, _block, _nbytes in TENSOR_TYPES.values():
    assert BLOCK_DTYPES[_name].itemsize == _nbytes, _name

# IQ4_NL's 16 fixed, non-uniform levels (kvalues_iq4nl in ggml-common.h).
KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                          1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)

# Tensors are decoded this many weights at a time into the output array, so the
# temporaries stay small (256 KB of float32, cache-sized) however large the tensor
# is. Measured fastest of 8K..4M on this machine.
CHUNK_WEIGHTS = 1 << 16


# --------------------------------------------------------------- one type each
# Each decoder takes a 1-D array of block records and returns float32 weights,
# one row per block.

def _f16(b):
    return b.astype(np.float32)                        # exact: every f16 is a float32


def _bf16(b):
    return (b.astype(np.uint32) << 16).view(np.float32)   # bf16 = top half of a float32


def _q8_0(b):
    d = b["d"].astype(np.float32)[:, None]             # (n, 1)
    return b["qs"].astype(np.float32) * d              # (n, 32)


def _iq4_nl(b):
    d = b["d"].astype(np.float32)[:, None]
    q = b["qs"]                                        # (n, 16) bytes
    idx = np.concatenate([q & 0x0F, q >> 4], axis=1)   # low nibbles = weights 0-15, high = 16-31
    return KVALUES_IQ4NL[idx] * d                      # (n, 32)


def _q4_k(b):
    n = len(b)
    d = b["d"].astype(np.float32)[:, None]
    dmin = b["dmin"].astype(np.float32)[:, None]

    # 8 six-bit scales and 8 six-bit mins packed into 12 bytes (get_scale_min_k4):
    #   bytes 0-3 : scale 0-3 in the low 6 bits, top 2 bits of scale 4-7
    #   bytes 4-7 : min 0-3 in the low 6 bits,   top 2 bits of min 4-7
    #   bytes 8-11: low 4 bits of scale 4-7 (low nibble) and of min 4-7 (high nibble)
    s = b["scales"]
    a, m, c = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    scale = np.concatenate([a & 63, (c & 0x0F) | (a >> 6 << 4)], axis=1)   # (n, 8)
    mins = np.concatenate([m & 63, (c >> 4) | (m >> 6 << 4)], axis=1)      # (n, 8)
    d_sub = d * scale                                  # float32, as d1 = d * sc in C
    m_sub = dmin * mins                                # float32, as m1 = min * m

    # 128 bytes = 4 groups of 32; in group i the low nibbles are sub-block 2i
    # and the high nibbles are sub-block 2i+1.
    q = b["qs"].reshape(n, 4, 32)
    q = np.stack([q & 0x0F, q >> 4], axis=2).reshape(n, 8, 32)
    return (d_sub[:, :, None] * q - m_sub[:, :, None]).reshape(n, 256)


DECODERS = {"F16": _f16, "BF16": _bf16, "Q8_0": _q8_0, "IQ4_NL": _iq4_nl, "Q4_K": _q4_k}


# ------------------------------------------------------------------ public API

def _check_type(type_name: str) -> None:
    if type_name not in BLOCK_DTYPES:
        raise ValueError(f"unsupported tensor type {type_name!r} "
                         f"(supported: {', '.join(BLOCK_DTYPES)})")


def row_nbytes(type_name: str, row_len: int) -> int:
    """Bytes of one row of `row_len` weights. The row must be whole blocks."""
    _check_type(type_name)
    block = BLOCK_LEN[type_name]
    if row_len % block:
        raise ValueError(f"row of {row_len} weights is not a whole number of "
                         f"{type_name} blocks of {block}")
    return row_len // block * BLOCK_DTYPES[type_name].itemsize


def dequantize(raw, type_name: str, dims) -> np.ndarray:
    """Bytes of a tensor (any bytes-like) -> float32 array of NumPy shape reversed(dims).

    `dims` is in GGUF order (fastest-varying first). For F32 the result is a
    view of `raw` (read-only if `raw` is); every other type gives a new array.
    """
    dims = tuple(int(x) for x in dims)
    nbytes = row_nbytes(type_name, dims[0]) * prod(dims[1:])      # checks type and blocks
    mv = memoryview(raw)
    raw = memoryview(b"") if mv.nbytes == 0 else mv.cast("B")
    if raw.nbytes != nbytes:
        raise ValueError(f"{type_name} tensor with dims {dims} needs {nbytes} bytes, got {raw.nbytes}")
    shape = dims[::-1]
    blocks = np.frombuffer(raw, dtype=BLOCK_DTYPES[type_name])
    if type_name == "F32":
        return blocks.reshape(shape)

    block = BLOCK_LEN[type_name]
    out = np.empty((len(blocks), block), dtype=np.float32)
    step = max(1, CHUNK_WEIGHTS // block)
    for i in range(0, len(blocks), step):
        out[i:i + step] = DECODERS[type_name](blocks[i:i + step]).reshape(-1, block)
    return out.reshape(shape)


def dequantize_tensor(model, name: str) -> np.ndarray:
    """A whole tensor of a GGUFModel. Mind the size: Q4_K/Q8_0 grow 7x/3.8x as float32."""
    t = model.tensors[name]
    return dequantize(model.raw(name), t.type_name, t.dims)


def take_rows(raw, type_name: str, dims, ids) -> np.ndarray:
    """Rows `ids` (any int array) of a 2-D tensor given as bytes -> float32 (*ids.shape, row_len).

    Only the chosen rows' bytes are copied out of `raw`, so on a memory map only
    their pages are read. Ids must be in range; negative ids are not allowed.
    """
    if len(dims) != 2:
        raise ValueError(f"dims {tuple(dims)}: take_rows() needs a 2-D tensor")
    row_len, n_rows = (int(x) for x in dims)
    nb = row_nbytes(type_name, row_len)
    mv = memoryview(raw)
    raw = memoryview(b"") if mv.nbytes == 0 else mv.cast("B")
    if raw.nbytes != nb * n_rows:
        raise ValueError(f"{type_name} tensor with dims {tuple(dims)} needs {nb * n_rows} bytes, "
                         f"got {raw.nbytes}")
    ids = check_ids(ids, n_rows)
    if ids.size == 0:
        return np.empty((*ids.shape, row_len), dtype=np.float32)
    table = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, nb)  # a view, nothing read yet
    picked = table[ids.ravel()]                                     # copies just these rows
    return dequantize(picked, type_name, (row_len, ids.size)).reshape(*ids.shape, row_len)


def check_ids(ids, n_rows: int) -> np.ndarray:
    """Row ids as an int64 array, or IndexError if any is outside 0..n_rows-1."""
    ids = np.asarray(ids)
    if ids.dtype.kind not in "iu":
        raise TypeError(f"row ids must be integers, got {ids.dtype}")
    ids = ids.astype(np.int64)
    if ids.size and (ids.min() < 0 or ids.max() >= n_rows):
        raise IndexError(f"row ids must be in 0..{n_rows - 1}, got {ids.min()}..{ids.max()}")
    return ids


def read_rows(model, name: str, ids) -> np.ndarray:
    """Rows `ids` of a 2-D tensor on `model` -> float32 (*ids.shape, row_len).

    When `model` supports `pread_ranges`/`pread`, deduplicates and sorts row IDs
    so disk reads happen in ascending file-offset order with contiguous runs
    coalesced and parallelized, dequantizes each unique row once, and scatters
    back to `(*ids.shape, row_len)`. Bit-identical to `take_rows(model.raw(name), ...)`.
    """
    t = model.tensors[name]
    if len(t.dims) != 2:
        raise ValueError(f"{name} has dims {t.dims}; rows() needs a 2-D tensor")
    row_len, n_rows = (int(x) for x in t.dims)
    nb = row_nbytes(t.type_name, row_len)
    if t.nbytes != nb * n_rows:
        raise ValueError(f"{t.type_name} tensor with dims {tuple(t.dims)} needs {nb * n_rows} bytes, "
                         f"got {t.nbytes}")
    ids = check_ids(ids, n_rows)
    if not hasattr(model, "pread_ranges") and not hasattr(model, "pread"):
        return take_rows(model.raw(name), t.type_name, t.dims, ids)
    if ids.size == 0:
        return np.empty((*ids.shape, row_len), dtype=np.float32)

    flat = ids.ravel()
    unique_ids, inv = np.unique(flat, return_inverse=True)   # sorted ascending -> sorted file offsets
    n_unique = int(unique_ids.size)
    if hasattr(model, "pread_ranges"):
        ranges = [(int(r) * nb, nb) for r in unique_ids]
        parts = model.pread_ranges(name, ranges)
        if n_unique == 1:
            buf = parts[0]
        else:
            buf = np.empty((n_unique, nb), dtype=np.uint8)
            for i, part in enumerate(parts):
                buf[i] = part
    elif n_unique == 1:
        buf = model.pread(name, int(unique_ids[0]) * nb, nb)
    else:
        buf = np.empty((n_unique, nb), dtype=np.uint8)
        for i, r in enumerate(unique_ids):
            buf[i] = model.pread(name, int(r) * nb, nb)

    uniq_f32 = dequantize(buf, t.type_name, (row_len, n_unique))
    return uniq_f32[inv].reshape(*ids.shape, row_len)


def rows(model, name: str, start: int, stop: int) -> np.ndarray:
    """Rows start..stop-1 of a 2-D tensor -> float32 (stop - start, row_len). Reads only those bytes."""
    t = model.tensors[name]
    if len(t.dims) != 2:
        raise ValueError(f"{name} has dims {t.dims}; rows() needs a 2-D tensor")
    row_len, n_rows = t.dims
    if not 0 <= start <= stop <= n_rows:
        raise IndexError(f"rows {start}..{stop} out of range for {name} ({n_rows} rows)")
    nb = row_nbytes(t.type_name, row_len)
    if hasattr(model, "pread"):
        raw = model.pread(name, start * nb, (stop - start) * nb)
    else:
        raw = model.raw(name)[start * nb:stop * nb]
    return dequantize(raw, t.type_name, (row_len, stop - start))


def expert(model, name: str, e: int) -> np.ndarray:
    """Expert `e`'s matrix out of a packed 3-D expert tensor -> float32 (dims[1], dims[0]).

    blk.N.ffn_gate_exps.weight has dims [2048, 512, 256]: expert e is a (512, 2048)
    matrix stored as one contiguous run of bytes (589,824 for Q4_K), read in one go.
    """
    t = model.tensors[name]
    if len(t.dims) != 3:
        raise ValueError(f"{name} has dims {t.dims}; expert() needs a 3-D expert tensor")
    cols, n_rows, n_experts = t.dims
    if not 0 <= e < n_experts:
        raise IndexError(f"expert {e} out of range for {name} ({n_experts} experts)")
    nb = row_nbytes(t.type_name, cols) * n_rows
    assert nb * n_experts == t.nbytes, name
    if hasattr(model, "pread"):
        raw = model.pread(name, e * nb, nb)
    else:
        raw = model.raw(name)[e * nb:(e + 1) * nb]
    return dequantize(raw, t.type_name, (cols, n_rows))
