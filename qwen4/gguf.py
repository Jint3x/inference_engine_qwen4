"""Tiny GGUF parser: where is every tensor, and what is it?

It reads only the start of each file (header, metadata, tensor table) and builds
one index across all shards: tensor name -> shard, byte offset, type, shape, size.
It never reads weight bytes. `raw()` hands out a zero-copy view of a tensor's
bytes in the memory-mapped file; turning those bytes into numbers is the
dequantizers' job.

File layout (GGUF version 3, all integers little-endian):
    magic "GGUF" | version u32 | tensor_count u64 | kv_count u64
    kv_count x (key string, value type u32, value)
    tensor_count x (name string, n_dims u32, dims u64 x n_dims, type u32, offset u64)
    padding up to the alignment, then the data section
A string is a u64 byte length followed by UTF-8 bytes (no terminator).
A tensor's offset counts from the start of the data section.
"""
from __future__ import annotations

import mmap
import os
import re
import struct
from dataclasses import dataclass
from math import prod

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

# Tensor type code -> (name, weights per block, bytes per block). Only the types
# this checkpoint uses (plus F16); an unknown code is an error, not a guess.
TENSOR_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144),
    20: ("IQ4_NL", 32, 18),
    30: ("BF16", 1, 2),
}

# Metadata value type code -> struct format, for the fixed-size types.
_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
          7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9
KEEP_ARRAY_MAX = 1024       # longer arrays (the vocab, the merges) are skipped, not decoded


@dataclass(frozen=True)
class SkippedArray:
    """Stands in for a long metadata array we stepped over without decoding."""
    item_type: int
    count: int


@dataclass(frozen=True)
class TensorInfo:
    name: str
    type_name: str           # "Q4_K", "Q8_0", ...
    dims: tuple[int, ...]    # GGUF order: fastest-varying dimension FIRST
    shard: str               # path of the file that holds the bytes
    offset: int              # absolute byte offset in that file
    nbytes: int

    @property
    def shape(self) -> tuple[int, ...]:
        """NumPy/PyTorch order: fastest-varying dimension LAST (dims reversed)."""
        return tuple(reversed(self.dims))

    @property
    def n_elements(self) -> int:
        return prod(self.dims)


class _Cursor:
    """Reads values one after another from a bytes-like buffer."""

    def __init__(self, buf, path: str):
        self.buf, self.pos, self.path = buf, 0, path

    def fixed(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.buf):
            raise ValueError(f"{self.path}: file ends inside the header (offset {self.pos})")
        (value,) = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += size
        return value

    def string(self, decode: bool = True):
        n = self.fixed("<Q")
        if self.pos + n > len(self.buf):
            raise ValueError(f"{self.path}: string of {n} bytes runs past the end of the file")
        raw = self.buf[self.pos:self.pos + n]
        self.pos += n
        return raw.decode("utf-8") if decode else None

    def value(self, vtype: int, keep: bool = True):
        if vtype in _FIXED:
            return self.fixed(_FIXED[vtype])
        if vtype == _STRING:
            return self.string(decode=keep)
        if vtype == _ARRAY:
            item_type, count = self.fixed("<I"), self.fixed("<Q")
            if keep and count <= KEEP_ARRAY_MAX:
                return [self.value(item_type) for _ in range(count)]
            if item_type in _FIXED:                   # fixed-size items: jump over all at once
                self.pos += count * struct.calcsize(_FIXED[item_type])
            else:                                     # strings or nested arrays: walk them
                for _ in range(count):
                    self.value(item_type, keep=False)
            return SkippedArray(item_type, count)
        raise ValueError(f"{self.path}: unknown metadata value type {vtype} at offset {self.pos}")


def read_shard(path: str, buf) -> tuple[dict, list[TensorInfo]]:
    """Parse one GGUF file's header. `buf` is the file's bytes (normally an mmap)."""
    c = _Cursor(buf, path)
    if bytes(buf[:4]) != GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file (magic {bytes(buf[:4])!r})")
    c.pos = 4
    version = c.fixed("<I")
    if version != GGUF_VERSION:
        raise ValueError(f"{path}: GGUF version {version}, this parser reads version {GGUF_VERSION}")
    n_tensors, n_kv = c.fixed("<Q"), c.fixed("<Q")
    if n_tensors > 1_000_000 or n_kv > 1_000_000:     # garbage counts mean a corrupt header
        raise ValueError(f"{path}: implausible counts ({n_tensors} tensors, {n_kv} metadata keys)")

    metadata: dict = {}
    for _ in range(n_kv):
        key = c.string()
        if key in metadata:
            raise ValueError(f"{path}: metadata key {key!r} appears twice")
        metadata[key] = c.value(c.fixed("<I"))

    raw_infos = []
    for _ in range(n_tensors):
        name = c.string()
        n_dims = c.fixed("<I")
        if not 1 <= n_dims <= 4:
            raise ValueError(f"{path}: tensor {name!r} has {n_dims} dimensions")
        dims = tuple(c.fixed("<Q") for _ in range(n_dims))
        raw_infos.append((name, dims, c.fixed("<I"), c.fixed("<Q")))

    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment % 8:
        raise ValueError(f"{path}: bad general.alignment {alignment!r}")
    data_start = -(-c.pos // alignment) * alignment          # round up to the alignment

    tensors, seen = [], set()
    for name, dims, type_code, rel_offset in raw_infos:
        if name in seen:
            raise ValueError(f"{path}: tensor {name!r} appears twice")
        seen.add(name)
        if type_code not in TENSOR_TYPES:
            raise ValueError(f"{path}: tensor {name!r} has unsupported type code {type_code}")
        type_name, block, block_bytes = TENSOR_TYPES[type_code]
        if dims[0] % block:
            raise ValueError(f"{path}: {name!r} row length {dims[0]} is not a multiple of "
                             f"the {type_name} block size {block}")
        if rel_offset % alignment:
            raise ValueError(f"{path}: {name!r} offset {rel_offset} is not aligned to {alignment}")
        nbytes = prod(dims) // block * block_bytes
        offset = data_start + rel_offset
        if offset + nbytes > len(buf):
            raise ValueError(f"{path}: {name!r} ends at byte {offset + nbytes}, "
                             f"past the end of the file ({len(buf)} bytes)")
        tensors.append(TensorInfo(name, type_name, dims, path, offset, nbytes))

    ordered = sorted(tensors, key=lambda t: t.offset)          # no two tensors may overlap
    for a, b in zip(ordered, ordered[1:]):
        if a.offset + a.nbytes > b.offset:
            raise ValueError(f"{path}: tensors {a.name!r} and {b.name!r} overlap")
    return metadata, tensors


def shard_paths(first: str) -> list[str]:
    """'…-00001-of-00003.gguf' -> all three paths. A file without that suffix stands alone."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first)
    if not m:
        return [first]
    count = int(m.group(2))
    return [first[:m.start()] + f"-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]


class GGUFModel:
    """All shards of one checkpoint, opened read-only and memory-mapped."""

    def __init__(self, first_shard: str):
        self.shards = shard_paths(first_shard)
        self._maps: dict[str, mmap.mmap] = {}
        self.metadata: dict = {}
        self.tensors: dict[str, TensorInfo] = {}
        try:
            self._load()
        except BaseException:
            self.close()
            raise

    def _load(self) -> None:
        count = len(self.shards)
        for index, path in enumerate(self.shards):
            with open(path, "rb") as f:
                self._maps[path] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            meta, tensors = read_shard(path, self._maps[path])
            if count > 1 and (meta.get("split.no"), meta.get("split.count")) != (index, count):
                raise ValueError(f"{path}: split.no/split.count say "
                                 f"{meta.get('split.no')}/{meta.get('split.count')}, "
                                 f"expected {index}/{count}")
            if index == 0:
                self.metadata = meta                  # the model's metadata lives in the first shard
            for t in tensors:
                if t.name in self.tensors:
                    raise ValueError(f"tensor {t.name!r} is in both {self.tensors[t.name].shard} and {path}")
                self.tensors[t.name] = t
        expected = self.metadata.get("split.tensors.count", len(self.tensors)) if count > 1 else len(self.tensors)
        if len(self.tensors) != expected:
            raise ValueError(f"found {len(self.tensors)} tensors, split.tensors.count says {expected}")

    def raw(self, name: str) -> memoryview:
        """The tensor's bytes, straight from the memory map (no copy, nothing read yet)."""
        t = self.tensors[name]
        return memoryview(self._maps[t.shard])[t.offset:t.offset + t.nbytes]

    def close(self) -> None:
        for m in self._maps.values():
            try:
                m.close()
            except BufferError:        # a raw() view is still alive; the OS frees it at exit
                pass
        self._maps.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
