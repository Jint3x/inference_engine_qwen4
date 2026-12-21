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
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import prod

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32
DEFAULT_IO_WORKERS = 4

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


def _pread_into_exact(fd: int, offset: int, view: memoryview, path: str = "") -> memoryview:
    """Fill 1-D byte `view` from `fd` at `offset` via os.pread, handling short reads."""
    nbytes = view.nbytes
    done = 0
    while done < nbytes:
        chunk = os.pread(fd, nbytes - done, offset + done)
        if not chunk:
            raise OSError(f"{path}: unexpected EOF at byte {offset + done} "
                          f"(wanted {nbytes - done} more bytes)")
        n = len(chunk)
        view[done:done + n] = chunk
        done += n
    return view


def _pread_array(fd: int, offset: int, nbytes: int, path: str = "") -> np.ndarray:
    """Read `nbytes` at `offset` into a read-only 1-D uint8 NumPy array via os.pread."""
    if nbytes == 0:
        return np.empty(0, dtype=np.uint8)
    chunk = os.pread(fd, nbytes, offset)
    if len(chunk) == nbytes:
        return np.frombuffer(chunk, dtype=np.uint8)
    if not chunk:
        raise OSError(f"{path}: unexpected EOF at byte {offset} (wanted {nbytes} bytes)")
    buf = np.empty(nbytes, dtype=np.uint8)
    view = memoryview(buf)
    done = len(chunk)
    view[:done] = chunk
    _pread_into_exact(fd, offset + done, view[done:], path)
    buf.flags.writeable = False
    return buf


class GGUFModel:
    """All shards of one checkpoint, opened read-only and memory-mapped."""

    def __init__(self, first_shard: str, io_workers: int = DEFAULT_IO_WORKERS):
        self.shards = shard_paths(first_shard)
        self._maps: dict[str, mmap.mmap] = {}
        self._fds: dict[str, int] = {}
        self._io_workers = max(1, int(io_workers))
        self._io_pool: ThreadPoolExecutor | None = None
        self._io_lock = threading.Lock()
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
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
            self._maps[path] = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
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

    def _get_io_pool(self) -> ThreadPoolExecutor:
        pool = self._io_pool
        if pool is None:
            with self._io_lock:
                pool = self._io_pool
                if pool is None:
                    pool = ThreadPoolExecutor(max_workers=self._io_workers, thread_name_prefix="qwen4-io")
                    self._io_pool = pool
        return pool

    def _fd_for(self, shard: str) -> int:
        fd = self._fds.get(shard)
        if fd is None:
            raise ValueError("GGUFModel is closed")
        return fd

    def _check_range(self, name: str, rel_offset: int, nbytes: int) -> TensorInfo:
        t = self.tensors[name]
        if rel_offset < 0 or nbytes < 0 or rel_offset + nbytes > t.nbytes:
            raise ValueError(
                f"{name}: byte range [{rel_offset}, {rel_offset + nbytes}) "
                f"outside tensor size {t.nbytes}"
            )
        return t

    def raw(self, name: str) -> memoryview:
        """The tensor's bytes, straight from the memory map (no copy, nothing read yet)."""
        t = self.tensors[name]
        return memoryview(self._maps[t.shard])[t.offset:t.offset + t.nbytes]

    def pread_into(self, name: str, rel_offset: int, buf) -> memoryview:
        """Read bytes of tensor `name` starting at `rel_offset` into `buf` via os.pread."""
        view = memoryview(buf).cast("B")
        t = self._check_range(name, rel_offset, view.nbytes)
        if view.nbytes == 0:
            return view
        fd = self._fd_for(t.shard)
        return _pread_into_exact(fd, t.offset + rel_offset, view, t.shard)

    def pread(self, name: str, rel_offset: int, nbytes: int) -> np.ndarray:
        """Read `nbytes` of tensor `name` at `rel_offset` into a uint8 array via os.pread."""
        t = self._check_range(name, rel_offset, nbytes)
        if nbytes == 0:
            return np.empty(0, dtype=np.uint8)
        fd = self._fd_for(t.shard)
        return _pread_array(fd, t.offset + rel_offset, nbytes, t.shard)

    def pread_batch(
        self,
        requests: Sequence[tuple[str, int, int]],
        *,
        coalesce_gap: int = 0,
        max_coalesce_bytes: int = 4 << 20,
        parallel: bool = True,
    ) -> list[np.ndarray]:
        """Read multiple `(name, rel_offset, nbytes)` slices in sorted `(shard, offset)` order.

        Coalesces overlapping, adjacent, or nearby (within `coalesce_gap`) slices
        on the same shard up to `max_coalesce_bytes` (0 = unlimited) and issues
        concurrent `os.pread` syscalls across the I/O thread pool when multiple
        spans exist. Returns uint8 arrays in the exact order of `requests`.
        """
        if coalesce_gap < 0:
            raise ValueError(f"coalesce_gap must be >= 0, got {coalesce_gap}")
        if max_coalesce_bytes < 0:
            raise ValueError(f"max_coalesce_bytes must be >= 0, got {max_coalesce_bytes}")
        if not requests:
            return []

        out: list[np.ndarray | None] = [None] * len(requests)
        items: list[tuple[str, int, int, int]] = []
        for idx, (name, rel_offset, nbytes) in enumerate(requests):
            t = self._check_range(name, rel_offset, nbytes)
            if nbytes == 0:
                out[idx] = np.empty(0, dtype=np.uint8)
            else:
                items.append((t.shard, t.offset + rel_offset, nbytes, idx))
        if not items:
            return out  # type: ignore[return-value]

        items.sort(key=lambda it: (it[0], it[1], it[2]))

        spans: list[list] = []
        for shard, off, nb, idx in items:
            end = off + nb
            if spans and spans[-1][0] == shard and off <= spans[-1][2] + coalesce_gap:
                span = spans[-1]
                new_end = end if end > span[2] else span[2]
                if new_end == span[2] or max_coalesce_bytes == 0 or (new_end - span[1]) <= max_coalesce_bytes:
                    span[2] = new_end
                    span[3].append((idx, off, nb))
                    continue
            spans.append([shard, off, end, [(idx, off, nb)]])

        def _read_span(span):
            shard, start, end, members = span
            fd = self._fd_for(shard)
            raw = _pread_array(fd, start, end - start, shard)
            return raw, start, members

        if parallel and len(spans) >= 2 and self._io_workers > 1:
            results = list(self._get_io_pool().map(_read_span, spans))
        else:
            results = [_read_span(span) for span in spans]

        for raw, start, members in results:
            for idx, off, nb in members:
                rel = off - start
                out[idx] = raw if (rel == 0 and nb == raw.nbytes) else raw[rel:rel + nb]
        return out  # type: ignore[return-value]

    def pread_ranges(
        self,
        name: str,
        ranges: Sequence[tuple[int, int]],
        *,
        coalesce_gap: int = 0,
        max_coalesce_bytes: int = 4 << 20,
        parallel: bool = True,
    ) -> list[np.ndarray]:
        """Read multiple `(rel_offset, nbytes)` ranges of tensor `name` in sorted offset order."""
        if not ranges:
            if name not in self.tensors:
                raise KeyError(name)
            return []
        requests = [(name, rel_offset, nbytes) for rel_offset, nbytes in ranges]
        return self.pread_batch(
            requests,
            coalesce_gap=coalesce_gap,
            max_coalesce_bytes=max_coalesce_bytes,
            parallel=parallel,
        )

    def advise_willneed(self, name: str, rel_offset: int = 0, nbytes: int | None = None) -> None:
        """Hint the OS to prefetch a tensor range via MADV_WILLNEED (never MADV_RANDOM)."""
        madv_willneed = getattr(mmap, "MADV_WILLNEED", None)
        if madv_willneed is None:
            return
        t = self.tensors[name]
        if nbytes is None:
            nbytes = t.nbytes - rel_offset
        self._check_range(name, rel_offset, nbytes)
        if nbytes == 0:
            return
        m = self._maps.get(t.shard)
        if m is None:
            raise ValueError("GGUFModel is closed")
        abs_start = t.offset + rel_offset
        page = mmap.PAGESIZE
        aligned_start = (abs_start // page) * page
        aligned_len = (abs_start + nbytes) - aligned_start
        m.madvise(madv_willneed, aligned_start, aligned_len)

    def close(self) -> None:
        pool = self._io_pool
        self._io_pool = None
        if pool is not None:
            pool.shutdown(wait=True)
        for m in self._maps.values():
            try:
                m.close()
            except BufferError:        # a raw() view is still alive; the OS frees it at exit
                pass
        self._maps.clear()
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
