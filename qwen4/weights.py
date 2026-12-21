"""Which weights live in RAM, and the one place the engine asks for any weight.

Policy:
  * Weights used by every token are kept resident as float32, in this priority
    order, for as long as they fit under a RAM budget:
        1. shared experts (`*shexp*`)
        2. every other dense weight, layer by layer
        3. the output head (`output.weight`)
    Filling stops at the first tensor that does not fit, so the resident set is
    always a prefix of that order. The rest keep their quantized bytes, copied
    into RAM, and are dequantized each time they are asked for. Dequantization
    is exact and repeatable, so results are identical whatever the budget.
  * `token_embd.weight`: its quantized bytes stay in RAM (0.54 GB); only the
    rows a token needs are dequantized.
  * Routed experts (`ffn_{gate,up,down}_exps`) and the engram table
    (`per_layer_token_embd`) stay in the memory-mapped file and are read on
    demand: one whole expert matrix, or a few rows, at a time.

The budget counts the float32 arrays only. The quantized copies add 0.54 GB
(token_embd) up to 3.25 GB (everything, at budget 0). Measured on this
checkpoint: the default 10 GB budget holds all of groups 1-3 (9.27 GB) and the
process ends up at 9.6 GB RSS after a ~5 s load; budget 0 gives 3.2 GB RSS.
"""
from __future__ import annotations

import os
import re

import numpy as np

from . import dequant

DEFAULT_BUDGET = 10 * 10**9                    # bytes of float32 kept resident

TOKEN_EMBD = "token_embd.weight"
ENGRAM = "per_layer_token_embd.weight"
OUTPUT = "output.weight"
_ROUTED = re.compile(r"\.ffn_(gate|up|down)_exps\.")
PRIORITY = ("shared_expert", "dense", "output")   # load order of the resident candidates


def _default_quantized_dense() -> bool:
    """Keep 2-D Q8_0 dense weights quantized in RAM when fused kernels are enabled."""
    if os.environ.get("QWEN4_DISABLE_KERNELS") == "1":
        return False
    from . import kernels
    return kernels.is_available()


def kind(name: str) -> str:
    """Which group of the policy a tensor belongs to."""
    if _ROUTED.search(name):
        return "routed_expert"
    if name == ENGRAM:
        return "engram"
    if name == TOKEN_EMBD:
        return "token_embd"
    if name == OUTPUT:
        return "output"
    if "shexp" in name:
        return "shared_expert"
    return "dense"


def _layer(name: str) -> int:
    """blk.N.… -> N; tensors outside the layers (output_norm, …) -> -1."""
    m = re.match(r"blk\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def load_order(model) -> list[str]:
    """The tensors that may become resident, highest priority first."""
    names = [n for n in model.tensors if kind(n) in PRIORITY]
    return sorted(names, key=lambda n: (PRIORITY.index(kind(n)), _layer(n), n))


class WeightStore:
    """Hands out float32 or raw quantized weights of a GGUFModel, keeping what it can in RAM."""

    def __init__(self, model, budget_bytes: int = DEFAULT_BUDGET,
                 quantized_dense: bool | None = None):
        self.model = model
        self.budget = budget_bytes
        self.quantized_dense = (
            _default_quantized_dense() if quantized_dense is None else bool(quantized_dense)
        )
        self.resident: dict[str, np.ndarray] = {}   # name -> float32, ready to use
        self.packed: dict[str, np.ndarray] = {}     # name -> quantized bytes (uint8) in RAM
        used, full = 0, False
        for name in load_order(model):
            t = model.tensors[name]
            if self.quantized_dense and t.type_name == "Q8_0" and len(t.dims) == 2 and t.dims[0] % 32 == 0:
                self.packed[name] = self._read_bytes(name)
                continue
            size = 4 * t.n_elements
            full = full or used + size > budget_bytes
            if full:
                self.packed[name] = self._read_bytes(name)
            else:
                w = dequant.dequantize(self._read_bytes(name), t.type_name, t.dims)
                w.flags.writeable = False            # shared by every caller: no edits
                self.resident[name] = w
                used += size
        if TOKEN_EMBD in model.tensors:
            self.packed[TOKEN_EMBD] = self._read_bytes(TOKEN_EMBD)

    def _read_bytes(self, name: str) -> np.ndarray:
        """A tensor's quantized bytes, copied into RAM with one sequential file read.

        A plain read rather than a copy out of the memory map: the map's pages
        would otherwise stay mapped and count in this process's memory (RSS) too.
        """
        t = self.model.tensors[name]
        buf = np.empty(t.nbytes, dtype=np.uint8)
        view, done = memoryview(buf), 0
        with open(t.shard, "rb", buffering=0) as f:
            f.seek(t.offset)
            while done < t.nbytes:                   # one read() returns at most ~2 GB
                n = f.readinto(view[done:])
                if not n:
                    raise OSError(f"{t.shard}: file ends inside tensor {name}")
                done += n
        buf.flags.writeable = False
        return buf

    def _source(self, name: str):
        """Where a tensor's quantized bytes are: our RAM copy, else the memory map."""
        return self.packed[name] if name in self.packed else self.model.raw(name)

    def get(self, name: str) -> np.ndarray:
        """A whole dense tensor as float32, NumPy shape (resident, or dequantized now)."""
        if name in self.resident:
            return self.resident[name]
        if kind(name) not in PRIORITY:
            raise ValueError(f"{name} is a {kind(name)} tensor: use rows() or expert(), not get()")
        t = self.model.tensors[name]
        return dequant.dequantize(self.packed[name], t.type_name, t.dims)

    def get_raw(self, name: str) -> tuple[memoryview, str, tuple[int, int]] | None:
        """Raw quantized bytes for a 2-D packed dense tensor: (raw, type_name, (n_rows, cols)),
        or None when resident as float32 or quantized dense mode is disabled."""
        if (not self.quantized_dense or name in self.resident
                or name not in self.packed or kind(name) not in PRIORITY):
            return None
        t = self.model.tensors[name]
        if len(t.dims) != 2:
            return None
        cols, n_rows = t.dims
        return memoryview(self.packed[name]).cast("B"), t.type_name, (n_rows, cols)

    def rows(self, name: str, ids) -> np.ndarray:
        """Rows `ids` of a 2-D tensor (token ids, engram rows) -> float32 (*ids.shape, row_len)."""
        t = self.model.tensors[name]
        if len(t.dims) != 2:
            raise ValueError(f"{name} has dims {t.dims}; rows() needs a 2-D tensor")
        if name in self.resident:
            return self.resident[name][dequant.check_ids(ids, t.dims[1])]
        if name in self.packed:
            return dequant.take_rows(self.packed[name], t.type_name, t.dims, ids)
        return dequant.read_rows(self.model, name, ids)

    def expert(self, name: str, e: int) -> np.ndarray:
        """Routed expert `e` of `blk.N.ffn_{gate,up,down}_exps.weight`, read from the file."""
        if kind(name) != "routed_expert":
            raise ValueError(f"{name} is not a routed expert tensor")
        return dequant.expert(self.model, name, e)

    def expert_raw(self, name: str, e: int) -> tuple[memoryview, str, tuple[int, int]]:
        """Raw quantized bytes of routed expert `e`: (raw_bytes, type_name, (n_rows, cols))."""
        if kind(name) != "routed_expert":
            raise ValueError(f"{name} is not a routed expert tensor")
        return _expert_raw(self.model, name, e)

    def fetch_experts_raw(
        self, names, expert_ids
    ) -> dict[int, tuple[tuple[memoryview, str, tuple[int, int]], ...]]:
        """Batch-read raw quantized bytes for `expert_ids` across routed expert tensors `names`.

        Sorts all reads by (shard, file offset) and issues concurrent bulk os.pread
        calls when supported by `self.model`. Returns `{e: ((raw, type, shape), ...)}`.
        """
        names = tuple(names)
        for name in names:
            if kind(name) != "routed_expert":
                raise ValueError(f"{name} is not a routed expert tensor")
        return _fetch_experts_raw(self.model, names, expert_ids)

    @property
    def resident_bytes(self) -> int:
        return sum(w.nbytes for w in self.resident.values())

    @property
    def packed_bytes(self) -> int:
        return sum(b.nbytes for b in self.packed.values())

    def report(self) -> str:
        """What sits where, per group, in GB."""
        header = (f"budget {self.budget / 1e9:.2f} GB: {self.resident_bytes / 1e9:.2f} GB float32 "
                  f"resident + {self.packed_bytes / 1e9:.2f} GB quantized bytes in RAM")
        lines = [header]
        groups: dict[str, list[int]] = {}
        for name, t in self.model.tensors.items():
            where = ("float32" if name in self.resident else
                     "quantized in RAM" if name in self.packed else "memory map")
            g = groups.setdefault(f"{kind(name):14} {where}", [0, 0])
            g[0] += 1
            g[1] += self.resident[name].nbytes if name in self.resident else t.nbytes
        for key, (count, nbytes) in sorted(groups.items()):
            lines.append(f"  {key:32} {count:4} tensors {nbytes / 1e9:8.3f} GB")
        return "\n".join(lines)


def _expert_slice_info(model, name: str, e: int) -> tuple[int, int, str, tuple[int, int]]:
    """Validate and return (rel_offset, nbytes, type_name, (n_rows, cols)) for expert `e`."""
    t = model.tensors[name]
    if len(t.dims) != 3:
        raise ValueError(f"{name} has dims {t.dims}; expert_raw() needs a 3-D expert tensor")
    cols, n_rows, n_experts = t.dims
    if not 0 <= e < n_experts:
        raise IndexError(f"expert {e} out of range for {name} ({n_experts} experts)")
    nb = dequant.row_nbytes(t.type_name, cols) * n_rows
    assert nb * n_experts == t.nbytes, name
    return e * nb, nb, t.type_name, (n_rows, cols)


def _expert_raw(model, name: str, e: int) -> tuple[memoryview, str, tuple[int, int]]:
    """Raw quantized bytes of expert `e` out of a 3-D expert tensor (via pread when available)."""
    rel_offset, nb, type_name, shape = _expert_slice_info(model, name, e)
    if hasattr(model, "pread"):
        raw = memoryview(model.pread(name, rel_offset, nb))
    else:
        raw = model.raw(name)[rel_offset:rel_offset + nb]
    return raw, type_name, shape


def _fetch_experts_raw(
    model, names: tuple[str, ...], expert_ids
) -> dict[int, tuple[tuple[memoryview, str, tuple[int, int]], ...]]:
    """Batch-read all `(name, e)` expert slices sorted by `(shard, file_offset)`."""
    unique_e = sorted({int(e) for e in expert_ids})
    if not unique_e:
        for name in names:
            t = model.tensors[name]
            if len(t.dims) != 3:
                raise ValueError(f"{name} has dims {t.dims}; expert_raw() needs a 3-D expert tensor")
        return {}

    meta: list[tuple[str, int, str, tuple[int, int]]] = []
    for name in names:
        _, nb, type_name, shape = _expert_slice_info(model, name, unique_e[0])
        if len(unique_e) > 1:
            _expert_slice_info(model, name, unique_e[-1])
        meta.append((name, nb, type_name, shape))

    requests: list[tuple[str, int, int]] = [
        (name, e * nb, nb)
        for e in unique_e
        for name, nb, _, _ in meta
    ]

    if hasattr(model, "pread_batch"):
        buffers = model.pread_batch(requests)
        views = [memoryview(b) for b in buffers]
    elif hasattr(model, "pread"):
        order = sorted(
            range(len(requests)),
            key=lambda i: (
                model.tensors[requests[i][0]].shard,
                model.tensors[requests[i][0]].offset + requests[i][1],
            ),
        )
        views_opt: list[memoryview | None] = [None] * len(requests)
        for i in order:
            name, rel_off, nb = requests[i]
            views_opt[i] = memoryview(model.pread(name, rel_off, nb))
        views = views_opt  # type: ignore[assignment]
    else:
        views = [
            model.raw(name)[rel_off:rel_off + nb]
            for name, rel_off, nb in requests
        ]

    n_names = len(meta)
    out: dict[int, tuple[tuple[memoryview, str, tuple[int, int]], ...]] = {}
    for ei_pos, e in enumerate(unique_e):
        base = ei_pos * n_names
        out[e] = tuple(
            (views[base + j], meta[j][2], meta[j][3])
            for j in range(n_names)
        )
    return out


class OnDemandWeights:
    """The WeightStore interface (`get`, `rows`, `expert`) with nothing loaded up front.

    Each tensor is dequantized straight from the memory map the first time it is
    asked for and then kept (`cache=True`) or dropped. Meant for tests and tools
    that touch only a few tensors; the engine itself uses WeightStore.
    """

    def __init__(self, model, cache: bool = True):
        self.model = model
        self.cache: dict[str, np.ndarray] | None = {} if cache else None

    def get(self, name: str) -> np.ndarray:
        if self.cache is not None and name in self.cache:
            return self.cache[name]
        w = dequant.dequantize_tensor(self.model, name)
        if self.cache is not None:
            self.cache[name] = w
        return w

    def get_raw(self, name: str) -> tuple[memoryview, str, tuple[int, int]] | None:
        if kind(name) not in PRIORITY:
            return None
        t = self.model.tensors[name]
        if len(t.dims) != 2:
            return None
        cols, n_rows = t.dims
        return self.model.raw(name), t.type_name, (n_rows, cols)

    def rows(self, name: str, ids) -> np.ndarray:
        return dequant.read_rows(self.model, name, ids)

    def expert(self, name: str, e: int) -> np.ndarray:
        return dequant.expert(self.model, name, e)

    def expert_raw(self, name: str, e: int) -> tuple[memoryview, str, tuple[int, int]]:
        return _expert_raw(self.model, name, e)

    def fetch_experts_raw(
        self, names, expert_ids
    ) -> dict[int, tuple[tuple[memoryview, str, tuple[int, int]], ...]]:
        return _fetch_experts_raw(self.model, tuple(names), expert_ids)
