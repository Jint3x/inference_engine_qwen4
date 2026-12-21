"""Compiled quantized Q4_K / Q8_0 kernels with runtime CPU ISA dispatch.

Directory layout (extensible for future CPU ISAs such as ARM NEON or x86 AMX):
    common.h           Shared Q4_K / Q8_K / Q8_0 block layouts and backend vtable
    dispatch.c         Runtime CPU feature detection and public C entry points
    x86_avx512_vnni.c  AVX-512 VNNI (vpdpbusd) backend
    x86_avx512.c       AVX-512 BW (vpmaddubsw + vpmaddwd) backend
    x86_avx2.c         AVX2 + FMA + F16C backend
    scalar.c           Portable scalar fallback

The shared library `_kernels.so` is compiled lazily on first import (or via
`build()`) and cached on disk; it rebuilds automatically whenever any C/H
source file is newer than the cached binary.
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

QK_K = 256
Q4_K_BLOCK_BYTES = 144
QK8_0 = 32
Q8_0_BLOCK_BYTES = 34

_DIR = Path(__file__).resolve().parent
_LIB_PATH = _DIR / "_kernels.so"

_COMMON_HEADERS = ("common.h",)
_BASE_SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dispatch.c", ()),
    ("scalar.c", ()),
)
_X86_64_SOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("x86_avx2.c", ("-mavx2", "-mfma", "-mf16c")),
    ("x86_avx512.c", ("-mavx512f", "-mavx512bw", "-mavx512vl", "-mfma", "-mf16c")),
    ("x86_avx512_vnni.c", ("-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni", "-mfma", "-mf16c")),
)

_lib: ctypes.CDLL | None = None
_load_attempted: bool = False
_load_error: str | None = None


def _is_x86_64() -> bool:
    return platform.machine().lower() in ("x86_64", "amd64")


def _source_specs() -> tuple[tuple[str, tuple[str, ...]], ...]:
    if _is_x86_64():
        return _BASE_SOURCES + _X86_64_SOURCES
    return _BASE_SOURCES


def _all_inputs() -> list[Path]:
    files = [_DIR / "__init__.py", *(_DIR / h for h in _COMMON_HEADERS)]
    files.extend(_DIR / src for src, _ in _source_specs())
    return files


def _needs_rebuild() -> bool:
    if not _LIB_PATH.exists():
        return True
    lib_mtime = _LIB_PATH.stat().st_mtime
    return any(p.stat().st_mtime > lib_mtime for p in _all_inputs())


def _compiler_supports_openmp(cc: str, tmp_path: Path) -> bool:
    """Return True if `cc` compiles and links a minimal OpenMP shared library."""
    probe_c = tmp_path / "_omp_probe.c"
    probe_so = tmp_path / "_omp_probe.so"
    probe_c.write_text(
        "#include <omp.h>\nint qwen4_omp_probe(void) { return omp_get_max_threads(); }\n",
        encoding="ascii",
    )
    proc = subprocess.run(
        [cc, "-shared", "-fPIC", "-fopenmp", str(probe_c), "-o", str(probe_so)],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def build(force: bool = False) -> Path:
    """Compile `_kernels.so` if missing or stale (or always when `force=True`)."""
    if not force and not _needs_rebuild():
        return _LIB_PATH

    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise RuntimeError("No C compiler (gcc/cc) found to build qwen4 native kernels")

    specs = _source_specs()
    base_flags = ["-O3", "-fPIC", "-Wall", "-Wextra", "-Wno-unused-function", f"-I{_DIR}"]

    with tempfile.TemporaryDirectory(prefix="qwen4_kernels_") as tmp:
        tmp_path = Path(tmp)
        omp_flags = ["-fopenmp"] if _compiler_supports_openmp(cc, tmp_path) else []
        objs: list[str] = []
        for src_name, isa_flags in specs:
            obj_path = tmp_path / (Path(src_name).stem + ".o")
            cmd = [
                cc, *base_flags, *omp_flags, *isa_flags,
                "-c", str(_DIR / src_name), "-o", str(obj_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile {src_name} ({' '.join(cmd)}):\n{proc.stderr}"
                )
            objs.append(str(obj_path))

        # Write to a temp file in the destination directory and replace atomically.
        fd, staged_name = tempfile.mkstemp(prefix="_kernels.", suffix=".so.tmp", dir=str(_DIR))
        os.close(fd)
        try:
            link_cmd = [cc, "-shared", "-O3", *omp_flags, *objs, "-lm", "-o", staged_name]
            proc = subprocess.run(link_cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to link _kernels.so:\n{proc.stderr}")
            os.replace(staged_name, _LIB_PATH)
        except BaseException:
            if os.path.exists(staged_name):
                os.unlink(staged_name)
            raise

    return _LIB_PATH


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_char_p = ctypes.c_char_p

    lib.qwen4_active_isa.argtypes = []
    lib.qwen4_active_isa.restype = c_char_p

    lib.qwen4_available_isas.argtypes = []
    lib.qwen4_available_isas.restype = c_char_p

    lib.qwen4_compiled_isas.argtypes = []
    lib.qwen4_compiled_isas.restype = c_char_p

    lib.qwen4_set_isa.argtypes = [c_char_p]
    lib.qwen4_set_isa.restype = c_int

    lib.qwen4_has_openmp.argtypes = []
    lib.qwen4_has_openmp.restype = c_int

    lib.qwen4_get_num_threads.argtypes = []
    lib.qwen4_get_num_threads.restype = c_int

    lib.qwen4_set_num_threads.argtypes = [c_int]
    lib.qwen4_set_num_threads.restype = c_int

    lib.qwen4_q4_k_matmul_f32.argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_int, c_int]
    lib.qwen4_q4_k_matmul_f32.restype = None

    lib.qwen4_swiglu_q4_k.argtypes = [
        c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int
    ]
    lib.qwen4_swiglu_q4_k.restype = None

    lib.qwen4_moe_swiglu_q4_k.argtypes = [
        c_void_p, c_int,
        c_void_p, c_void_p, c_void_p,
        c_void_p, c_void_p, c_void_p,
        c_void_p, c_int, c_int, c_int,
    ]
    lib.qwen4_moe_swiglu_q4_k.restype = None

    lib.qwen4_q8_0_matmul_f32.argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_int, c_int]
    lib.qwen4_q8_0_matmul_f32.restype = None

    lib.qwen4_swiglu_q8_0.argtypes = [
        c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int
    ]
    lib.qwen4_swiglu_q8_0.restype = None

    lib.qwen4_deltanet_recurrence.argtypes = [
        c_void_p, c_void_p, c_void_p,
        c_void_p, c_void_p,
        c_void_p, c_void_p, c_void_p,
        c_int, c_int, c_int, c_int,
    ]
    lib.qwen4_deltanet_recurrence.restype = None

    return lib


def _load() -> ctypes.CDLL | None:
    global _lib, _load_attempted, _load_error
    if _lib is not None:
        return _lib
    if _load_attempted:
        return None
    _load_attempted = True
    try:
        path = build(force=False)
        _lib = _configure_lib(ctypes.CDLL(str(path)))
        _load_error = None
    except Exception as exc:
        _lib = None
        _load_error = str(exc)
    return _lib


def is_available() -> bool:
    """True when the native kernel library is built and loaded."""
    return _load() is not None


def load_error() -> str | None:
    """Reason the native library could not be loaded, or None if available."""
    _load()
    return _load_error


def active_isa() -> str | None:
    """Name of the currently selected kernel backend (e.g. 'avx512_vnni', 'avx512', 'avx2', 'scalar')."""
    lib = _load()
    return lib.qwen4_active_isa().decode("ascii") if lib is not None else None


def available_isas() -> tuple[str, ...]:
    """Backends both compiled into `_kernels.so` and supported by this CPU."""
    lib = _load()
    if lib is None:
        return ()
    raw = lib.qwen4_available_isas().decode("ascii")
    return tuple(s for s in raw.split(",") if s)


def compiled_isas() -> tuple[str, ...]:
    """Backends compiled into `_kernels.so` (including ones this CPU may not support)."""
    lib = _load()
    if lib is None:
        return ()
    raw = lib.qwen4_compiled_isas().decode("ascii")
    return tuple(s for s in raw.split(",") if s)


def set_isa(name: str) -> str:
    """Switch the active backend ('auto' or any name in `available_isas()`)."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"Native kernels unavailable: {_load_error}")
    rc = lib.qwen4_set_isa(name.encode("ascii"))
    if rc != 0:
        raise ValueError(f"ISA {name!r} is not supported on this CPU (available: {available_isas()})")
    return lib.qwen4_active_isa().decode("ascii")


def has_openmp() -> bool:
    """True when `_kernels.so` was compiled and linked with OpenMP support."""
    lib = _load()
    return bool(lib.qwen4_has_openmp()) if lib is not None else False


def get_num_threads() -> int:
    """Active OpenMP thread count used by native kernels (1 when OpenMP is unavailable)."""
    lib = _load()
    return int(lib.qwen4_get_num_threads()) if lib is not None else 1


def set_num_threads(n: int | None) -> int:
    """Set the OpenMP thread count (`None` resets to the default from env/hardware)."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"Native kernels unavailable: {_load_error}")
    if n is None:
        return int(lib.qwen4_set_num_threads(0))
    ni = int(n)
    if ni < 1:
        raise ValueError(f"num_threads must be >= 1 (or None for default), got {n!r}")
    return int(lib.qwen4_set_num_threads(ni))


def _as_u8_view(raw, expected_nbytes: int, label: str, quant_name: str = "Q4_K") -> np.ndarray:
    """Zero-copy contiguous uint8 view of raw quantized weight bytes."""
    if isinstance(raw, np.ndarray) and raw.dtype == np.uint8 and raw.flags.c_contiguous:
        arr = raw.reshape(-1)
    else:
        mv = memoryview(raw).cast("B")
        arr = np.frombuffer(mv, dtype=np.uint8)
    if arr.nbytes != expected_nbytes:
        raise ValueError(
            f"{label}: expected {expected_nbytes} bytes of {quant_name} data, got {arr.nbytes}"
        )
    return arr


def q4_k_matmul(x: np.ndarray, w_q4k, out_features: int, in_features: int) -> np.ndarray:
    """Compute x (..., K) @ W(M, K).T directly on raw Q4_K bytes via Q8_K activation quantization."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"Native kernels unavailable: {_load_error}")
    if in_features <= 0 or in_features % QK_K != 0:
        raise ValueError(f"in_features ({in_features}) must be a positive multiple of {QK_K}")
    if out_features <= 0:
        raise ValueError(f"out_features ({out_features}) must be positive")

    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    squeeze = x_arr.ndim == 1
    if squeeze:
        x_2d = x_arr[None, :]
    elif x_arr.ndim == 2:
        x_2d = x_arr
    else:
        raise ValueError(f"x must be 1-D or 2-D, got shape {x_arr.shape}")
    if x_2d.shape[1] != in_features:
        raise ValueError(f"x last dim {x_2d.shape[1]} != in_features {in_features}")

    expected_bytes = out_features * (in_features // QK_K) * Q4_K_BLOCK_BYTES
    w_arr = _as_u8_view(w_q4k, expected_bytes, "w_q4k", "Q4_K")

    t = x_2d.shape[0]
    out = np.empty((t, out_features), dtype=np.float32)
    if t > 0:
        lib.qwen4_q4_k_matmul_f32(
            w_arr.ctypes.data,
            x_2d.ctypes.data,
            out.ctypes.data,
            t,
            out_features,
            in_features,
        )
    return out[0] if squeeze else out


def swiglu_q4_k(x: np.ndarray, w_gate, w_up, w_down,
                inter_dim: int, hidden_dim: int) -> np.ndarray:
    """Fused Q4_K SwiGLU expert: down(silu(gate(x)) * up(x)).

    Quantizes x (T, hidden_dim) to Q8_K once for both gate and up projections,
    applies silu(gate) * up in C, quantizes the intermediate (T, inter_dim) to
    Q8_K once, and computes down directly against Q4_K bytes.
    """
    lib = _load()
    if lib is None:
        raise RuntimeError(f"Native kernels unavailable: {_load_error}")
    if hidden_dim <= 0 or hidden_dim % QK_K != 0:
        raise ValueError(f"hidden_dim ({hidden_dim}) must be a positive multiple of {QK_K}")
    if inter_dim <= 0 or inter_dim % QK_K != 0:
        raise ValueError(f"inter_dim ({inter_dim}) must be a positive multiple of {QK_K}")

    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    squeeze = x_arr.ndim == 1
    if squeeze:
        x_2d = x_arr[None, :]
    elif x_arr.ndim == 2:
        x_2d = x_arr
    else:
        raise ValueError(f"x must be 1-D or 2-D, got shape {x_arr.shape}")
    if x_2d.shape[1] != hidden_dim:
        raise ValueError(f"x last dim {x_2d.shape[1]} != hidden_dim {hidden_dim}")

    gate_up_bytes = inter_dim * (hidden_dim // QK_K) * Q4_K_BLOCK_BYTES
    down_bytes = hidden_dim * (inter_dim // QK_K) * Q4_K_BLOCK_BYTES
    g_arr = _as_u8_view(w_gate, gate_up_bytes, "w_gate", "Q4_K")
    u_arr = _as_u8_view(w_up, gate_up_bytes, "w_up", "Q4_K")
    d_arr = _as_u8_view(w_down, down_bytes, "w_down", "Q4_K")

    t = x_2d.shape[0]
    out = np.empty((t, hidden_dim), dtype=np.float32)
    if t > 0:
        lib.qwen4_swiglu_q4_k(
            x_2d.ctypes.data,
            g_arr.ctypes.data,
            u_arr.ctypes.data,
            d_arr.ctypes.data,
            out.ctypes.data,
            t,
            inter_dim,
            hidden_dim,
        )
    return out[0] if squeeze else out


def moe_swiglu_q4_k(
    x: np.ndarray,
    w_gates,
    w_ups,
    w_downs,
    exp_offsets: np.ndarray,
    tok_ids: np.ndarray,
    tok_weights: np.ndarray,
    inter_dim: int,
    hidden_dim: int,
) -> np.ndarray:
    """Batched multi-expert fused Q4_K SwiGLU across all active experts in one C call.

    `exp_offsets` (n_experts + 1,), `tok_ids` (total_assign,), and `tok_weights`
    (total_assign,) form a CSR routing table: active expert `e` runs on assignments
    `p in [exp_offsets[e], exp_offsets[e + 1])`, reading `x[tok_ids[p]]` and
    accumulating `tok_weights[p] * expert_e(x[tok_ids[p]])` into `out[tok_ids[p]]`
    in strict ascending expert order (0-ULP deterministic across thread counts).
    """
    lib = _load()
    if lib is None:
        raise RuntimeError(f"Native kernels unavailable: {_load_error}")
    if hidden_dim <= 0 or hidden_dim % QK_K != 0:
        raise ValueError(f"hidden_dim ({hidden_dim}) must be a positive multiple of {QK_K}")
    if inter_dim <= 0 or inter_dim % QK_K != 0:
        raise ValueError(f"inter_dim ({inter_dim}) must be a positive multiple of {QK_K}")

    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    squeeze = x_arr.ndim == 1
    if squeeze:
        x_2d = x_arr[None, :]
    elif x_arr.ndim == 2:
        x_2d = x_arr
    else:
        raise ValueError(f"x must be 1-D or 2-D, got shape {x_arr.shape}")
    if x_2d.shape[1] != hidden_dim:
        raise ValueError(f"x last dim {x_2d.shape[1]} != hidden_dim {hidden_dim}")

    n_experts = len(w_gates)
    if len(w_ups) != n_experts or len(w_downs) != n_experts:
        raise ValueError(
            f"w_gates ({n_experts}), w_ups ({len(w_ups)}), and w_downs ({len(w_downs)}) "
            "must have the same length"
        )

    offsets_arr = np.ascontiguousarray(exp_offsets, dtype=np.int32)
    if offsets_arr.ndim != 1 or offsets_arr.shape[0] != n_experts + 1:
        raise ValueError(
            f"exp_offsets must be 1-D of length {n_experts + 1}, got shape {offsets_arr.shape}"
        )
    if int(offsets_arr[0]) != 0 or (n_experts > 0 and bool(np.any(offsets_arr[1:] < offsets_arr[:-1]))):
        raise ValueError("exp_offsets must start at 0 and be monotonically non-decreasing")

    total_assign = int(offsets_arr[-1])
    tok_ids_arr = np.ascontiguousarray(tok_ids, dtype=np.int32)
    tok_weights_arr = np.ascontiguousarray(tok_weights, dtype=np.float32)
    if tok_ids_arr.ndim != 1 or tok_ids_arr.shape[0] != total_assign:
        raise ValueError(
            f"tok_ids must be 1-D of length {total_assign}, got shape {tok_ids_arr.shape}"
        )
    if tok_weights_arr.ndim != 1 or tok_weights_arr.shape[0] != total_assign:
        raise ValueError(
            f"tok_weights must be 1-D of length {total_assign}, got shape {tok_weights_arr.shape}"
        )

    t = x_2d.shape[0]
    if total_assign > 0:
        if t == 0 or int(tok_ids_arr.min()) < 0 or int(tok_ids_arr.max()) >= t:
            raise ValueError(f"tok_ids out of range for T={t}")

    out = np.zeros((t, hidden_dim), dtype=np.float32)
    if t == 0 or n_experts == 0 or total_assign == 0:
        return out[0] if squeeze else out

    gate_up_bytes = inter_dim * (hidden_dim // QK_K) * Q4_K_BLOCK_BYTES
    down_bytes = hidden_dim * (inter_dim // QK_K) * Q4_K_BLOCK_BYTES
    g_arrs = [_as_u8_view(w, gate_up_bytes, f"w_gates[{i}]", "Q4_K") for i, w in enumerate(w_gates)]
    u_arrs = [_as_u8_view(w, gate_up_bytes, f"w_ups[{i}]", "Q4_K") for i, w in enumerate(w_ups)]
    d_arrs = [_as_u8_view(w, down_bytes, f"w_downs[{i}]", "Q4_K") for i, w in enumerate(w_downs)]

    ptr_array_t = ctypes.c_void_p * n_experts
    g_ptrs = ptr_array_t(*(a.ctypes.data for a in g_arrs))
    u_ptrs = ptr_array_t(*(a.ctypes.data for a in u_arrs))
    d_ptrs = ptr_array_t(*(a.ctypes.data for a in d_arrs))

    lib.qwen4_moe_swiglu_q4_k(
        x_2d.ctypes.data,
        n_experts,
        ctypes.addressof(g_ptrs),
        ctypes.addressof(u_ptrs),
        ctypes.addressof(d_ptrs),
        offsets_arr.ctypes.data,
        tok_ids_arr.ctypes.data,
        tok_weights_arr.ctypes.data,
        out.ctypes.data,
        t,
        inter_dim,
        hidden_dim,
    )
    return out[0] if squeeze else out


def q8_0_matmul(x: np.ndarray, w_raw, out_features: int, in_features: int) -> np.ndarray:
    """Compute x (..., K) @ W(M, K).T directly on raw Q8_0 bytes via Q8_0 activation quantization."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"Native kernels unavailable: {_load_error}")
    if in_features <= 0 or in_features % QK8_0 != 0:
        raise ValueError(f"in_features ({in_features}) must be a positive multiple of {QK8_0}")
    if out_features <= 0:
        raise ValueError(f"out_features ({out_features}) must be positive")

    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    squeeze = x_arr.ndim == 1
    if squeeze:
        x_2d = x_arr[None, :]
    elif x_arr.ndim == 2:
        x_2d = x_arr
    else:
        raise ValueError(f"x must be 1-D or 2-D, got shape {x_arr.shape}")
    if x_2d.shape[1] != in_features:
        raise ValueError(f"x last dim {x_2d.shape[1]} != in_features {in_features}")

    expected_bytes = out_features * (in_features // QK8_0) * Q8_0_BLOCK_BYTES
    w_arr = _as_u8_view(w_raw, expected_bytes, "w_raw", "Q8_0")

    t = x_2d.shape[0]
    out = np.empty((t, out_features), dtype=np.float32)
    if t > 0:
        lib.qwen4_q8_0_matmul_f32(
            w_arr.ctypes.data,
            x_2d.ctypes.data,
            out.ctypes.data,
            t,
            out_features,
            in_features,
        )
    return out[0] if squeeze else out


def swiglu_q8_0(x: np.ndarray, g_raw, u_raw, d_raw,
                inter_dim: int, hidden_dim: int) -> np.ndarray:
    """Fused Q8_0 SwiGLU MLP: down(silu(gate(x)) * up(x)).

    Quantizes x (T, hidden_dim) to Q8_0 once for both gate and up projections,
    applies silu(gate) * up in C, quantizes the intermediate (T, inter_dim) to
    Q8_0 once, and computes down directly against Q8_0 bytes.
    """
    lib = _load()
    if lib is None:
        raise RuntimeError(f"Native kernels unavailable: {_load_error}")
    if hidden_dim <= 0 or hidden_dim % QK8_0 != 0:
        raise ValueError(f"hidden_dim ({hidden_dim}) must be a positive multiple of {QK8_0}")
    if inter_dim <= 0 or inter_dim % QK8_0 != 0:
        raise ValueError(f"inter_dim ({inter_dim}) must be a positive multiple of {QK8_0}")

    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    squeeze = x_arr.ndim == 1
    if squeeze:
        x_2d = x_arr[None, :]
    elif x_arr.ndim == 2:
        x_2d = x_arr
    else:
        raise ValueError(f"x must be 1-D or 2-D, got shape {x_arr.shape}")
    if x_2d.shape[1] != hidden_dim:
        raise ValueError(f"x last dim {x_2d.shape[1]} != hidden_dim {hidden_dim}")

    gate_up_bytes = inter_dim * (hidden_dim // QK8_0) * Q8_0_BLOCK_BYTES
    down_bytes = hidden_dim * (inter_dim // QK8_0) * Q8_0_BLOCK_BYTES
    g_arr = _as_u8_view(g_raw, gate_up_bytes, "g_raw", "Q8_0")
    u_arr = _as_u8_view(u_raw, gate_up_bytes, "u_raw", "Q8_0")
    d_arr = _as_u8_view(d_raw, down_bytes, "d_raw", "Q8_0")

    t = x_2d.shape[0]
    out = np.empty((t, hidden_dim), dtype=np.float32)
    if t > 0:
        lib.qwen4_swiglu_q8_0(
            x_2d.ctypes.data,
            g_arr.ctypes.data,
            u_arr.ctypes.data,
            d_arr.ctypes.data,
            out.ctypes.data,
            t,
            inter_dim,
            hidden_dim,
        )
    return out[0] if squeeze else out


def deltanet_recurrence(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    beta: np.ndarray,
    decay: np.ndarray,
    s_in: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fused C/OpenMP Gated DeltaNet per-token recurrence across value heads.

    q, k:  (T, nk, dk) float32 (already L2-normalized; q already scaled by 1/sqrt(dk))
    v:     (T, nv, dk) float32
    beta:  (T, nv) float32
    decay: (T, nv) float32 (= exp(g))
    s_in:  (nv, dk, dk) float32 (read-only; never mutated in place)

    Value head h pairs with key head `h % nk`. Returns `(out (T, nv, dk), s_out (nv, dk, dk))`.
    """
    lib = _load()
    if lib is None:
        raise RuntimeError(f"Native kernels unavailable: {_load_error}")

    q_arr = np.ascontiguousarray(q, dtype=np.float32)
    k_arr = np.ascontiguousarray(k, dtype=np.float32)
    v_arr = np.ascontiguousarray(v, dtype=np.float32)
    b_arr = np.ascontiguousarray(beta, dtype=np.float32)
    d_arr = np.ascontiguousarray(decay, dtype=np.float32)
    s_arr = np.ascontiguousarray(s_in, dtype=np.float32)

    if q_arr.ndim != 3 or k_arr.shape != q_arr.shape:
        raise ValueError(f"q and k must be 3-D with matching shapes, got {q_arr.shape} and {k_arr.shape}")
    t, nk, dk = q_arr.shape
    if v_arr.ndim != 3 or v_arr.shape[0] != t or v_arr.shape[2] != dk:
        raise ValueError(f"v shape {v_arr.shape} incompatible with q shape {q_arr.shape}")
    nv = v_arr.shape[1]
    if nk <= 0 or nv <= 0 or nv % nk != 0:
        raise ValueError(f"nv ({nv}) must be a positive multiple of nk ({nk})")
    if b_arr.shape != (t, nv) or d_arr.shape != (t, nv):
        raise ValueError(f"beta {b_arr.shape} and decay {d_arr.shape} must match ({t}, {nv})")
    if s_arr.shape != (nv, dk, dk):
        raise ValueError(f"s_in shape {s_arr.shape} must be ({nv}, {dk}, {dk})")

    s_out = np.empty((nv, dk, dk), dtype=np.float32)
    out = np.empty((t, nv, dk), dtype=np.float32)
    lib.qwen4_deltanet_recurrence(
        q_arr.ctypes.data,
        k_arr.ctypes.data,
        v_arr.ctypes.data,
        b_arr.ctypes.data,
        d_arr.ctypes.data,
        s_arr.ctypes.data,
        s_out.ctypes.data,
        out.ctypes.data,
        t,
        nk,
        nv,
        dk,
    )
    return out, s_out


__all__ = [
    "QK_K",
    "Q4_K_BLOCK_BYTES",
    "QK8_0",
    "Q8_0_BLOCK_BYTES",
    "active_isa",
    "available_isas",
    "build",
    "compiled_isas",
    "deltanet_recurrence",
    "get_num_threads",
    "has_openmp",
    "is_available",
    "load_error",
    "moe_swiglu_q4_k",
    "q4_k_matmul",
    "q8_0_matmul",
    "set_isa",
    "set_num_threads",
    "swiglu_q4_k",
    "swiglu_q8_0",
]
