"""Memory-efficient streaming snapshot recorder & verifier for Qwen4 bit-exactness.

Designed to run ONCE on the baseline and ONCE after each optimization with
< 5 MB extra RAM and < 5 MB on disk:

  1. 0-ULP bit-exact fingerprints (SHA-256 of contiguous float32/int64 bytes):
       - Per-layer output (`hyper`)
       - Per-layer cache state (`DeltaNetState.conv`/`.ssm`,
         `AttentionCache.k`/`.v`/`.idx_groups`/`.idx_tail`, `PLEState.ids`/`.conv`)
       - Final mixed hidden state (`mixed`) and every step's full logit vector
       - Uses zero-copy `memoryview` hashing (or <= 64 KB chunks if non-contiguous)
         and never retains intermediate tensors in RAM.
  2. Compact numerical sketches per step (for non-bit-exact checks such as
     Q4_K x Q8_K quantization, tiled DeltaNet, or flash attention):
       - Top-64 logit token IDs + exact float32 values, greedy token ID,
         top-1/top-2 margin, and scalar stats (`min`, `max`, `mean`, `l2_norm`).
       - Optional `--save-final-logits` stores compressed float32 final-step
         logits in a sidecar `.final_logits.npz` file.
  3. Streaming JSONL output: flushes each case immediately and frees `ModelCache`
     before advancing to the next case.

Examples
--------
Offline mini-model round-trip (no GGUF files needed):
    python3 verification/snapshot.py --record --out /tmp/mini_ref.jsonl --mini --disable-kernels
    python3 verification/snapshot.py --verify /tmp/mini_ref.jsonl --mini --disable-kernels
    python3 verification/snapshot.py --verify /tmp/mini_ref.jsonl --mini

Real Qwen4-35B-A3B model:
    python3 verification/snapshot.py --record --out baseline_snapshot.jsonl \\
        --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \\
        --vocab /path/to/tiktoken.model --disable-kernels
    python3 verification/snapshot.py --verify baseline_snapshot.jsonl \\
        --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \\
        --vocab /path/to/tiktoken.model
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from qwen4 import chat_template as CT
from qwen4 import generate as G
from qwen4 import layers as L
from qwen4 import model as M
from qwen4.attention import AttentionCache
from qwen4.config import CONFIG, Qwen4Config
from qwen4.deltanet import DeltaNetState
from qwen4.ple import PLEState
from verification import GOLDEN_PATH, PROMPTS_PATH

SCHEMA_VERSION = 1
DEFAULT_TOP_K = 64
_HASH_CHUNK_BYTES = 65536


# ------------------------------------------------------------------ hashing & sketches
def sha256_array(arr: np.ndarray, dtype=np.float32) -> str:
    """Compute SHA-256 of an array's raw C-contiguous bytes in `dtype` with ~0 extra RAM."""
    a = np.asarray(arr)
    if a.size == 0:
        return hashlib.sha256().hexdigest()
    if a.dtype == dtype and a.flags.c_contiguous:
        return hashlib.sha256(memoryview(a).cast("B")).hexdigest()
    h = hashlib.sha256()
    itemsize = np.dtype(dtype).itemsize
    if a.ndim <= 1:
        step = max(1, _HASH_CHUNK_BYTES // itemsize)
        for i in range(0, a.shape[0], step):
            chunk = np.ascontiguousarray(a[i:i + step], dtype=dtype)
            h.update(memoryview(chunk).cast("B"))
        return h.hexdigest()
    row_bytes = int(np.prod(a.shape[1:])) * itemsize
    rows_per_chunk = max(1, _HASH_CHUNK_BYTES // max(row_bytes, 1))
    for i in range(0, a.shape[0], rows_per_chunk):
        chunk = np.ascontiguousarray(a[i:i + rows_per_chunk], dtype=dtype)
        h.update(memoryview(chunk).cast("B"))
    return h.hexdigest()


def array_stats(arr: np.ndarray) -> dict[str, Any]:
    """Scalar summary stats without copying `arr`."""
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "l2_norm": 0.0, "has_nan": False, "has_inf": False}
    has_nan = bool(np.isnan(flat).any())
    has_inf = bool(np.isinf(flat).any())
    if has_nan:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan"),
                "l2_norm": float("nan"), "has_nan": True, "has_inf": has_inf}
    # Compute mean & L2 in float64 using chunked accumulation to avoid allocating a float64 copy
    s = 0.0
    sq = 0.0
    step = 16384
    for i in range(0, flat.size, step):
        c = flat[i:i + step].astype(np.float64)
        s += float(c.sum())
        sq += float(np.dot(c, c))
    return {
        "min": float(flat.min()),
        "max": float(flat.max()),
        "mean": s / flat.size,
        "l2_norm": math.sqrt(sq),
        "has_nan": False,
        "has_inf": has_inf,
    }


def logit_sketch(logits_1d: np.ndarray, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    """Build a compact (~1.5 KB) exact-hash + top-k numerical sketch for one logit vector."""
    v = np.asarray(logits_1d, dtype=np.float32).reshape(-1)
    k = min(top_k, v.shape[0])
    greedy_id = int(np.argmax(v))

    if k == v.shape[0]:
        top_ids = np.argsort(-v, kind="stable")[:k]
    else:
        thresh = np.partition(v, v.shape[0] - k)[v.shape[0] - k]
        cand = np.flatnonzero(v >= thresh)
        order = np.argsort(-v[cand], kind="stable")[:k]
        top_ids = cand[order]

    top_vals = v[top_ids]
    margin = float(np.float32(top_vals[0]) - np.float32(top_vals[1])) if k >= 2 else 0.0
    return {
        "logits_sha256": sha256_array(v, np.float32),
        "greedy_id": greedy_id,
        "top_ids": [int(i) for i in top_ids],
        "top_values": [float(x) for x in top_vals],
        "margin_top1_top2": margin,
        "stats": array_stats(v),
    }


def _state_hashes(layer_state: Any) -> dict[str, str]:
    if isinstance(layer_state, DeltaNetState):
        return {
            "kind": "deltanet",
            "conv": sha256_array(layer_state.conv, np.float32),
            "ssm": sha256_array(layer_state.ssm, np.float32),
        }
    if isinstance(layer_state, AttentionCache):
        return {
            "kind": "attention",
            "k": sha256_array(layer_state.k, np.float32),
            "v": sha256_array(layer_state.v, np.float32),
            "idx_groups": sha256_array(layer_state.idx_groups, np.float32),
            "idx_tail": sha256_array(layer_state.idx_tail, np.float32),
        }
    return {}


def _ple_hashes(ple_state: PLEState) -> dict[str, str]:
    return {
        "ids": sha256_array(ple_state.ids, np.int64),
        "conv": sha256_array(ple_state.conv, np.float32),
    }


# ------------------------------------------------------------------ prompt loading
def expand_case_messages(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Return OpenAI-style messages for a prompt suite case (expanding `repeat_filler` if present)."""
    if "messages" in case:
        return case["messages"]
    rf = case.get("repeat_filler")
    if rf is None:
        raise ValueError(f"case {case.get('id')!r} has neither 'messages' nor 'repeat_filler'")
    parts = [rf["prefix"]]
    tmpl = rf["line_template"]
    for i in range(int(rf["count"])):
        parts.append(tmpl.format(i=i, a=(i * 17 + 3) % 997, b=(i * 31 + 11) % 991, c=(i * 257 + 0x1A3) & 0xFFFF))
    parts.append(rf["suffix"])
    return [{"role": "user", "content": "".join(parts)}]


def load_prompt_suite(
    prompts_path: Path | str = PROMPTS_PATH,
    *,
    include_long_context: bool = False,
    case_ids: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load `verification/prompts.json` and return `(suite_meta, selected_cases)`."""
    path = Path(prompts_path)
    suite = json.loads(path.read_text(encoding="utf-8"))
    cases = list(suite["cases"])
    if include_long_context:
        cases.extend(suite.get("long_context_optional", []))
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c["id"] in wanted]
        missing = wanted - {c["id"] for c in cases}
        if missing:
            raise ValueError(f"Unknown case id(s): {sorted(missing)}")
    return suite, cases


def mini_cases(golden_path: Path | str = GOLDEN_PATH) -> list[dict[str, Any]]:
    """Compact deterministic token-ID test cases for the 4-layer quantized mini-model."""
    with np.load(golden_path, allow_pickle=False) as g:
        golden_prompt = [int(x) for x in g["model_prompt_ids"].tolist()]
    rng = np.random.default_rng(20261221)
    chunk_prompt = [int(x) for x in rng.integers(0, 495, size=70)]
    chunk_prompt[31] = 500  # mid-prompt PLE EOS inside chunk 0
    short_prompt = [int(x) for x in rng.integers(0, 495, size=8)]
    return [
        {
            "id": "mini_golden_ple_eos",
            "category": "mini_golden_prefill_decode",
            "prompt_ids": golden_prompt,
            "max_new_tokens": 4,
        },
        {
            "id": "mini_deltanet_chunk_70",
            "category": "mini_deltanet_chunk_and_qsa_sparse",
            "prompt_ids": chunk_prompt,
            "max_new_tokens": 4,
        },
        {
            "id": "mini_autoregressive_8tok",
            "category": "mini_autoregressive_decode",
            "prompt_ids": short_prompt,
            "max_new_tokens": 8,
        },
    ]


# ------------------------------------------------------------------ instrumented forward
def forward_with_fingerprints(
    ids: list[int] | np.ndarray,
    weights,
    cache: M.ModelCache | None,
    cfg: Qwen4Config,
    *,
    top_k: int = DEFAULT_TOP_K,
    progress=None,
) -> tuple[np.ndarray, M.ModelCache, dict[str, Any]]:
    """Run one forward pass (prefill or 1-token decode) and return `(last_logits, cache, step_record)`.

    Calls the exact production `qwen4.model.decoder_layer` and `hc_mix`/`lm_head`,
    computing SHA-256 digests immediately after each layer without retaining any
    intermediate tensors.
    """
    ids_arr = np.asarray(ids, dtype=np.int64).reshape(-1)
    T = ids_arr.shape[0]
    if T == 0:
        raise ValueError("forward_with_fingerprints() needs at least one token")
    if cache is None:
        cache = M.ModelCache(layers=[None] * cfg.n_layers)
    positions = cache.length + np.arange(T)

    t_step0 = time.perf_counter()
    hyper = L.hc_expand(M.embed(ids_arr, weights), cfg.hc_count)
    layers_fp: list[dict[str, Any]] = []
    for layer in range(cfg.n_layers):
        t0 = time.perf_counter()
        hyper = M.decoder_layer(hyper, ids_arr, layer, weights, cache, positions, cfg)
        entry: dict[str, Any] = {
            "l": layer,
            "hyper": sha256_array(hyper, np.float32),
            "state": _state_hashes(cache.layers[layer]),
        }
        if layer in cache.ple:
            entry["ple"] = _ple_hashes(cache.ple[layer])
        layers_fp.append(entry)
        if progress is not None:
            progress(layer, time.perf_counter() - t0)
    cache.length += T

    mixed = L.hc_mix(
        hyper,
        weights.get("output_hc_norm.weight"),
        weights.get("output_hc_down.weight"),
        weights.get("output_hc_up.weight"),
        cfg.rms_norm_eps,
        cfg.hc_count,
        with_inject=False,
    )
    mixed_sha = sha256_array(mixed, np.float32)
    last_logits = M.lm_head(mixed[-1:], weights)[0]
    del hyper, mixed

    sketch = logit_sketch(last_logits, top_k=top_k)
    step_rec: dict[str, Any] = {
        "n_input_tokens": int(T),
        "elapsed_s": round(time.perf_counter() - t_step0, 4),
        "layers": layers_fp,
        "mixed_sha256": mixed_sha,
        **sketch,
    }
    return last_logits, cache, step_rec


def run_case(
    case_id: str,
    prompt_ids: list[int],
    max_new_tokens: int,
    weights,
    cfg: Qwen4Config,
    *,
    stop_ids: tuple[int, ...] = G.STOP_IDS,
    top_k: int = DEFAULT_TOP_K,
    save_final_logits: bool = False,
    on_step=None,
    progress=None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Run prefill + greedy decode for one case, streaming out intermediate states immediately.

    `on_step(step_name, step_rec, last_logits)`: optional callback invoked immediately
    after each step while `last_logits` is still live (used by `--verify` so full
    logits are never accumulated across steps).
    """
    cache: M.ModelCache | None = None
    steps: list[dict[str, Any]] = []
    generated_ids: list[int] = []
    final_logits: np.ndarray | None = None

    last_logits, cache, prefill_rec = forward_with_fingerprints(
        prompt_ids, weights, cache, cfg, top_k=top_k, progress=progress
    )
    prefill_rec["step"] = "prefill"
    steps.append(prefill_rec)
    if on_step is not None:
        on_step("prefill", prefill_rec, last_logits)

    for step_idx in range(max_new_tokens):
        nxt = int(prefill_rec["greedy_id"] if step_idx == 0 else steps[-1]["greedy_id"])
        if nxt in stop_ids:
            break
        generated_ids.append(nxt)
        if len(generated_ids) == max_new_tokens:
            break
        last_logits, cache, dec_rec = forward_with_fingerprints(
            [nxt], weights, cache, cfg, top_k=top_k
        )
        step_name = f"decode_{step_idx}"
        dec_rec["step"] = step_name
        dec_rec["input_token"] = nxt
        steps.append(dec_rec)
        if on_step is not None:
            on_step(step_name, dec_rec, last_logits)

    if save_final_logits:
        final_logits = np.ascontiguousarray(last_logits, dtype=np.float32).copy()

    # Release all KV/DeltaNet/PLE state immediately before returning
    del cache, last_logits
    gc.collect()

    case_record = {
        "type": "case",
        "id": case_id,
        "prompt_len": len(prompt_ids),
        "prompt_ids_sha256": sha256_array(np.asarray(prompt_ids, dtype=np.int64), np.int64),
        "max_new_tokens": int(max_new_tokens),
        "generated_ids": generated_ids,
        "steps": steps,
    }
    return case_record, final_logits


# ------------------------------------------------------------------ comparison logic
def _compare_step_hashes(
    base_step: dict[str, Any],
    cand_step: dict[str, Any],
) -> tuple[bool, dict[str, Any] | None]:
    """Compare all SHA-256 digests of one step in execution order.

    Returns `(all_exact, first_divergence_or_None)`.
    """
    step_name = base_step["step"]
    base_layers = base_step["layers"]
    cand_layers = cand_step["layers"]
    if len(base_layers) != len(cand_layers):
        return False, {
            "step": step_name,
            "layer": None,
            "component": f"n_layers ({len(cand_layers)} vs {len(base_layers)})",
        }

    for bl, cl in zip(base_layers, cand_layers):
        layer_idx = bl["l"]
        # 1. PLE (runs before attention/DeltaNet inside decoder_layer)
        if "ple" in bl or "ple" in cl:
            bp, cp = bl.get("ple", {}), cl.get("ple", {})
            for key in ("ids", "conv"):
                if bp.get(key) != cp.get(key):
                    return False, {"step": step_name, "layer": layer_idx, "component": f"ple.{key}"}

        # 2. Token mixer state (DeltaNet or Attention cache)
        bs, cs = bl.get("state", {}), cl.get("state", {})
        if bs.get("kind") != cs.get("kind"):
            return False, {"step": step_name, "layer": layer_idx, "component": "state.kind"}
        state_keys = ("conv", "ssm") if bs.get("kind") == "deltanet" else ("k", "v", "idx_groups", "idx_tail")
        for key in state_keys:
            if bs.get(key) != cs.get(key):
                return False, {
                    "step": step_name,
                    "layer": layer_idx,
                    "component": f"{bs.get('kind', 'state')}.{key}",
                }

        # 3. Layer output `hyper` (after MoE + hc_inject)
        if bl["hyper"] != cl["hyper"]:
            return False, {
                "step": step_name,
                "layer": layer_idx,
                "component": "hyper (post-MoE)",
            }

    if base_step["mixed_sha256"] != cand_step["mixed_sha256"]:
        return False, {"step": step_name, "layer": None, "component": "output_hc_mix"}

    if base_step["logits_sha256"] != cand_step["logits_sha256"]:
        return False, {"step": step_name, "layer": None, "component": "lm_head.logits"}

    return True, None


def _logit_drift_metrics(
    base_step: dict[str, Any],
    cand_step: dict[str, Any],
    cand_full_logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute top-k quantitative drift metrics for one step."""
    base_ids = base_step["top_ids"]
    base_vals = np.asarray(base_step["top_values"], dtype=np.float64)

    if cand_full_logits is not None:
        cand_vals = np.asarray(cand_full_logits[base_ids], dtype=np.float64)
        n_compared = len(base_ids)
    else:
        cand_map = dict(zip(cand_step["top_ids"], cand_step["top_values"]))
        shared_idx = [i for i, tid in enumerate(base_ids) if tid in cand_map]
        n_compared = len(shared_idx)
        if n_compared == 0:
            return {
                "n_compared": 0,
                "max_abs": float("inf"),
                "max_rel": float("inf"),
                "cosine_sim": 0.0,
                "top1_match": base_step["greedy_id"] == cand_step["greedy_id"],
                "top5_overlap": len(set(base_ids[:5]) & set(cand_step["top_ids"][:5])),
            }
        base_vals = base_vals[shared_idx]
        cand_vals = np.asarray([cand_map[base_ids[i]] for i in shared_idx], dtype=np.float64)

    diff = np.abs(cand_vals - base_vals)
    max_abs = float(diff.max()) if n_compared else 0.0
    denom = np.maximum(np.abs(base_vals), 1e-8)
    max_rel = float((diff / denom).max()) if n_compared else 0.0
    na = float(np.linalg.norm(base_vals))
    nb = float(np.linalg.norm(cand_vals))
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = float(np.dot(base_vals, cand_vals) / (na * nb))

    return {
        "n_compared": n_compared,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "cosine_sim": cos,
        "top1_match": base_step["greedy_id"] == cand_step["greedy_id"],
        "top5_overlap": len(set(base_ids[:5]) & set(cand_step["top_ids"][:5])),
    }


def compare_cases(
    base_case: dict[str, Any],
    cand_case: dict[str, Any],
    live_step_metrics: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare one baseline case record against a candidate case record."""
    base_steps = base_case["steps"]
    cand_steps = cand_case["steps"]
    n_common = min(len(base_steps), len(cand_steps))

    bit_exact = (
        base_case["prompt_ids_sha256"] == cand_case["prompt_ids_sha256"]
        and base_case["generated_ids"] == cand_case["generated_ids"]
        and len(base_steps) == len(cand_steps)
    )
    first_div: dict[str, Any] | None = None
    step_reports: list[dict[str, Any]] = []

    for i in range(n_common):
        bs, cs = base_steps[i], cand_steps[i]
        step_exact, div = _compare_step_hashes(bs, cs)
        if not step_exact:
            bit_exact = False
            if first_div is None:
                first_div = div
        if live_step_metrics is not None and bs["step"] in live_step_metrics:
            metrics = live_step_metrics[bs["step"]]
        else:
            metrics = _logit_drift_metrics(bs, cs, None)
        step_reports.append({
            "step": bs["step"],
            "bit_exact": step_exact,
            "first_divergence": div,
            **metrics,
        })

    base_gen = base_case["generated_ids"]
    cand_gen = cand_case["generated_ids"]
    prefix_match = 0
    for a, b in zip(base_gen, cand_gen):
        if a == b:
            prefix_match += 1
        else:
            break

    max_abs = max((r["max_abs"] for r in step_reports), default=0.0)
    max_rel = max((r["max_rel"] for r in step_reports), default=0.0)
    min_cos = min((r["cosine_sim"] for r in step_reports), default=1.0)
    top1_matches = sum(1 for r in step_reports if r["top1_match"])
    min_top5 = min((r["top5_overlap"] for r in step_reports), default=5)
    mean_top5 = (sum(r["top5_overlap"] for r in step_reports) / len(step_reports)) if step_reports else 5.0

    return {
        "id": base_case["id"],
        "verdict": "BIT-EXACT" if bit_exact else "DRIFT",
        "bit_exact": bit_exact,
        "first_divergence": first_div,
        "steps_compared": n_common,
        "generated_tokens_exact_match": base_gen == cand_gen,
        "matching_prefix_tokens": prefix_match,
        "baseline_generated_len": len(base_gen),
        "candidate_generated_len": len(cand_gen),
        "max_abs": max_abs,
        "max_rel": max_rel,
        "min_cosine_sim": min_cos,
        "top1_match_count": top1_matches,
        "top1_match_all": top1_matches == len(step_reports),
        "min_top5_overlap": min_top5,
        "mean_top5_overlap": mean_top5,
        "steps": step_reports,
    }


def format_report(case_results: list[dict[str, Any]], header_info: str = "") -> str:
    """Format a human-readable verification table and divergence summary."""
    lines: list[str] = []
    if header_info:
        lines.append(header_info)
    lines.append(
        f"{'CASE':32s} {'VERDICT':10s} {'TOK':7s} {'TOP1':7s} {'TOP5':6s} "
        f"{'MAX_ABS':10s} {'MAX_REL':10s} {'COSINE':10s} FIRST_DIVERGENCE"
    )
    lines.append("-" * 124)
    for r in case_results:
        tok_str = "EXACT" if r["generated_tokens_exact_match"] else f"{r['matching_prefix_tokens']}/{r['baseline_generated_len']}"
        top1_str = f"{r['top1_match_count']}/{r['steps_compared']}"
        top5_str = f"{r['min_top5_overlap']}/5"
        div = r["first_divergence"]
        if div is None:
            div_str = "-"
        else:
            layer_str = f"L{div['layer']}" if div["layer"] is not None else "head"
            div_str = f"{div['step']} {layer_str} {div['component']}"
        lines.append(
            f"{r['id']:32s} {r['verdict']:10s} {tok_str:7s} {top1_str:7s} {top5_str:6s} "
            f"{r['max_abs']:10.3e} {r['max_rel']:10.3e} {r['min_cosine_sim']:10.7f} {div_str}"
        )
    n_exact = sum(1 for r in case_results if r["bit_exact"])
    n_tok = sum(1 for r in case_results if r["generated_tokens_exact_match"])
    lines.append("-" * 124)
    lines.append(
        f"SUMMARY: {n_exact}/{len(case_results)} cases BIT-EXACT (0 ULP), "
        f"{n_tok}/{len(case_results)} cases exact generated-token match."
    )
    return "\n".join(lines)


# ------------------------------------------------------------------ backend loader
def _kernels_status() -> tuple[bool, str]:
    if os.environ.get("QWEN4_DISABLE_KERNELS") == "1":
        return False, "disabled"
    try:
        from qwen4 import kernels
        if kernels.is_available():
            return True, kernels.active_isa()
    except Exception:
        pass
    return False, "unavailable"


def _load_backend(args):
    """Return `(cfg, weights, stop_ids, prepared_cases, cleanup_fn)`."""
    if args.mini:
        from verification.generate_golden import load_mini_model
        cfg, weights = load_mini_model(args.golden)
        cases = mini_cases(args.golden)
        if args.case:
            wanted = set(args.case)
            cases = [c for c in cases if c["id"] in wanted]
            if not cases:
                raise ValueError(f"No mini cases matched {sorted(wanted)}")
        stop_ids = (cfg.eos_token_id, cfg.pad_token_id)
        return cfg, weights, stop_ids, cases, (lambda: None)

    if not args.model or not args.vocab:
        raise SystemExit("Real-model mode requires --model and --vocab (or pass --mini for offline mode).")

    from qwen4.gguf import GGUFModel
    from qwen4.tokenizer import Qwen4BPE
    from qwen4.weights import WeightStore

    tok = Qwen4BPE(args.vocab)
    _, raw_cases = load_prompt_suite(
        args.prompts,
        include_long_context=args.include_long_context,
        case_ids=args.case,
    )
    prepared = []
    for c in raw_cases:
        msgs = expand_case_messages(c)
        segs = CT.render(msgs, tools=c.get("tools"), reasoning_effort=c.get("reasoning_effort", "off"))
        ids = CT.to_token_ids(segs, tok)
        prepared.append({
            "id": c["id"],
            "category": c.get("category", ""),
            "prompt_ids": ids,
            "max_new_tokens": int(c["max_new_tokens"]),
        })

    gguf_model = GGUFModel(args.model)
    weights = WeightStore(gguf_model, int(args.budget_gb * 1e9))
    return CONFIG, weights, G.STOP_IDS, prepared, gguf_model.close


# ------------------------------------------------------------------ record / verify / compare
def record_snapshot(
    out_path: Path | str,
    cfg: Qwen4Config,
    weights,
    cases: list[dict[str, Any]],
    *,
    mode: str,
    stop_ids: tuple[int, ...] = G.STOP_IDS,
    top_k: int = DEFAULT_TOP_K,
    save_final_logits: bool = False,
    prompts_path: Path | str | None = None,
    verbose: bool = True,
) -> Path:
    """Stream-record all cases to a JSONL snapshot file, flushing after every case."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    k_enabled, active_isa = _kernels_status()

    sidecar_path = out.with_suffix(out.suffix + ".final_logits.npz") if save_final_logits else None
    header = {
        "type": "header",
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "kernels_enabled": k_enabled,
        "active_isa": active_isa,
        "top_k": top_k,
        "n_layers": cfg.n_layers,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "case_ids": [c["id"] for c in cases],
        "final_logits_file": sidecar_path.name if sidecar_path else None,
        "prompts_sha256": (
            hashlib.sha256(Path(prompts_path).read_bytes()).hexdigest()
            if prompts_path and Path(prompts_path).exists()
            else None
        ),
    }

    final_logits_map: dict[str, np.ndarray] = {}
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps(header, separators=(",", ":")) + "\n")
        f.flush()
        for c in cases:
            t0 = time.perf_counter()
            rec, final_lg = run_case(
                c["id"],
                c["prompt_ids"],
                c["max_new_tokens"],
                weights,
                cfg,
                stop_ids=stop_ids,
                top_k=top_k,
                save_final_logits=save_final_logits,
            )
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            f.flush()
            if save_final_logits and final_lg is not None:
                final_logits_map[c["id"]] = final_lg
            if verbose:
                print(
                    f"[record] {c['id']:30s} prefill={len(c['prompt_ids']):4d} "
                    f"gen={len(rec['generated_ids']):2d} ({time.perf_counter() - t0:.2f}s)",
                    file=sys.stderr,
                    flush=True,
                )
            del rec, final_lg
            gc.collect()

    if sidecar_path is not None and final_logits_map:
        np.savez_compressed(sidecar_path, **final_logits_map)
        del final_logits_map
        gc.collect()

    return out


def _iter_jsonl_cases(path: Path | str):
    """Yield `(header, case_iter)` streaming one JSON line at a time."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        first = f.readline()
        if not first:
            raise ValueError(f"Empty snapshot file: {p}")
        header = json.loads(first)
        if header.get("type") != "header":
            raise ValueError(f"Missing header record in {p}")
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("type") == "case":
                yield header, obj


def verify_snapshot(
    baseline_path: Path | str,
    cfg: Qwen4Config,
    weights,
    cases: list[dict[str, Any]],
    *,
    stop_ids: tuple[int, ...] = G.STOP_IDS,
    top_k: int | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Stream-verify current model against a recorded baseline JSONL snapshot."""
    case_map = {c["id"]: c for c in cases}
    results: list[dict[str, Any]] = []

    for header, base_case in _iter_jsonl_cases(baseline_path):
        cid = base_case["id"]
        if cid not in case_map:
            continue
        c = case_map[cid]
        k = top_k if top_k is not None else int(header.get("top_k", DEFAULT_TOP_K))
        base_by_step = {s["step"]: s for s in base_case["steps"]}
        live_metrics: dict[str, dict[str, Any]] = {}

        def on_step(step_name: str, cand_step: dict[str, Any], cand_logits: np.ndarray):
            bs = base_by_step.get(step_name)
            if bs is not None:
                live_metrics[step_name] = _logit_drift_metrics(bs, cand_step, cand_logits)

        t0 = time.perf_counter()
        cand_case, _ = run_case(
            cid,
            c["prompt_ids"],
            c["max_new_tokens"],
            weights,
            cfg,
            stop_ids=stop_ids,
            top_k=k,
            save_final_logits=False,
            on_step=on_step,
        )
        res = compare_cases(base_case, cand_case, live_step_metrics=live_metrics)
        results.append(res)
        if verbose:
            print(
                f"[verify] {cid:30s} {res['verdict']:9s} cos={res['min_cosine_sim']:.7f} "
                f"max_abs={res['max_abs']:.3e} ({time.perf_counter() - t0:.2f}s)",
                file=sys.stderr,
                flush=True,
            )
        del base_case, cand_case, live_metrics
        gc.collect()

    return results


def compare_snapshot_files(baseline_path: Path | str, candidate_path: Path | str) -> list[dict[str, Any]]:
    """Compare two saved JSONL snapshot files offline without loading any model."""
    cand_by_id: dict[str, dict[str, Any]] = {}
    for _, cc in _iter_jsonl_cases(candidate_path):
        cand_by_id[cc["id"]] = cc
    results: list[dict[str, Any]] = []
    for _, bc in _iter_jsonl_cases(baseline_path):
        cc = cand_by_id.get(bc["id"])
        if cc is None:
            continue
        results.append(compare_cases(bc, cc))
    return results


# ------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Memory-efficient streaming bit-exactness snapshot recorder and verifier for Qwen4."
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="Record a new streaming JSONL snapshot.")
    mode.add_argument("--verify", metavar="BASELINE", help="Verify live engine against a baseline JSONL snapshot.")
    mode.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"),
                      help="Compare two already-recorded JSONL snapshots offline.")

    ap.add_argument("--out", help="Output JSONL path (required for --record).")
    ap.add_argument("--mini", action="store_true",
                    help="Use the offline 4-layer quantized mini-model from verification/golden.npz.")
    ap.add_argument("--golden", default=str(GOLDEN_PATH), help="Path to golden.npz (for --mini).")
    ap.add_argument("--model", help="Path to shard 1 of Qwen4 GGUF model.")
    ap.add_argument("--vocab", help="Path to tiktoken.model vocab file.")
    ap.add_argument("--prompts", default=str(PROMPTS_PATH), help="Path to prompts.json.")
    ap.add_argument("--budget-gb", type=float, default=10.0, help="RAM budget (GB) for WeightStore.")
    ap.add_argument("--case", action="append", help="Run only specific case id(s) (repeatable).")
    ap.add_argument("--include-long-context", action="store_true",
                    help="Also include long_context_optional (>2,048-token QSA stress) cases.")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-k logits to store per step (default 64).")
    ap.add_argument("--save-final-logits", action="store_true",
                    help="Also write compressed float32 final-step logits to a sidecar .final_logits.npz.")
    ap.add_argument("--disable-kernels", action="store_true",
                    help="Force pure NumPy reference path (QWEN4_DISABLE_KERNELS=1).")
    ap.add_argument("--strict", action="store_true",
                    help="Return exit code 1 unless every case is BIT-EXACT (0 ULP).")
    ap.add_argument("--min-cosine", type=float, default=None,
                    help="Return exit code 1 if any case has min_cosine_sim below this threshold.")
    ap.add_argument("--require-token-match", action="store_true",
                    help="Return exit code 1 if any case's generated tokens differ from baseline.")
    ap.add_argument("--report-json", help="Optional path to write full JSON comparison report.")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-case stderr progress lines.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    prev_disable = os.environ.get("QWEN4_DISABLE_KERNELS")
    if args.disable_kernels:
        os.environ["QWEN4_DISABLE_KERNELS"] = "1"

    try:
        if args.compare:
            results = compare_snapshot_files(args.compare[0], args.compare[1])
            print(format_report(results, header_info=f"Compare: {args.compare[0]} vs {args.compare[1]}"))
            if args.report_json:
                Path(args.report_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
            return _check_exit_code(results, args)

        cfg, weights, stop_ids, cases, cleanup = _load_backend(args)
        try:
            if args.record:
                if not args.out:
                    ap.error("--record requires --out PATH")
                out = record_snapshot(
                    args.out,
                    cfg,
                    weights,
                    cases,
                    mode="mini" if args.mini else "gguf",
                    stop_ids=stop_ids,
                    top_k=args.top_k,
                    save_final_logits=args.save_final_logits,
                    prompts_path=None if args.mini else args.prompts,
                    verbose=not args.quiet,
                )
                sz_kb = out.stat().st_size / 1024.0
                print(f"Recorded {len(cases)} cases to {out} ({sz_kb:.1f} KB)")
                return 0

            k_enabled, isa = _kernels_status()
            results = verify_snapshot(
                args.verify,
                cfg,
                weights,
                cases,
                stop_ids=stop_ids,
                verbose=not args.quiet,
            )
            hdr = f"Verify vs {args.verify} (mode={'mini' if args.mini else 'gguf'}, kernels={k_enabled}/{isa})"
            print(format_report(results, header_info=hdr))
            if args.report_json:
                Path(args.report_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
            return _check_exit_code(results, args)
        finally:
            cleanup()
    finally:
        if args.disable_kernels:
            if prev_disable is None:
                os.environ.pop("QWEN4_DISABLE_KERNELS", None)
            else:
                os.environ["QWEN4_DISABLE_KERNELS"] = prev_disable


def _check_exit_code(results: list[dict[str, Any]], args) -> int:
    if not results:
        return 1
    if args.strict and not all(r["bit_exact"] for r in results):
        return 1
    if args.require_token_match and not all(r["generated_tokens_exact_match"] for r in results):
        return 1
    if args.min_cosine is not None and any(r["min_cosine_sim"] < args.min_cosine for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
