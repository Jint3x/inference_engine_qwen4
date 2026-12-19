# Qwen4 Bit-Exactness Verification Suite

This directory holds the self-contained verification dataset, offline golden archive,
and memory-efficient streaming snapshot tool used to validate optimizations (#1–#10)
on `Qwen4-35B-A3B-Q4_K_M` without exceeding the 15.7 GB RAM budget.

## Contents

- `prompts.json` — Compact deterministic prompt suite (**1,230 estimated total tokens**:
  1,138 prefill + 92 greedy decode across 8 diverse cases), plus an opt-in
  `long_context_optional` section (>2,048 tokens for QSA sparse selection stress).
- `generate_golden.py` — Deterministic generator for `golden.npz` (pure NumPy reference
  path, `QWEN4_DISABLE_KERNELS=1`).
- `golden.npz` — Compact (~384 KB) offline golden archive covering all GGUF dequantizers,
  norms, router tie-breaking, DeltaNet (T=70 chunk boundary + decode), QSA sparse
  attention (T=20 > budget + decode), and a 4-layer quantized mini-model (DeltaNet,
  DeltaNet+PLE, DeltaNet, QSA) with SHA-256 weight manifest.
- `snapshot.py` — Streaming JSONL snapshot recorder, live verifier, and offline
  snapshot comparator (< 5 MB extra RAM, < 5 MB on disk).

## Prompt Suite Coverage (`prompts.json`)

| Case | Category | Effort | Prefill (est.) | Decode | Total (est.) |
|---|---|---:|---:|---:|---:|
| `factual_short_no_think` | Baseline greedy | `off` | 58 | 10 | 68 |
| `arithmetic_reasoning_high` | Thinking mode | `high` | 97 | 16 | 113 |
| `system_and_multiturn` | Multi-turn + system | `off` | 157 | 8 | 165 |
| `unicode_multibyte_engram` | UTF-8 / emoji / Engram n-grams | `off` | 116 | 12 | 128 |
| `special_token_injection_safety` | Protocol vs data safety | `off` | 120 | 10 | 130 |
| `tool_call_xml_roundtrip` | Tool-call XML + tool turn | `off` | 267 | 12 | 279 |
| `code_and_moe_diversity` | Code + MoE routing diversity | `off` | 149 | 16 | 165 |
| `deltanet_chunk_boundary` | DeltaNet >64-token multi-chunk | `off` | 174 | 8 | 182 |
| **Default Total** | **8 cases** | | **1,138** | **92** | **1,230** |

## Usage

### 1. Real Qwen4-35B-A3B Model

Record a baseline snapshot once (pure NumPy reference):

```bash
python3 verification/snapshot.py --record \
  --out baseline_snapshot.jsonl \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --vocab /path/to/tiktoken.model \
  --disable-kernels
```

Verify after an optimization:

```bash
# Require strict 0-ULP bit-exactness (for bit-exact optimizations):
python3 verification/snapshot.py --verify baseline_snapshot.jsonl \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --vocab /path/to/tiktoken.model \
  --strict

# Allow expected float/quantization drift while checking cosine & token agreement:
python3 verification/snapshot.py --verify baseline_snapshot.jsonl \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --vocab /path/to/tiktoken.model \
  --min-cosine 0.999 --require-token-match
```

Add `--include-long-context` to also run the >2,048-token QSA sparse stress case,
or `--save-final-logits` to write a compressed sidecar `.final_logits.npz`.

### 2. Offline Mini-Model (No GGUF Files Required)

```bash
python3 verification/snapshot.py --record --out /tmp/mini_ref.jsonl --mini --disable-kernels
python3 verification/snapshot.py --verify /tmp/mini_ref.jsonl --mini --disable-kernels --strict
python3 verification/snapshot.py --verify /tmp/mini_ref.jsonl --mini
```

### 3. Automated Test Suite

```bash
python3 -m pytest -q tests/test_bit_exactness.py
```

## Snapshot Design & Memory Budget

- **0-ULP digests:** Every layer output (`hyper`), cache state (`DeltaNetState.conv`/`.ssm`,
  `AttentionCache.k`/`.v`/`.idx_groups`/`.idx_tail`, `PLEState.ids`/`.conv`), final
  `output_hc_mix`, and full logit vector is hashed in-place via zero-copy `memoryview`
  SHA-256 (32 bytes each; non-contiguous slices hash in <= 64 KB chunks).
- **Compact logit sketches:** Each step saves only top-64 `(id, float32_value)` pairs,
  greedy token ID, top-1/top-2 margin, and scalar stats (`min`, `max`, `mean`, `l2_norm`).
- **Streaming flush:** Each case is flushed to JSONL immediately and its `ModelCache`
  is discarded before starting the next case, keeping peak extra RAM < 5 MB and typical
  full-model snapshots < 1 MB on disk.
