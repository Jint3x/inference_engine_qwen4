# AGENTS.md

Working rules and decisions for anyone (person or AI agent) working on this repo.
`README.md` describes the project; this file records how we work and what we decided, and why.

## Working rules

- **Every `git push` needs the owner's explicit approval**, each time. Committing locally is fine; pushing is not, even if a tool or hook asks for it.
- `README.md` lists only decided items, never defaults or options that might change.
- Correctness first, speed later. Every component is checked against a reference: Qwen's own code, the `gguf` package, or transformers, before it is used.
- Everything is Python (NumPy allowed).

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-18 | Model hyperparameters are hard-coded in `qwen4/config.py` and checked against the GGUF metadata at load time. | One model, so no general config loader; the check catches a wrong checkpoint. |
| 2026-12-18 | `qwen4/gguf.py` is a tiny parser: header and tensor table only, a name → location index across the 3 shards, and zero-copy views of the memory-mapped bytes. | The offsets depend on the file, so they can't be hard-coded. |
| 2026-12-18 | Weights reused on every token stay in RAM as float32, as long as they fit a RAM budget (default about 10 GB, adjustable). Priority order: shared experts, then the other dense weights, then the output head. Whatever doesn't fit stays quantized and is dequantized on each use, with identical results. | About 9.8 GB resident on a 15.7 GB machine leaves room for activations, state and the expert page cache. |
| 2026-12-18 | `token_embd` is kept quantized (0.54 GB) and only the needed rows are dequantized. | One row per token; float32 would cost 2 GB for nothing. |
| 2026-12-18 | Routed experts (8 of 256 per layer) and engram rows are read on demand. Expert slices are read whole and explicitly (`pread` or `MADV_WILLNEED`), never through page faults one 4 KB page at a time, and never with `MADV_RANDOM`. | Measured: page-fault reads are about 27 ms per expert versus 2.2 ms when cached (0.04 tok/s); `MADV_RANDOM` is about 25× slower again. |
| 2026-12-18 | Dequantizers (`qwen4/dequant.py`) are bit-identical to `gguf.quants.dequantize` and to ggml's C functions; `WeightStore` (`qwen4/weights.py`) implements the RAM budget: at 10 GB it holds 9.27 GB float32 plus 0.54 GB of `token_embd` bytes, loads in 5.1 s and uses 9.6 GB of process memory. | Measured. |
| 2026-12-18 | **Never-read data comes off the disk at only about 27 MB/s** (30–180 ms per random read). The 3 GB/s figure holds only for data the host has already cached. The first pass over all 960 expert slices took 135 s; the second took 3.5 s. Expect the first tokens to be very slow, and warm the cache if needed. | Measured during the dequantizer tests. |
| 2026-12-18 | A prompt is processed in batches (prefill), not one token at a time. | Estimated about 1.5–2 min for 500 tokens batched, versus about 22 min one by one. |
| 2026-12-18 | Every forward-pass component is tested against the real `transformers` 5.27.1 classes (torch CPU), on random inputs and on real GGUF weights, with a tolerance of 2e-5 of the largest reference value. The model-level test runs HF's own model cut to its first 4 layers (DeltaNet, DeltaNet + engram, DeltaNet, QSA) with real weights. | The 40-layer HF model does not fit in RAM; 4 layers cover every layer type. Measured max errors: 2e-7 to 1.3e-6 per component, 3.2e-6 over 4 layers. |
| 2026-12-18 | DeltaNet runs one token at a time for prompts too (HF uses 64-token chunks). | Simpler; a 70-token test shows the same result across a chunk boundary. |
| 2026-12-18 | Ties in top-k (experts, attention groups) go to the lower id. | torch does not define a tie order; it only matters when a tie falls exactly on the last place. |
| 2026-12-18 | First end-to-end run: greedy, "What is the capital of France? Answer in one short sentence." → "The capital of France is Paris." and a stop token. 7 tokens in 720 s from a cold disk (weights 69 s, prompt about 9.5 min). Second run with a warm cache: 37-token prompt, answer "4", 180 s (weights 5.4 s, prefill about 2–5 s per layer). | Measured. |
| 2026-12-18 | Known slow spot: engram rows are read one page fault at a time (576 rows took 91 s cold). Next: read engram rows and experts explicitly (see the rule above), then the compiled-code revision below. | Measured in the first run. |
| 2026-12-18 | Known gap: QSA's token selection only differs from plain causal attention beyond about 2,048 tokens of context. It is tested against HF with a deliberately tiny 8-token budget, never at real length. | Long-context runs are too slow to test today. |
| 2026-12-21 | Fused multi-ISA C kernels (`qwen4/kernels/`, `avx512_vnni`/`avx512`/`avx2`/`scalar`) handle `Q4_K` routed experts, `Q8_0` dense weights + `output.weight` (kept packed in RAM, freeing ~6.1 GiB; RSS 3.46–4.20 GiB vs 9.6 GB), and 4-core OpenMP (row-parallel + single-call batched MoE, 0-ULP deterministic across thread counts). Cold experts and Engram rows use offset-sorted, deduplicated, parallel `os.pread`. `Qwen4BPE.from_gguf()` loads the vocab directly from Shard 1 so `--vocab` is optional. | Measured on 4-vCPU Xeon (`avx512`, OpenMP 4T): weight load 3.2 s, Layer 1 Engram 4.7 ms decode / 0.38 s prefill (was 91 s cold), 35-tok prefill 8.17 s (4.28 tok/s). |
| 2026-12-21 | `qwen4/__init__.py` and `qwen4/generate.py` default `OPENBLAS_NUM_THREADS=1` and `OMP_WAIT_POLICY=PASSIVE` before NumPy/OpenMP load. | Measured: default OpenBLAS (4T) + spinning `libgomp` (4T) + I/O pool (4T) caused severe oversubscription on 4 vCPUs (2,820 ms/tok); fixing those two env defaults gave an instant 4.23× decode speedup to **666 ms/tok (1.50 tok/s median, 1.69 tok/s peak)**. Remaining decode top-3: `deltanet` 30L (170 ms, 25.6%), warm `os.pread` expert copy (152 ms, 22.9% vs 64 ms zero-copy mmap+compute), `hc_mix_ffn` BF16→f32 (93 ms, 13.9%). |

## Next revision: optimize with compiled code (after the engine works end to end)

The first version uses plain NumPy and stays as the **correctness reference**.
Once the whole engine runs and matches the reference outputs, start optimizing:

- **Compiled kernels** for the hot paths. The first choice is **Numba**, which keeps everything in Python files; a small C kernel through `ctypes` is the fallback.
- **Matrix-vector products directly on the quantized blocks** (Q4_K, Q8_0, IQ4_NL) instead of dequantizing whole experts into float32 first. Quantize the input vector to int8 and use integer dot products, as llama.cpp does.
- **Use the CPU's instructions.** This VM's Xeon has AVX2, FMA, F16C, AVX-512 (F/BW/VL/VBMI), AVX-512 VNNI and AVX-VNNI, AVX-512 BF16/FP16, and AMX (INT8/BF16). VNNI suits single-token decode; AMX suits batched prefill.
- **Use all 4 cores** for expert work.
- **Store the resident dense weights in float16 or 8-bit** instead of float32. This halves the memory traffic and frees about 4.6 GB for the expert cache.
- **Prefetch the next layer's experts** on a background thread while the current layer computes.

Expected effect (estimate, not measured): decode from about 0.3–0.4 tok/s to about 1.5–2.5 tok/s. About 80% of decode time is currently spent dequantizing experts.
Every fast kernel must give results that match the NumPy reference in tests.
