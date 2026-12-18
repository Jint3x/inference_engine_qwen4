# inference_engine_qwen4

A from-scratch inference engine that runs **Qwen4-35B-A3B** on a **CPU**.

## Goal

- Build our own inference engine for Qwen4-35B-A3B.
- It runs on CPU only, on the target machine described below.
- **Running correctly matters; speed does not.**

## Target machine

| Resource | Value |
|---|---|
| GPU | none |
| CPU | 4 vCPUs, Intel Xeon @ 2.3 GHz, AVX-512 (incl. VNNI, BF16) |
| RAM | 15.7 GB |
| Disk | ~60 GB free before the model download, ~26 GB after |
| Storage | virtio-blk virtual disk (Firecracker microVM): ~3 GB/s for data the host has cached, only ~27 MB/s for data never read before |

## Model

**Qwen4-35B-A3B** (Qwen, released 4 December 2026, Apache-2.0):

- Mixture-of-Experts with 40 layers and a hidden size of 2048.
- 256 routed experts per layer, with 8 used per token, plus 1 shared expert.
- Hybrid attention: 3 Gated DeltaNet (linear attention) layers, then 1 Qwen Sparse Attention layer, repeated 10 times.
- An n-gram embedding table (the "engram") in the second layer (index 1 when counting from 0; Hugging Face's config counts from 1 and says 2).
- About 3B parameters are active per token; about 57B are stored.

### Checkpoint: `ggml-org/Qwen4-35B-A3B-GGUF`, Q4_K_M

No smaller Qwen4 model exists. The official FP8 checkpoint (60.2 GB) does not fit on the disk. We use the ggml-org Q4_K_M GGUF quant:

| File | Size | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | 10,948,032 B (metadata + tokenizer) | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | 27,989,660,224 B | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | 4,897,230,240 B | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |

Download source: `https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF`. The model weights are not stored in this repo.

Why this quant:

- **It fits:** 32.9 GB on disk.
- **It can run in 15.7 GB of RAM.** The model is bigger than RAM, so weights are read from disk on demand. Each token needs only:
  - the dense weights (~3.3 GB),
  - 8 of 256 experts per layer (≤ ~0.57 GB per token),
  - 16 rows of the 11.5 GB engram table.
- **It uses only five data formats, all simple to decode:**

| Format | Used for | Bits/weight | Decoding |
|---|---|---|---|
| Q4_K | routed experts | 4.5 | 256-weight super-blocks; 8 sub-blocks with 6-bit scale and min: `w = d·s_j·q − dmin·m_j` |
| Q8_0 | dense weights (attention, DeltaNet, shared experts, output head, token embedding) | 8.5 | `w = d·q`, one fp16 scale per 32 weights |
| IQ4_NL | engram table | 4.5 | `w = d·T[q]`, fixed 16-value non-linear table, one fp16 scale per 32 weights |
| BF16 | small tensors | 16 | — |
| F32 | norms, biases, router, small tensors | 32 | — |

### GGUF layout

The GGUF architecture name is `qwen4exp`. llama.cpp's converter reshaped some tensors relative to the Hugging Face checkpoint, for example:

- a fused `attn_qkv_gate` projection,
- `ssm_a` instead of `A_log`,
- `hc_*_down_inject` with shape [8192, 260],
- the engram layer listed as `ple.layers = [1]`.

The engine follows the GGUF layout. The reference for the model math is Qwen4's implementation in Hugging Face `transformers` (`models/qwen4_moe/modeling_qwen4_moe.py`, transformers 5.27.1).

### How the GGUF differs from the Hugging Face weights

Found in llama.cpp's converter and graph code (`conversion/qwen.py`, `conversion/qwen4exp.py`, `src/models/qwen4exp.cpp`) and confirmed by our tests against `transformers`:

- **Norm weights already include Hugging Face's `+1`.** HF computes `norm(x) · (1 + w)`; the GGUF stores `1 + w`, so the engine computes `norm(x) · w`. This holds for every `*norm.weight` except `ssm_norm` (DeltaNet's gated output norm), which is stored plain.
- `hc_*_down_inject` = the 256 rows of the mix-down weight followed by the 4 rows of the inject weight.
- DeltaNet: `attn_qkv_gate` = [q, k, v, z]; `ssm_beta_alpha` = [b, a]; `ssm_a` = −exp(A_log); the 32 value heads are reordered so value head j uses key head j mod 16. Its output gate is a **sigmoid**, not SiLU.
- Attention: `attn_q` holds [q | gate] per head; the indexer's projection is split into `q_proj` (512 rows) and `k_proj` (128 rows).
- The engram uses end-of-sequence id 248044, and its hash constants equal the GGUF metadata.

## Code

| File | What it does |
|---|---|
| `qwen4/chat_template.py` | Chat template, as protocol segments (special tokens allowed) and data segments (not allowed) |
| `qwen4/tokenizer.py` | Byte-level BPE encoder and decoder; `StreamDecoder` for streaming text |
| `qwen4/config.py` | Hard-coded hyperparameters, checked against the GGUF metadata |
| `qwen4/gguf.py` | Tiny GGUF parser: tensor name → shard, offset, type, shape |
| `qwen4/dequant.py` | Dequantizers for F32, F16, BF16, Q8_0, Q4_K, IQ4_NL |
| `qwen4/weights.py` | `WeightStore` (RAM budget) and `OnDemandWeights` (for tests) |
| `qwen4/layers.py` | RMSNorm, hyper-connections, MoE router and experts |
| `qwen4/deltanet.py` | Gated DeltaNet with its conv and recurrent state |
| `qwen4/attention.py` | Qwen Sparse Attention: partial RoPE, indexer, token selection, KV cache |
| `qwen4/ple.py` | Engram (per-layer n-gram embedding) |
| `qwen4/model.py` | Embedding, the 40-layer forward pass, output head, model cache |
| `qwen4/generate.py` | Sampling (greedy, temperature, top-p), generation loop, command line |

Run it:

```bash
python3 -m qwen4.generate "What is the capital of France? Answer in one short sentence."
```

Tests: `python3 -m pytest -q` from the repo root. Tests that compare against `transformers` need `torch` (CPU) and `transformers` 5.27.1, and skip without them.

## Tokenizer

These requirements come from the model's own tokenizer files, and we have verified them:

- **Type:** byte-level BPE in tiktoken format.
  - 248,044 base tokens plus 276 special slots, 248,320 in total.
  - Ids 0–255 are the 256 single bytes, in GPT-2's byte-to-character order (byte 0x00 is id 188, not 0).
  - No normalization and no BOS token.
- **Pre-tokenization regex** (needs the `regex` package):

  ```
  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```

- **The vocab embedded in the GGUF is identical** to Qwen's `tiktoken.model`: same tokens, merges and special ids.
- **A from-scratch Python BPE encoder** gives ids identical to tiktoken on every test.
- **Special tokens:**

| Token | Id |
|---|---|
| `<\|endoftext\|>` | 248044 |
| `<\|im_start\|>` | 248045 |
| `<\|im_end\|>` | 248046 |
| `<tool_call>` / `</tool_call>` | 248058 / 248059 |
| `<think>` / `</think>` | 248068 / 248069 |

- **Engine rules:**
  1. Encode chat-template markers with special tokens allowed, and message text with special tokens **disabled**. Otherwise user text like `<think>` turns into a real control token.
  2. Stop generation on **248046** (`<|im_end|>`) **and** **248044** (`<|endoftext|>`). The model's config files disagree on which one is EOS.
  3. When streaming output, buffer bytes until each UTF-8 character is complete. Tokens can split multi-byte characters such as emoji.

## Chat template

From the model's template. The GGUF-embedded template matches Qwen's Jinja file.

- **Every turn** is `<|im_start|>{role}\n{content}<|im_end|>\n`.
- **The first turn is always a system turn** that sets reasoning effort: `Reasoning effort is set to {xhigh|high|low|off}.` (default `high`). A user system prompt becomes a separate, second system turn.
- **The generation prompt ends with** `<|im_start|>assistant\n<think>`, so the model starts inside its reasoning. With effort `off`, it ends with `<think></think>`.
- **Past assistant turns** look like `<think>{reasoning}</think>{content}<|im_end|>\n`.
- **Tool calls** are XML-style: `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`. Results come back in `tool` turns.

## Sampling settings

The model card's recommended values:

| Mode | temperature | top_p | top_k | min_p | presence_penalty |
|---|---|---|---|---|---|
| Thinking | 1.0 | 0.95 | 20 | 0.0 | 0.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0.0 | 1.5 |
