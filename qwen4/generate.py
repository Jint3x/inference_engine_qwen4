"""Sampling and the generation loop (component 9), plus a small command-line runner.

    python3 -m qwen4.generate "Why is the sky blue?" --max-new-tokens 40

Sampling follows transformers' logits processors, applied in the same order as
`generate()`: temperature (TemperatureLogitsWarper), then top-p
(TopPLogitsWarper), then a draw from softmax. Temperature 0 means greedy
(argmax; ties go to the lowest token id, as torch.argmax does).

Generation stops at <|im_end|> (248046) or <|endoftext|> (248044): the model's
config files disagree on which one is EOS, so both are honoured (README rule 2).
The stop token itself is not returned. Text is streamed through StreamDecoder,
which holds back bytes until each UTF-8 character is complete.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np

from .model import forward

STOP_IDS = (248046, 248044)


def top_p_filter(logits: np.ndarray, top_p: float) -> np.ndarray:
    """Set to -inf every logit outside the nucleus (HF TopPLogitsWarper, min_tokens_to_keep=1).

    Sort ascending, accumulate probabilities, and drop the tokens whose
    cumulative probability is <= 1 - top_p: what remains is the smallest set of
    most likely tokens whose total probability exceeds top_p. The most likely
    token always survives. top_p >= 1 keeps everything.
    """
    logits = np.asarray(logits, dtype=np.float32)
    if top_p >= 1.0:
        return logits
    order = np.argsort(logits, kind="stable")                 # ascending, like torch.sort
    sorted_logits = logits[order]
    p = np.exp(sorted_logits - sorted_logits.max())
    cum = np.cumsum(p / p.sum(), dtype=np.float32)
    remove = cum <= (1.0 - top_p)
    remove[-1] = False                                         # keep at least the best token
    out = logits.copy()
    out[order[remove]] = -np.inf
    return out


def sample(logits: np.ndarray, temperature: float = 0.0, top_p: float = 1.0,
           rng: np.random.Generator | None = None) -> int:
    """One token id from a (vocab,) logits vector."""
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    if temperature <= 0.0:
        return int(np.argmax(logits))                          # greedy; first max on ties
    scaled = top_p_filter(logits / np.float32(temperature), top_p)
    p = np.exp(scaled - scaled.max())                          # exp(-inf) = 0 for removed tokens
    p = p.astype(np.float64)
    p /= p.sum()
    rng = rng if rng is not None else np.random.default_rng()
    return int(rng.choice(p.shape[0], p=p))


def generate(prompt_ids, weights, tokenizer=None, max_new_tokens: int = 64, temperature: float = 0.0,
             top_p: float = 1.0, seed: int | None = None, stop_ids=STOP_IDS, on_text=None,
             progress=None, cache=None):
    """Prefill the prompt in one batch, then decode one token at a time.

    on_text(piece): called with each newly completed piece of text (needs a tokenizer).
    progress(layer, seconds): passed to forward() for the prompt pass.
    Returns (new token ids, decoded text or None, cache).
    """
    from .tokenizer import StreamDecoder
    rng = np.random.default_rng(seed)
    dec = StreamDecoder(tokenizer) if tokenizer is not None else None
    pieces, out = [], []
    logits, cache = forward(prompt_ids, weights, cache, progress=progress)
    for _ in range(max_new_tokens):
        tok = sample(logits[-1], temperature, top_p, rng)
        if tok in stop_ids:
            break
        out.append(tok)
        if dec is not None:
            piece = dec.push(tok)
            pieces.append(piece)
            if on_text and piece:
                on_text(piece)
        if len(out) == max_new_tokens:
            break                                              # don't run a forward we won't use
        logits, cache = forward([tok], weights, cache)
    if dec is not None:
        tail = dec.flush()
        pieces.append(tail)
        if on_text and tail:
            on_text(tail)
    return out, ("".join(pieces) if dec is not None else None), cache


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run Qwen4-35B-A3B on the CPU.")
    ap.add_argument("prompt")
    ap.add_argument("--model", default="/home/user/models/qwen4-35b-a3b-q4_k_m/"
                                       "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
    ap.add_argument("--vocab", default=None,
                    help="Path to tiktoken.model (defaults to the vocab embedded in --model GGUF)")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--reasoning-effort", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--budget-gb", type=float, default=10.0, help="RAM for resident float32 weights")
    ap.add_argument("--raw", action="store_true", help="no chat template: feed the prompt text as is")
    args = ap.parse_args(argv)

    from .chat_template import render, to_token_ids
    from .gguf import GGUFModel
    from .tokenizer import Qwen4BPE
    from .weights import WeightStore

    tok = Qwen4BPE(args.vocab) if args.vocab else Qwen4BPE.from_gguf(args.model)
    if args.raw:
        ids = tok.encode(args.prompt, allow_special=False)
    else:
        ids = to_token_ids(render([{"role": "user", "content": args.prompt}],
                                  reasoning_effort=args.reasoning_effort), tok)
    print(f"[prompt: {len(ids)} tokens]", file=sys.stderr)
    t0 = time.perf_counter()
    model = GGUFModel(args.model)
    weights = WeightStore(model, int(args.budget_gb * 1e9))
    print(f"[weights loaded in {time.perf_counter() - t0:.1f} s]", file=sys.stderr)

    def progress(layer, sec):
        print(f"[prefill layer {layer:2d}: {sec:6.2f} s]", file=sys.stderr, flush=True)

    t0 = time.perf_counter()
    out, text, _ = generate(ids, weights, tok, args.max_new_tokens, args.temperature, args.top_p, args.seed,
                            on_text=lambda s: print(s, end="", flush=True), progress=progress)
    dt = time.perf_counter() - t0
    print(f"\n[{len(out)} tokens in {dt:.1f} s; ids {out}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
