"""Component 9: sampling vs transformers' logits warpers, and the generation loop.

The loop is tested with a stand-in for the model (a scripted forward()), so it
runs in milliseconds: stop tokens, max_new_tokens, cache threading and UTF-8
streaming through StreamDecoder. The real end-to-end run is a separate, slow
command (python3 -m qwen4.generate ...).
"""
from __future__ import annotations

import numpy as np
import pytest

from qwen4 import generate as G

rng = np.random.default_rng(5)


def test_greedy_and_ties():
    x = np.array([0.0, 3.0, 1.0, 3.0], np.float32)
    assert G.sample(x) == 1                                 # first max, like torch.argmax
    assert G.sample(x, temperature=0.0, top_p=0.1) == 1


@pytest.mark.parametrize("top_p", [0.05, 0.5, 0.9, 0.999])
@pytest.mark.parametrize("temperature", [0.6, 1.0, 1.7])
def test_top_p_matches_hf(top_p, temperature):
    ref = pytest.importorskip("_reference")
    from transformers.generation.logits_process import TemperatureLogitsWarper, TopPLogitsWarper
    logits = (rng.standard_normal(5000) * 3).astype(np.float32)
    s = ref.t(logits)[None]
    s = TemperatureLogitsWarper(temperature)(None, s)
    want = ref.n(TopPLogitsWarper(top_p)(None, s)[0])
    got = G.top_p_filter(logits / np.float32(temperature), top_p)
    assert np.array_equal(np.isinf(got), np.isinf(want))
    kept = ~np.isinf(got)
    assert np.allclose(got[kept], want[kept], rtol=1e-6)


def test_sample_respects_nucleus():
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05], np.float32))
    r = np.random.default_rng(0)
    draws = [G.sample(logits, temperature=1.0, top_p=0.7, rng=r) for _ in range(400)]
    assert set(draws) == {0, 1}                             # 0.5 + 0.3 >= 0.7: tokens 2, 3 dropped
    assert 0.5 < draws.count(0) / 400 < 0.75                # renormalised: 0.5/0.8 = 0.625


class _FakeTok:
    """Bytes per id: 1 -> 'h', 2 -> 'i', 3 and 4 -> the two halves of the 4-byte emoji 🍕."""
    id_to_bytes = {1: b"h", 2: b"i", 3: "🍕".encode()[:2], 4: "🍕".encode()[2:]}


def scripted(monkeypatch, script):
    """Replace forward(): call k returns logits that make script[k] the argmax."""
    calls = []

    def fake_forward(ids, weights, cache=None, progress=None, **kw):
        calls.append(list(np.asarray(ids).reshape(-1)))
        logits = np.zeros((1, 248320), np.float32)
        logits[0, script[len(calls) - 1]] = 10.0
        return logits, (cache or 0) + len(calls[-1])
    monkeypatch.setattr(G, "forward", fake_forward)
    return calls


@pytest.mark.parametrize("stop", [248046, 248044])
def test_generate_stops_and_streams(monkeypatch, stop):
    calls = scripted(monkeypatch, [1, 2, 3, 4, stop, 1])
    pieces = []
    out, text, cache = G.generate([7, 8, 9], None, _FakeTok(), max_new_tokens=50, on_text=pieces.append)
    assert out == [1, 2, 3, 4] and text == "hi🍕"
    assert pieces == ["h", "i", "🍕"]                       # the split emoji appears once, whole
    assert calls == [[7, 8, 9], [1], [2], [3], [4]]          # prompt batched, then one token per step
    assert cache == 3 + 4


def test_generate_max_tokens_and_no_tokenizer(monkeypatch):
    calls = scripted(monkeypatch, [1, 1, 1, 1])
    out, text, _ = G.generate([5], None, None, max_new_tokens=2)
    assert out == [1, 1] and text is None and len(calls) == 2   # no wasted forward at the end


def test_tokenizer_from_gguf(tmp_path):
    """Qwen4BPE.from_gguf() decodes GPT-2 byte-mapped tokens, CONTROL specials, and PAD slots."""
    import struct
    from qwen4.tokenizer import Qwen4BPE, _gpt2_char_to_byte

    byte_to_char = {b: c for c, b in _gpt2_char_to_byte().items()}
    # 256 single-byte tokens + 1 merged token "hi" + 1 CONTROL special + 1 UNUSED PAD slot
    tokens = [byte_to_char[b] for b in range(256)] + ["hi", "<|im_end|>", "[PAD258]"]
    types = [1] * 257 + [3, 5]

    def enc_str(s: str) -> bytes:
        raw = s.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, 2)  # version=3, n_tensors=0, n_kv=2
    buf += enc_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens))
    for s in tokens:
        buf += enc_str(s)
    buf += enc_str("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(types))
    for tt in types:
        buf += struct.pack("<i", tt)

    gguf_file = tmp_path / "mini_vocab.gguf"
    gguf_file.write_bytes(buf)

    tok = Qwen4BPE.from_gguf(str(gguf_file))
    assert tok.encode("hi", allow_special=False) == [256]
    assert tok.decode([256]) == "hi"
    assert tok.special["<|im_end|>"] == 257
    assert tok.special["<|reserved_token_258|>"] == 258
    assert tok.encode("hi<|im_end|>", allow_special=True) == [256, 257]
    assert tok.encode("<|im_end|>", allow_special=False) != [257]

