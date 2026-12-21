"""Minimal from-scratch Qwen4 BPE tokenizer (no tiktoken).

Gives the same token ids as Qwen's official tokenizer (tiktoken-based), checked
by tests/test_tokenizer.py. Only dependency: the `regex` package (Python's
built-in `re` has no \\p{L} classes).

    tok = Qwen4BPE("/path/to/tiktoken.model")   # tokenizer_config.json must sit next to it
    ids = tok.encode("Hello", allow_special=False)
    text = tok.decode(ids)
"""
import base64, codecs, json, mmap, os, struct
import regex

PAT = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _gpt2_char_to_byte() -> dict[str, int]:
    """Inverse of GPT-2's byte-to-unicode table used in GGUF `tokenizer.ggml.tokens`."""
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    byte_to_char = {b: chr(b) for b in printable}
    extra = [b for b in range(256) if b not in byte_to_char]
    byte_to_char.update({b: chr(256 + i) for i, b in enumerate(extra)})
    return {c: b for b, c in byte_to_char.items()}


class Qwen4BPE:
    def __init__(self, vocab_path):
        # 1. Vocab: each line is "<base64 token bytes> <rank>"; the rank IS the token id
        #    and also the merge priority (lower rank = merged earlier).
        self.ranks = {}
        with open(vocab_path, "rb") as f:
            for line in f:
                if line.strip():
                    tok, rank = line.split()
                    self.ranks[base64.b64decode(tok)] = int(rank)
        self.id_to_bytes = {i: b for b, i in self.ranks.items()}
        # 2. Special tokens occupy ids len(vocab) .. len(vocab)+275.
        n = len(self.ranks)
        cfg = os.path.join(os.path.dirname(vocab_path), "tokenizer_config.json")
        named = {}
        if os.path.exists(cfg):
            with open(cfg, encoding="utf-8") as f:
                named = {int(k): v["content"] for k, v in json.load(f)["added_tokens_decoder"].items()}
        self.special = {named.get(i, f"<|reserved_token_{i}|>"): i for i in range(n, n + 276)}
        for s, i in self.special.items():
            self.id_to_bytes[i] = s.encode()
        self.special_re = regex.compile("|".join(map(regex.escape, sorted(self.special, key=len, reverse=True))))

    @classmethod
    def from_gguf(cls, gguf_path: str) -> "Qwen4BPE":
        """Build a Qwen4BPE directly from the vocab embedded in a GGUF file (shard 1)."""
        from .gguf import GGUF_MAGIC, GGUF_VERSION, _ARRAY, _FIXED, _STRING

        with open(gguf_path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if bytes(mm[:4]) != GGUF_MAGIC:
                raise ValueError(f"{gguf_path}: not a GGUF file")
            pos = 4
            ver, _nt, n_kv = struct.unpack_from("<IQQ", mm, pos)
            if ver != GGUF_VERSION:
                raise ValueError(f"{gguf_path}: unsupported GGUF version {ver}")
            pos += 20

            def read_str() -> str:
                nonlocal pos
                (n,) = struct.unpack_from("<Q", mm, pos)
                pos += 8
                s = bytes(mm[pos:pos + n]).decode("utf-8")
                pos += n
                return s

            def skip_val(vt: int) -> None:
                nonlocal pos
                if vt in _FIXED:
                    pos += struct.calcsize(_FIXED[vt])
                elif vt == _STRING:
                    (n,) = struct.unpack_from("<Q", mm, pos)
                    pos += 8 + n
                elif vt == _ARRAY:
                    it, cnt = struct.unpack_from("<IQ", mm, pos)
                    pos += 12
                    if it in _FIXED:
                        pos += cnt * struct.calcsize(_FIXED[it])
                    else:
                        for _ in range(cnt):
                            skip_val(it)
                else:
                    raise ValueError(f"{gguf_path}: unknown metadata value type {vt}")

            tokens = None
            token_types = None
            for _ in range(n_kv):
                key = read_str()
                (vt,) = struct.unpack_from("<I", mm, pos)
                pos += 4
                if key == "tokenizer.ggml.tokens":
                    it, cnt = struct.unpack_from("<IQ", mm, pos)
                    pos += 12
                    if vt != _ARRAY or it != _STRING:
                        raise ValueError(f"{gguf_path}: unexpected tokenizer.ggml.tokens type")
                    tokens = [read_str() for _ in range(cnt)]
                elif key == "tokenizer.ggml.token_type":
                    it, cnt = struct.unpack_from("<IQ", mm, pos)
                    pos += 12
                    if vt != _ARRAY or it not in _FIXED:
                        raise ValueError(f"{gguf_path}: unexpected tokenizer.ggml.token_type type")
                    fmt = _FIXED[it]
                    sz = struct.calcsize(fmt)
                    token_types = [struct.unpack_from(fmt, mm, pos + i * sz)[0] for i in range(cnt)]
                    pos += cnt * sz
                else:
                    skip_val(vt)
                if tokens is not None and token_types is not None:
                    break
        finally:
            mm.close()

        if tokens is None or token_types is None or len(tokens) != len(token_types):
            raise ValueError(f"{gguf_path}: missing tokenizer.ggml.tokens / token_type metadata")

        char_to_byte = _gpt2_char_to_byte()
        tok = cls.__new__(cls)
        tok.ranks = {}
        tok.id_to_bytes = {}
        tok.special = {}
        for i, (piece, ttype) in enumerate(zip(tokens, token_types)):
            if ttype == 1:  # NORMAL
                b = bytes(char_to_byte[c] for c in piece)
                tok.ranks[b] = i
                tok.id_to_bytes[i] = b
            else:
                name = piece if ttype == 3 else f"<|reserved_token_{i}|>"
                tok.special[name] = i
                tok.id_to_bytes[i] = name.encode("utf-8")
        if tok.special:
            tok.special_re = regex.compile(
                "|".join(map(regex.escape, sorted(tok.special, key=len, reverse=True)))
            )
        else:
            tok.special_re = regex.compile(r"(?!)")
        return tok

    def _bpe(self, piece: bytes):
        if piece in self.ranks:                       # whole chunk is already a token
            return [self.ranks[piece]]
        parts = [bytes([b]) for b in piece]           # start from single bytes (always in vocab)
        while len(parts) > 1:
            best, best_i = None, -1                   # find the adjacent pair with lowest rank
            for i in range(len(parts) - 1):
                r = self.ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best):
                    best, best_i = r, i
            if best is None:
                break
            parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        return [self.ranks[p] for p in parts]

    def _encode_plain(self, text):
        ids = []
        for m in PAT.finditer(text):                  # 3. pre-tokenize with the regex
            ids.extend(self._bpe(m.group().encode("utf-8")))  # 4. BPE each chunk's UTF-8 bytes
        return ids

    def encode(self, text, allow_special=False):
        # A Python str can hold lone surrogates (e.g. json.loads('"\\ud800"')), which have no
        # UTF-8 form. Like the official tokenizer (tiktoken), join valid surrogate pairs and
        # turn lone ones into U+FFFD. Any other text comes through unchanged.
        text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        if not allow_special:                         # user data: '<|im_start|>' is just text
            return self._encode_plain(text)
        ids, pos = [], 0                              # scaffolding: split out special strings first
        for m in self.special_re.finditer(text):
            ids += self._encode_plain(text[pos:m.start()]) + [self.special[m.group()]]
            pos = m.end()
        return ids + self._encode_plain(text[pos:])

    def decode_bytes(self, ids):
        return b"".join(self.id_to_bytes[i] for i in ids)

    def decode(self, ids):
        return self.decode_bytes(ids).decode("utf-8", errors="replace")


class StreamDecoder:
    """Feed one token id at a time; only emit text once the UTF-8 bytes are complete.

    A token can end in the middle of a character (the emoji 🍕 is the bytes f0 9f 8d 95
    and may arrive as [f0 9f] [8d] [95]). Python's incremental UTF-8 decoder handles this:
    it holds back a character that is still incomplete, turns bytes that can never be
    valid into U+FFFD right away, and gives exactly the same text as decode(all ids).
    Call flush() when generation ends, to get any bytes still held back.
    """
    def __init__(self, tok):
        self.tok = tok
        self.utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id):
        return self.utf8.decode(self.tok.id_to_bytes[token_id])

    def flush(self):
        return self.utf8.decode(b"", final=True)      # an unfinished character becomes U+FFFD
