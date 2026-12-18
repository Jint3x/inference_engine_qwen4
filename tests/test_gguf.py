"""Tests for qwen4/gguf.py and qwen4/config.py.

Part 1 checks the real checkpoint against the `gguf` package's reader (skipped if
the model files are missing). Part 2 builds tiny GGUF files by hand to check that
every kind of broken file is rejected.
"""
import dataclasses
import os
import struct

import numpy as np
import pytest

from qwen4.config import CONFIG, check_metadata
from qwen4.gguf import GGUFModel, SkippedArray, read_shard, shard_paths

MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", "/home/user/models/qwen4-35b-a3b-q4_k_m")
FIRST = os.path.join(MODEL_DIR, "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
need_model = pytest.mark.skipif(not os.path.exists(FIRST), reason="model files not found")


# ---------------------------------------------------------------- part 1: real files

@pytest.fixture(scope="module")
def model():
    with GGUFModel(FIRST) as m:
        yield m


@pytest.fixture(scope="module")
def references():
    gguf = pytest.importorskip("gguf")
    return [gguf.GGUFReader(p) for p in shard_paths(FIRST)]


@need_model
def test_every_tensor_matches_reference(model, references):
    ref = {}
    for r in references:
        for t in r.tensors:
            ref[t.name] = t
    assert set(model.tensors) == set(ref)
    assert len(model.tensors) == 882
    for name, t in model.tensors.items():
        r = ref[name]
        assert t.type_name == r.tensor_type.name, name
        assert t.dims == tuple(int(d) for d in r.shape), name        # both in GGUF order
        assert t.offset == r.data_offset, name
        assert t.nbytes == r.n_bytes, name


@need_model
def test_metadata_matches_reference(model, references):
    fields = {k: f for k, f in references[0].fields.items() if not k.startswith("GGUF.")}
    assert set(model.metadata) == set(fields)
    for key, f in fields.items():
        ours = model.metadata[key]
        if isinstance(ours, SkippedArray):
            assert ours.count == len(f.data), key
            continue
        theirs = f.contents()
        if isinstance(theirs, float):
            theirs = struct.unpack("<f", struct.pack("<f", theirs))[0]
        assert ours == theirs, key


@need_model
def test_split_keys(references):
    for i, r in enumerate(references):
        assert r.fields["split.no"].contents() == i
        assert r.fields["split.count"].contents() == 3


@need_model
def test_raw_bytes_match_reference(model, references):
    ref = {t.name: t for r in references for t in r.tensors}
    for name in ["output_hc_norm.weight", "token_embd.weight", "blk.0.ffn_gate_exps.weight",
                 "per_layer_token_embd.weight", "blk.0.attn_qkv_gate.weight", "blk.3.attn_q.weight"]:
        ours = np.frombuffer(model.raw(name), dtype=np.uint8)
        theirs = np.asarray(ref[name].data).view(np.uint8).reshape(-1)
        assert ours.size == model.tensors[name].nbytes == theirs.size
        assert np.array_equal(ours[:4096], theirs[:4096]), name
        assert np.array_equal(ours[-4096:], theirs[-4096:]), name


@need_model
def test_config_matches_file(model):
    check_metadata(model.metadata)


@need_model
def test_config_mismatch_is_reported(model):
    wrong = dataclasses.replace(CONFIG, n_layers=41, rms_norm_eps=1e-5)
    with pytest.raises(ValueError, match="n_layers.*\n.*rms_norm_eps"):
        check_metadata(model.metadata, wrong)


@need_model
def test_shapes_agree_with_config(model):
    c, t = CONFIG, model.tensors
    assert t["token_embd.weight"].shape == (c.vocab_size, c.hidden_size)
    assert t["output.weight"].shape == (c.vocab_size, c.hidden_size)
    assert t["blk.0.ffn_gate_exps.weight"].shape == (c.n_experts, c.expert_ffn_size, c.hidden_size)
    assert t["blk.0.ffn_down_exps.weight"].shape == (c.n_experts, c.hidden_size, c.expert_ffn_size)
    # The 16 hash heads need 160,003,086 rows; the file pads the table to a multiple of 512.
    rows = sum(c.ple_head_vocab_sizes)
    assert t["per_layer_token_embd.weight"].shape == (-(-rows // 512) * 512, c.ple_dim)
    assert c.ple_head_offsets[-1] + c.ple_head_vocab_sizes[-1] == rows
    for i in range(c.n_layers):                     # every layer has its experts and a router
        assert f"blk.{i}.ffn_gate_inp.weight" in t
        assert t[f"blk.{i}.ffn_up_exps.weight"].type_name == "Q4_K"
        if c.recurrent_layers[i]:                   # DeltaNet: one fused input projection
            assert f"blk.{i}.attn_qkv_gate.weight" in t and f"blk.{i}.attn_q.weight" not in t
        else:                                       # attention: separate q/k/v plus the indexer
            assert f"blk.{i}.attn_q.weight" in t and f"blk.{i}.indexer.q_proj.weight" in t


# ---------------------------------------------------------- part 2: hand-built files

def _s(text):
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def build(tensors=(("w", (32,), 0, 0),), kv=(), magic=b"GGUF", version=3,
          alignment=32, data=None):
    """tensors: (name, dims, type code, offset). kv: (key, type code, packed value)."""
    out = magic + struct.pack("<IQQ", version, len(tensors), len(kv))
    for key, vtype, packed in kv:
        out += _s(key) + struct.pack("<I", vtype) + packed
    for name, dims, ttype, offset in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", ttype, offset)
    out += b"\0" * (-len(out) % alignment)
    return out + (data if data is not None else b"\x01" * 1024)


def test_small_file_parses():
    kv = [("general.architecture", 8, _s("qwen4exp")),
          ("big", 9, struct.pack("<IQ", 4, 5000) + b"\0" * 20000),          # skipped array
          ("small", 9, struct.pack("<IQ", 8, 2) + _s("a") + _s("b"))]
    buf = build(tensors=[("a", (64, 2), 0, 0), ("b", (32,), 8, 512)], kv=kv)
    meta, tensors = read_shard("mem", buf)
    assert meta["general.architecture"] == "qwen4exp"
    assert meta["big"] == SkippedArray(4, 5000)
    assert meta["small"] == ["a", "b"]
    a, b = tensors
    assert (a.type_name, a.dims, a.shape, a.nbytes) == ("F32", (64, 2), (2, 64), 512)
    assert (b.type_name, b.nbytes) == ("Q8_0", 34)
    header_end = len(buf) - 1024
    assert a.offset == header_end and b.offset == header_end + 512


@pytest.mark.parametrize("kwargs, message", [
    (dict(magic=b"GGML"), "not a GGUF file"),
    (dict(version=2), "version 2"),
    (dict(tensors=[("w", (32,), 99, 0)]), "unsupported type code 99"),
    (dict(tensors=[("w", (100,), 8, 0)]), "not a multiple"),
    (dict(tensors=[("w", (32,), 0, 4)]), "not aligned"),
    (dict(tensors=[("w", (32,), 0, 0), ("v", (32,), 0, 64)]), "overlap"),
    (dict(tensors=[("w", (32,), 0, 0), ("w", (32,), 0, 128)]), "appears twice"),
    (dict(tensors=[("w", (32, 32), 0, 0)], data=b"\0" * 100), "past the end"),
    (dict(tensors=[("w", (1, 1, 1, 1, 1), 0, 0)]), "5 dimensions"),
    (dict(kv=[("k", 4, struct.pack("<I", 1)), ("k", 4, struct.pack("<I", 2))]), "appears twice"),
    (dict(kv=[("k", 13, b"")]), "unknown metadata value type 13"),
    (dict(kv=[("general.alignment", 4, struct.pack("<I", 12))]), "bad general.alignment"),
])
def test_broken_files_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        read_shard("mem", build(**kwargs))


def test_truncated_header_is_rejected():
    buf = build()
    with pytest.raises(ValueError, match="file ends inside the header|past the end"):
        read_shard("mem", buf[:30])


def test_shard_paths():
    assert shard_paths("/m/x-00001-of-00003.gguf") == [
        "/m/x-00001-of-00003.gguf", "/m/x-00002-of-00003.gguf", "/m/x-00003-of-00003.gguf"]
    assert shard_paths("/m/single.gguf") == ["/m/single.gguf"]
