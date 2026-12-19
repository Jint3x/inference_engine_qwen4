"""Bit-exactness verification tests against `verification/prompts.json`,
`verification/golden.npz`, and the streaming `verification/snapshot.py` tool.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from qwen4 import attention as A
from qwen4 import chat_template as CT
from qwen4 import deltanet as D
from qwen4 import dequant as DQ
from qwen4 import generate as G
from qwen4 import kernels
from qwen4 import layers as L
from qwen4 import model as M
from qwen4.config import CONFIG
from verification import GOLDEN_PATH, PROMPTS_PATH
from verification import generate_golden as GG
from verification import snapshot as S


@pytest.fixture(scope="module")
def golden():
    assert GOLDEN_PATH.exists(), f"missing {GOLDEN_PATH}; run python3 verification/generate_golden.py"
    with np.load(GOLDEN_PATH, allow_pickle=False) as g:
        yield {k: g[k] for k in g.files}


@pytest.fixture(scope="module")
def mini_model():
    return GG.load_mini_model(GOLDEN_PATH)


# ------------------------------------------------------------------ 1. Prompt suite schema & token budget
def test_prompts_schema_rendering_and_token_budget():
    suite = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    assert suite["schema_version"] == 1
    assert suite["sampling"]["greedy"] is True
    assert suite["sampling"]["temperature"] == 0.0

    cases = suite["cases"]
    assert 6 <= len(cases) <= 8

    seen_ids = set()
    sum_pre = 0
    sum_dec = 0
    sum_tot = 0
    has_deltanet_over_64 = False
    has_reasoning_high = False
    has_tool_call = False
    has_special_injection = False

    for c in cases:
        cid = c["id"]
        assert cid not in seen_ids
        seen_ids.add(cid)
        assert isinstance(c["max_new_tokens"], int) and 4 <= c["max_new_tokens"] <= 16

        msgs = S.expand_case_messages(c)
        effort = c["reasoning_effort"]
        segs_a = CT.render(msgs, tools=c.get("tools"), reasoning_effort=effort)
        segs_b = CT.render(msgs, tools=c.get("tools"), reasoning_effort=effort)
        assert segs_a == segs_b  # deterministic rendering

        rendered = CT.to_text(segs_a)
        est_pre = math.ceil(len(rendered) / 4)
        est_tot = est_pre + c["max_new_tokens"]
        assert c["estimated_prefill_tokens"] == est_pre, cid
        assert c["estimated_tokens"] == est_tot, cid

        sum_pre += est_pre
        sum_dec += c["max_new_tokens"]
        sum_tot += est_tot

        if "deltanet" in cid:
            assert 120 <= est_pre <= 200
            has_deltanet_over_64 = True
        if effort == "high":
            has_reasoning_high = True
        if any(m.get("role") == "tool" for m in msgs):
            # Tool call XML must be emitted as protocol segments
            assert any(s.special and "<tool_call>" in s.text for s in segs_a)
            has_tool_call = True
        if "special_token" in cid:
            # Literal special tokens inside user data must stay DATA (special=False)
            user_data = [s for s in segs_a if not s.special and "<|endoftext|>" in s.text]
            assert user_data, "literal <|endoftext|> must remain in a non-special data segment"
            has_special_injection = True

    assert has_deltanet_over_64
    assert has_reasoning_high
    assert has_tool_call
    assert has_special_injection

    assert suite["total_estimated_prefill_tokens"] == sum_pre
    assert suite["total_estimated_decode_tokens"] == sum_dec
    assert suite["total_estimated_tokens"] == sum_tot
    assert 1000 <= sum_tot <= 2000

    # Optional long-context QSA stress prompt lives outside the default budget
    opt = suite.get("long_context_optional", [])
    assert len(opt) >= 1
    long_msgs = S.expand_case_messages(opt[0])
    long_txt = CT.to_text(CT.render(long_msgs, reasoning_effort=opt[0]["reasoning_effort"]))
    assert math.ceil(len(long_txt) / 4) > 2048


# ------------------------------------------------------------------ 2. Offline golden 0-ULP checks
def test_golden_archive_is_compact():
    size_bytes = GOLDEN_PATH.stat().st_size
    assert size_bytes < 2 * 1024 * 1024, f"golden.npz too large: {size_bytes} bytes"


def test_dequantizers_bit_exact(golden):
    assert np.array_equal(DQ.dequantize(golden["dq_f32_in"].tobytes(), "F32", (64, 8)), golden["dq_f32_out"])
    assert np.array_equal(DQ.dequantize(golden["dq_f16_raw"], "F16", (64, 8)), golden["dq_f16_out"])
    assert np.array_equal(DQ.dequantize(golden["dq_bf16_raw"], "BF16", (64, 8)), golden["dq_bf16_out"])
    assert np.array_equal(DQ.dequantize(golden["dq_q8_raw"], "Q8_0", (256, 16)), golden["dq_q8_out"])
    assert np.array_equal(DQ.dequantize(golden["dq_iq4_raw"], "IQ4_NL", (128, 16)), golden["dq_iq4_out"])
    assert np.array_equal(DQ.dequantize(golden["dq_q4k_raw"], "Q4_K", (512, 8)), golden["dq_q4k_out"])

    ids = golden["dq_take_ids"]
    assert np.array_equal(DQ.take_rows(golden["dq_iq4_raw"], "IQ4_NL", (128, 16), ids), golden["dq_take_iq4_out"])
    assert np.array_equal(DQ.take_rows(golden["dq_q8_raw"], "Q8_0", (256, 16), ids), golden["dq_take_q8_out"])


def test_norms_and_router_tie_breaking_bit_exact(golden):
    x, w, g = golden["norm_x"], golden["norm_w"], golden["norm_g"]
    assert np.array_equal(L.rms_norm(x, w, CONFIG.rms_norm_eps), golden["norm_plain_out"])
    assert np.array_equal(L.rms_norm(x, w, CONFIG.rms_norm_eps, group_size=256), golden["norm_grouped_out"])
    assert np.array_equal(L.rms_norm_gated(x, w, g, CONFIG.rms_norm_eps), golden["norm_gated_out"])

    r_idx, r_w = L.route(golden["route_x"], golden["route_w"], top_k=4, norm_topk=True)
    assert np.array_equal(r_idx, golden["route_idx"])
    assert np.array_equal(r_w, golden["route_weights"])


def test_deltanet_chunk_boundary_and_decode_bit_exact(golden, mini_model):
    cfg, store = mini_model
    y0, st = D.deltanet(golden["dn_prompt"], 0, store, None, cfg)
    assert np.array_equal(y0, golden["dn_out_prefill"])
    dec_outs = []
    for s in range(golden["dn_dec"].shape[0]):
        ys, st = D.deltanet(golden["dn_dec"][s], 0, store, st, cfg)
        dec_outs.append(ys)
    assert np.array_equal(np.concatenate(dec_outs, axis=0), golden["dn_out_dec"])
    assert np.array_equal(st.conv, golden["dn_state_conv"])
    assert np.array_equal(st.ssm, golden["dn_state_ssm"])


def test_qsa_sparse_attention_and_decode_bit_exact(golden, mini_model):
    cfg, store = mini_model
    T = golden["qsa_prompt"].shape[0]
    y0, cache = A.attention(golden["qsa_prompt"], 3, store, None, np.arange(T), cfg)
    assert np.array_equal(y0, golden["qsa_out_prefill"])
    dec_outs = []
    for s in range(golden["qsa_dec"].shape[0]):
        ys, cache = A.attention(golden["qsa_dec"][s], 3, store, cache, np.array([T + s]), cfg)
        dec_outs.append(ys)
    assert np.array_equal(np.concatenate(dec_outs, axis=0), golden["qsa_out_dec"])
    assert np.array_equal(cache.k, golden["qsa_cache_k"])
    assert np.array_equal(cache.v, golden["qsa_cache_v"])
    assert np.array_equal(cache.idx_groups, golden["qsa_cache_idx_groups"])
    assert np.array_equal(cache.idx_tail, golden["qsa_cache_idx_tail"])


def test_mini_model_reference_path_bit_exact(golden, mini_model, monkeypatch):
    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    cfg, store = mini_model
    logits_prefill, cache = M.forward(golden["model_prompt_ids"], store, None, cfg=cfg, logits="all")
    assert np.array_equal(logits_prefill, golden["model_logits_prefill"])

    dec_ids = []
    dec_logits = []
    cur = logits_prefill[-1]
    for _ in range(4):
        nxt = G.sample(cur, temperature=0.0)
        dec_ids.append(nxt)
        lg, cache = M.forward([nxt], store, cache, cfg=cfg, logits="last")
        dec_logits.append(lg[0])
        cur = lg[0]

    assert np.array_equal(np.array(dec_ids, dtype=np.int64), golden["model_dec_ids"])
    assert np.array_equal(np.stack(dec_logits, axis=0), golden["model_dec_logits"])


# ------------------------------------------------------------------ 3. Snapshot recorder & verifier round-trip
def test_sha256_array_handles_non_contiguous_and_empty():
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((13, 37)).astype(np.float32)
    # Non-contiguous transpose must hash identically to its contiguous float32 copy
    t_view = arr.T
    assert not t_view.flags.c_contiguous
    assert S.sha256_array(t_view, np.float32) == S.sha256_array(np.ascontiguousarray(t_view, np.float32), np.float32)
    # Empty array must not raise
    assert len(S.sha256_array(np.zeros((0, 32), np.float32), np.float32)) == 64


def test_snapshot_roundtrip_reference_and_opt1_kernel(tmp_path: Path, mini_model, monkeypatch):
    cfg, store = mini_model
    cases = S.mini_cases(GOLDEN_PATH)
    stop_ids = (cfg.eos_token_id, cfg.pad_token_id)
    baseline_path = tmp_path / "mini_ref.jsonl"
    cand_path = tmp_path / "mini_opt1.jsonl"

    # 1. Record pure NumPy reference snapshot (with --save-final-logits sidecar)
    monkeypatch.setenv("QWEN4_DISABLE_KERNELS", "1")
    S.record_snapshot(
        baseline_path,
        cfg,
        store,
        cases,
        mode="mini",
        stop_ids=stop_ids,
        save_final_logits=True,
        verbose=False,
    )
    assert baseline_path.exists()
    assert baseline_path.stat().st_size < 256 * 1024
    sidecar = baseline_path.with_suffix(".jsonl.final_logits.npz")
    assert sidecar.exists()
    with np.load(sidecar, allow_pickle=False) as fl:
        assert set(fl.files) == {c["id"] for c in cases}

    # 2. Verify Reference vs Reference -> strictly BIT-EXACT (0 ULP)
    ref_results = S.verify_snapshot(baseline_path, cfg, store, cases, stop_ids=stop_ids, verbose=False)
    assert len(ref_results) == len(cases)
    for r in ref_results:
        assert r["verdict"] == "BIT-EXACT"
        assert r["bit_exact"] is True
        assert r["first_divergence"] is None
        assert r["generated_tokens_exact_match"] is True
        assert r["top1_match_all"] is True
        assert r["min_top5_overlap"] == 5
        assert r["max_abs"] == 0.0
        assert r["max_rel"] == 0.0
        assert r["min_cosine_sim"] == pytest.approx(1.0, abs=1e-12)

    # 3. Verify Reference vs Opt #1 fused Q4_K kernel
    monkeypatch.delenv("QWEN4_DISABLE_KERNELS", raising=False)
    if not kernels.is_available():
        pytest.skip("compiled Q4_K kernels unavailable")

    opt1_results = S.verify_snapshot(baseline_path, cfg, store, cases, stop_ids=stop_ids, verbose=False)
    assert len(opt1_results) == len(cases)
    for r in opt1_results:
        assert r["verdict"] == "DRIFT"
        assert r["bit_exact"] is False
        # Layer 0 DeltaNet state is bit-exact; first divergence occurs right after Layer 0 MoE
        assert r["first_divergence"] == {
            "step": "prefill",
            "layer": 0,
            "component": "hyper (post-MoE)",
        }
        assert r["min_cosine_sim"] > 0.999
        assert r["max_abs"] > 0.0
        assert r["generated_tokens_exact_match"] is True

    # 4. Offline --compare of two saved JSONL snapshots works without loading weights
    S.record_snapshot(cand_path, cfg, store, cases, mode="mini", stop_ids=stop_ids, verbose=False)
    cmp_results = S.compare_snapshot_files(baseline_path, cand_path)
    assert len(cmp_results) == len(cases)
    for r in cmp_results:
        assert r["verdict"] == "DRIFT"
        assert r["first_divergence"] == {
            "step": "prefill",
            "layer": 0,
            "component": "hyper (post-MoE)",
        }
        assert r["min_cosine_sim"] > 0.999

    # Report formatter renders cleanly
    text = S.format_report(opt1_results, header_info="test")
    assert "prefill L0 hyper (post-MoE)" in text
    assert "SUMMARY:" in text
