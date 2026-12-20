from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Ensure pytest resolves the repository's top-level namespace package instead
# of the nested legacy binarylm/binarylm package.
_root = str(Path(__file__).resolve().parent)
_pkg = sys.modules.get("binarylm")
if _pkg is None or not hasattr(_pkg, "__path__") or _root not in list(_pkg.__path__):
    _pkg = types.ModuleType("binarylm")
    _pkg.__path__ = [_root]
    _pkg.__package__ = "binarylm"
    sys.modules["binarylm"] = _pkg

from binarylm.compute_multiplier_reuse import (
    ComputeMultiplierEngine,
    build_fused_base_head,
    build_fused_conv_params,
    context_ids_from_shared_windows,
    estimate_dominant_gemm_flops,
    estimate_stage_bytes,
    forward_fused_wiki_experts,
    vectorized_bit_logits_from_byte_probs,
)
from binarylm.sscf_unified import (
    HybridExpert,
    HashContextStream50M_v3,
    TABLE_ROWS,
    byte_dist_to_bit_logits,
)


def test_shared_window_context_ids_match_canonical_exactly():
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.integers(0, 256, size=(2, 80), dtype=np.int64))
    prefix = torch.from_numpy(rng.integers(0, 256, size=(2, 12), dtype=np.int64))
    for pref in (None, prefix):
        ref = HashContextStream50M_v3.context_ids(None, x, pref)
        got = context_ids_from_shared_windows(x, pref)
        assert len(ref) == len(got) == 10
        for a, b in zip(ref, got):
            assert a.shape == b.shape
            assert torch.equal(a, b)


def test_vectorized_bit_logits_match_canonical_exactly():
    rng = np.random.default_rng(7)
    seg = np.array([0, 255, 1, 128, 64, 77, 200, 0], dtype=np.uint8)
    logits = torch.from_numpy(rng.normal(size=(len(seg) - 1, 256)).astype(np.float32))
    probs = torch.softmax(logits, dim=-1).numpy()
    ref = np.zeros(len(seg) * 8, dtype=np.float32)
    for t in range(1, len(seg)):
        ref[t * 8:(t + 1) * 8] = byte_dist_to_bit_logits(
            probs[t - 1], int(seg[t]), clip=8.0
        )
    ref = np.clip(ref, -12.0, 12.0)
    got = vectorized_bit_logits_from_byte_probs(probs, seg, clip=8.0, out_clip=12.0)
    assert np.array_equal(ref, got)
    assert np.array_equal(got[:8], np.zeros(8, dtype=np.float32))


def test_vectorized_bit_logits_empty_and_single_byte():
    assert vectorized_bit_logits_from_byte_probs(np.empty((0, 256)), np.empty(0, dtype=np.uint8)).size == 0
    out = vectorized_bit_logits_from_byte_probs(np.empty((0, 256)), np.array([7], dtype=np.uint8))
    assert out.shape == (8,) and np.all(out == 0)


def test_fused_conv_and_base_head_bounded_difference():
    torch.manual_seed(3)
    shared = HybridExpert(Din=16, hidden=5, kernel=3).eval()
    delta = HybridExpert(Din=16, hidden=5, kernel=3).eval()
    x = torch.randn(1, 24, 16)
    w, b = build_fused_conv_params(shared, delta)
    with torch.no_grad():
        ref_s = shared(x); ref_d = delta(x)
        got_s, got_d = forward_fused_wiki_experts(x, shared, delta, w, b)
    assert got_s.shape == ref_s.shape and got_d.shape == ref_d.shape
    assert (got_s - ref_s).abs().max().item() < 1e-4
    assert (got_d - ref_d).abs().max().item() < 1e-4

    base = nn.Module()
    base.head = nn.Linear(8, 5)
    base.mem_out = nn.Linear(12, 5)
    out = torch.randn(1, 24, 8)
    reads = torch.randn(1, 24, 4)
    hf = torch.cat((out, reads), -1)
    fw, fb = build_fused_base_head(base)
    with torch.no_grad():
        ref = base.head(out) + base.mem_out(hf)
        got = torch.nn.functional.linear(hf, fw, fb)
    assert (ref - got).abs().max().item() < 1e-5


class _TinyBase(nn.Module):
    context_ids = HashContextStream50M_v3.context_ids
    forward_hidden = HashContextStream50M_v3.forward_hidden

    def __init__(self):
        super().__init__()
        torch.manual_seed(11)
        self.tables = nn.ModuleList([nn.Embedding(TABLE_ROWS, 2) for _ in range(10)])
        self.byte_emb = nn.Embedding(256, 2)
        self.gru = nn.GRU(10 * 2 + 2, 8, num_layers=2, batch_first=True)
        self.q_proj = nn.Linear(8, 4, bias=False)
        self.k_proj = nn.Linear(8, 4, bias=False)
        self.v_proj = nn.Linear(8, 4, bias=False)
        self.head = nn.Linear(8, 256)
        self.mem_out = nn.Linear(12, 256)
        self.mem_decay = nn.Parameter(torch.tensor(0.3))
        self.mem_beta = nn.Parameter(torch.tensor(-0.4))
        self.mem_dim = 4
        self.chunk = 16


def _tiny_system():
    torch.manual_seed(13)
    base = _TinyBase()
    shared = HybridExpert(Din=12, hidden=4, kernel=3)
    delta = HybridExpert(Din=12, hidden=4, kernel=3)
    return types.SimpleNamespace(base=base, wiki_shared=shared, wiki_delta=delta)


def _canonical_reference(system, seg):
    x = torch.from_numpy(np.asarray(seg, dtype=np.uint8).astype(np.int64))[None]
    T = len(seg)
    out = np.zeros(T * 8, dtype=np.float32)
    if T <= 1:
        return out
    with torch.no_grad():
        bl, hf, _ = system.base.forward_hidden(x[:, :-1])
        logits = (bl.float() + system.wiki_shared(hf.float())
                  + system.wiki_delta(hf.float()))[0]
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    for t in range(1, T):
        out[t * 8:(t + 1) * 8] = byte_dist_to_bit_logits(
            probs[t - 1], int(seg[t]), clip=8.0
        )
    return np.clip(out, -12.0, 12.0)


def test_engine_end_to_end_matches_canonical_reference():
    system = _tiny_system()
    seg = np.random.default_rng(5).integers(0, 256, size=40, dtype=np.uint8)
    ref = _canonical_reference(system, seg)
    engine = ComputeMultiplierEngine(system)
    try:
        got = engine.wiki_bit_logits_single(seg)
        assert np.array_equal(ref, got)
        got2, hidden = engine.wiki_bit_logits_single(seg, return_hidden=True)
        assert np.array_equal(got, got2)
        assert hidden.shape == (39, 12)
    finally:
        engine.close()


def test_parallel_wiki_experts_and_bounded_fusions_run():
    system = _tiny_system()
    seg = np.random.default_rng(6).integers(0, 256, size=32, dtype=np.uint8)
    ref = _canonical_reference(system, seg)
    for kwargs in (
        dict(parallel_wiki_experts=True),
        dict(fuse_wiki_conv=True),
        dict(fuse_base_head=True),
    ):
        engine = ComputeMultiplierEngine(system, **kwargs)
        try:
            got = engine.wiki_bit_logits_single(seg)
        finally:
            engine.close()
        assert got.shape == ref.shape and np.all(np.isfinite(got))
        if kwargs.get("parallel_wiki_experts"):
            assert np.array_equal(ref, got)
        else:
            assert np.max(np.abs(ref - got)) < 5e-3


def test_analytic_work_estimators_positive():
    flops = estimate_dominant_gemm_flops(2048)
    assert flops["total"] > 0
    assert flops["base_gru"] > flops["wiki_gru"] > 0
    traffic = estimate_stage_bytes(2048, 12)
    assert traffic["bit_logits_reads_reuse"] < traffic["bit_logits_reads_baseline"]
    assert traffic["context_hash_reads_reuse"] < traffic["context_hash_reads_baseline"]
    assert traffic["wiki_conv_bytes_reuse"] < traffic["wiki_conv_bytes_baseline"]
