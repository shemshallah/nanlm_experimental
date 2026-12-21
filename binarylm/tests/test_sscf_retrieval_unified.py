import json
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_retrieval_unified import (
    SSCFUnifiedRetrievalMemorySystem,
    build_retrieval_index,
    load_retrieval_index,
    make_unified_retrieval_checkpoint,
    probs_to_bit_logits,
    retrieval_config_from_report,
    save_retrieval_index,
)
from binarylm.sscf_unified import byte_dist_to_bit_logits


def test_retrieval_config_from_report():
    rep = {"config": {"chunks": 4096, "chunk_bytes": 2048, "seed": 141,
                      "build_batch": 16, "topk": 64, "holdout_bytes": 2_000_000},
           "selected": {"temperature": 0.02, "k": 64, "mode": "linear", "strength": 0.2}}
    cfg = retrieval_config_from_report(rep)
    assert cfg["chunks"] == 4096 and cfg["fusion"]["strength"] == 0.2
    cfg2 = retrieval_config_from_report(rep, key_kind="metric_mlp", key_dim=128)
    assert cfg2["key_kind"] == "metric_mlp" and cfg2["key_dim"] == 128


def test_probs_to_bit_logits_matches_canonical():
    rng = np.random.default_rng(0)
    L = 11
    probs = torch.softmax(torch.randn(L, 256) * 3.0, dim=-1)
    seg = np.concatenate([[0], rng.integers(0, 256, L).astype(np.uint8)])
    fast = probs_to_bit_logits(probs.numpy(), seg)
    slow = np.zeros((L + 1) * 8, dtype=np.float32)
    for t in range(1, L + 1):
        slow[t * 8:(t + 1) * 8] = byte_dist_to_bit_logits(probs[t - 1].numpy(), int(seg[t]), clip=8.0)
    slow = np.clip(slow, -12, 12)
    assert np.allclose(fast, slow, atol=1e-5)


def test_build_and_roundtrip_retrieval_index(tmp_path):
    class DummyBase:
        def forward_hidden(self, x):
            B, L = x.shape
            return torch.zeros(B, L, 256), torch.ones(B, L, 608) * 0.5, None

    train = tmp_path / "train.raw"
    train.write_bytes(bytes((i % 251 for i in range(600))))
    cfg = {"chunks": 2, "chunk_bytes": 32, "seed": 3, "batch_chunks": 2,
           "cal_lo": 10_000, "cal_hi": 10_100, "holdout_bytes": 0,
           "key_kind": "raw_hidden", "key_dim": 608}
    keys_t, targets = build_retrieval_index(DummyBase(), train, cfg, device=torch.device("cpu"), verbose=False)
    assert keys_t.shape == (608, 2 * 31)
    assert targets.shape == (2 * 31,)
    assert torch.allclose(keys_t.float().norm(dim=0), torch.ones(2 * 31), atol=1e-2)
    p = tmp_path / "idx.pt"
    save_retrieval_index(p, keys_t, targets)
    k2, t2 = load_retrieval_index(p, torch.device("cpu"))
    assert torch.equal(k2, keys_t.half()) and torch.equal(t2, targets)


def test_make_unified_retrieval_checkpoint_format(tmp_path):
    source = Path(__file__).resolve().parents[1] / "sscf_unified.pt"
    cfg = retrieval_config_from_report({"config": {"chunks": 4},
                                        "selected": {"temperature": 0.02, "k": 8,
                                                     "mode": "linear", "strength": 0.1}})
    out = tmp_path / "unified_retrieval.pt"
    ck = make_unified_retrieval_checkpoint(source, out, cfg, metrics={"note": 1})
    assert ck["format"] == SSCFUnifiedRetrievalMemorySystem.FORMAT
    assert ck["config"]["retrieval_memory"]["chunks"] == 4
    assert "wiki_shared" in ck["weights"]
    loaded = torch.load(out, map_location="cpu", weights_only=False)
    assert loaded["format"] == SSCFUnifiedRetrievalMemorySystem.FORMAT
    assert loaded["meta"]["metrics"]["note"] == 1
    json.dumps(loaded["config"])
