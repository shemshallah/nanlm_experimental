import numpy as np
import torch

from binarylm.sscf_retrieval_memory import (
    aggregate_topk_distribution,
    combine_distributions,
    sample_chunk_starts,
    segment_bpb_from_probs,
)


def test_topk_distribution_is_normalized_and_causal_aggregate():
    sims = torch.tensor([[0.9, 0.8, 0.1], [0.5, 0.4, 0.3]])
    tgt = torch.tensor([[65, 66, 67], [10, 10, 20]])
    p = aggregate_topk_distribution(sims, tgt, temperature=0.1, k=2)
    assert p.shape == (2, 256)
    assert torch.allclose(p.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert p[0, 65] > p[0, 66] > 0
    assert p[0, 67] <= 1e-9


def test_combine_distributions_identity_and_normalization():
    torch.manual_seed(0)
    pb = torch.softmax(torch.randn(4, 256), dim=-1)
    pm = torch.softmax(torch.randn(4, 256), dim=-1)
    for mode in ("linear", "log"):
        ident = combine_distributions(pb, pm, mode=mode, strength=0.0)
        assert torch.allclose(ident, pb, atol=1e-5)
        mixed = combine_distributions(pb, pm, mode=mode, strength=0.25)
        assert torch.allclose(mixed.sum(-1), torch.ones(4), atol=1e-5)


def test_segment_bpb_reduces_to_log_loss_plus_first_byte():
    p = torch.full((3, 256), 1.0 / 256.0)
    bpb = segment_bpb_from_probs(p, torch.tensor([1, 2, 3]), segment_len=4)
    assert abs(bpb - 8.0) < 1e-5


def test_sample_chunk_starts_excludes_calibration_and_stays_in_train():
    starts = sample_chunk_starts(64, 128, train_end=10000, cal_lo=4000, cal_hi=4200,
                                 rng=np.random.default_rng(3))
    assert len(starts) == 64
    assert all(0 <= s <= 10000 - 128 for s in starts)
    assert all(not (s < 4200 and s + 128 > 4000) for s in starts)
