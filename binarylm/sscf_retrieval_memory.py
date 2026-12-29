"""Retrieval/memory helpers for SSCF kNN hidden-state memory research.

Nonparametric memory: keys are L2-normalized frozen-base hidden states
(608-D = GRU output 544 + delta-memory read 64) from the training corpus,
values are the observed next bytes.  At evaluation, a query hidden state
retrieves its top-k training keys by cosine similarity and forms a smoothed
next-byte distribution from their target bytes.  This is strictly causal with
respect to the query segment because the datastore excludes the calibration
span and fixed train-only holdout, and queries use only the observed prefix.
"""
from __future__ import annotations

import numpy as np
import torch


def sample_chunk_starts(n_chunks, chunk_bytes, train_end, cal_lo, cal_hi, rng):
    """Sample causal training chunks excluding [cal_lo, cal_hi)."""
    out = []
    max_start = int(train_end) - int(chunk_bytes)
    if max_start <= 0:
        raise ValueError("train_end too small for chunk_bytes")
    while len(out) < n_chunks:
        starts = rng.integers(0, max_start + 1, size=max(1, (n_chunks - len(out)) * 2))
        for s in starts:
            s = int(s)
            if s < cal_hi and s + chunk_bytes > cal_lo:
                continue
            out.append(s)
            if len(out) >= n_chunks:
                break
    return out


def aggregate_topk_distribution(sims, target_ids, temperature, k, eps=1e-12):
    """Aggregate retrieved neighbour targets into a next-byte distribution.

    sims: torch tensor [L, Kmax] cosine similarities (descending or arbitrary)
    target_ids: torch tensor [L, Kmax] integer byte targets
    Returns float32 [L, 256] probabilities normalized over bytes.
    """
    sims = torch.as_tensor(sims, dtype=torch.float32)
    tid = torch.as_tensor(target_ids, dtype=torch.long)
    kk = min(int(k), sims.shape[1])
    s = sims[:, :kk]
    t = tid[:, :kk]
    temp = max(float(temperature), 1e-6)
    w = torch.softmax(s / temp, dim=-1)
    dist = torch.zeros((sims.shape[0], 256), dtype=torch.float32, device=w.device)
    dist.scatter_add_(1, t, w)
    dist = dist + eps
    dist = dist / dist.sum(dim=-1, keepdim=True)
    return dist


def combine_distributions(p_base, p_mem, mode="linear", strength=0.0, eps=1e-12):
    """Causal distribution fusion between base and memory distributions."""
    pb = torch.as_tensor(p_base, dtype=torch.float32).clamp_min(eps)
    pm = torch.as_tensor(p_mem, dtype=torch.float32).clamp_min(eps)
    s = float(strength)
    if mode == "linear":
        p = (1.0 - s) * pb + s * pm
    elif mode == "log":
        # s is a log-linear beta: p ∝ base^(1-s) * mem^s
        logp = (1.0 - s) * torch.log(pb) + s * torch.log(pm)
        p = torch.softmax(logp, dim=-1)
    else:
        raise ValueError(f"unknown fusion mode {mode!r}")
    p = p.clamp_min(eps)
    return p / p.sum(dim=-1, keepdim=True)


def segment_bpb_from_probs(probs, targets, segment_len):
    """Standard byte bpb: 8 bits for first byte + -log2 p(target) for rest."""
    probs = torch.as_tensor(probs, dtype=torch.float32)
    targets = torch.as_tensor(targets, dtype=torch.long)
    nll = -torch.log2(probs.gather(1, targets[:, None]).clamp_min(1e-12)).sum().item()
    return float((8.0 + nll) / float(segment_len))
