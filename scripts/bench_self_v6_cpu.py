#!/usr/bin/env python3
"""Tiny CPU diagnostic: do full v6.1 expert-identity + reliability paths beat summary-only v6?

Synthetic task (not a language benchmark): streams where one of E experts is
reliable per sequence/regime, other experts are noisy, and the router is their
noisy average.  A summary-only extension sees expert mean/std/range; v6.1 also
sees expert identity, online reliability credit assignment, and learned
associative memory.  Run: python scripts/bench_self_v6_cpu.py
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.sscf_self_v6 import SelfExtension, hardness_weights, self_training_loss


def make_data(seed: int, n_seq: int = 8, T: int = 32, E: int = 4):
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(n_seq, T, 8, generator=g) > 0.5).float()
    good = torch.arange(n_seq) % E
    eb = torch.randn(n_seq, E, T, 8, generator=g)
    sign = 2.0 * y - 1.0
    for b in range(n_seq):
        eb[b, int(good[b])] = 2.2 * sign[b] + 0.6 * torch.randn(T, 8, generator=g)
    router = 0.15 * eb.mean(dim=1) + 0.15 * torch.randn(n_seq, T, 8, generator=g)
    return router, eb, y


def to_bpb(out, y):
    return float((F.binary_cross_entropy_with_logits(out, y).item() / math.log(2.0)) * 8.0)


def freeze_to_legacy(ext: SelfExtension):
    names = ["expert_encoder", "expert_attn", "v2_core", "v2_h", "v2_direct", "memory2", "v2_mem_mod"]
    for nm in names:
        mod = getattr(ext, nm)
        for p in mod.parameters():
            p.requires_grad_(False)
    # outputs are already zero-initialized; keep new branches inactive
    return ext


def train_ext(mode: str, steps: int, lr: float, seed: int, T: int):
    torch.manual_seed(seed)
    ext = SelfExtension({"d_self": 32, "memory_slots": 8, "memory2_slots": 8,
                         "expert_embed_dim": 12, "max_experts": 8})
    if mode == "legacy":
        freeze_to_legacy(ext)
    ext.train()
    opt = torch.optim.AdamW([p for p in ext.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    tr = make_data(101, n_seq=12, T=T, E=4)
    va = make_data(202, n_seq=12, T=T, E=4)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        idx = rng.integers(0, tr[0].shape[0], size=4)
        rb, eb, yb = tr[0][idx], tr[1][idx], tr[2][idx]
        out, info = ext.forward_bits(rb, eb, yb, use_persistent=False)
        sw = hardness_weights(rb, yb)
        loss, _ = self_training_loss(out, rb, yb, info, aux_weight=0.02,
                                     anchor_weight=0.005, sample_weights=sw)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(ext.parameters(), 1.0); opt.step()
    ext.eval()
    with torch.no_grad():
        ebp = to_bpb(*ext.forward_bits(va[0], va[1], va[2], use_persistent=False)[:1], va[2])
    return ext, ebp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.monotonic()
    va = make_data(202, n_seq=12, T=a.T, E=4)
    base = to_bpb(va[0], va[2])
    ext_l, bpb_l = train_ext("legacy", a.steps, a.lr, a.seed, a.T)
    ext_f, bpb_f = train_ext("full", a.steps, a.lr, a.seed, a.T)
    report = {
        "status": "SELF_V6_CPU_SYNTHETIC_BENCH",
        "task": "synthetic_expert_reliability_stream (not a language benchmark)",
        "steps": a.steps, "T": a.T, "lr": a.lr,
        "router_bpb": base, "legacy_summary_v6_bpb": bpb_l, "full_v61_bpb": bpb_f,
        "legacy_gain": base - bpb_l, "full_gain": base - bpb_f,
        "full_vs_legacy_gain": bpb_l - bpb_f,
        "legacy_gate": float(ext_l.self_gate.detach()), "full_gate": float(ext_f.self_gate.detach()),
        "elapsed": time.monotonic() - t0,
    }
    print(json.dumps(report, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
