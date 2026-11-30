#!/usr/bin/env python3
"""Probe the trained state for an internal byte/letter alphabet.

We do not impose a tokenizer.  Instead we ask whether the 128-dimensional
recurrent state linearly separates the byte that was just consumed and the
byte that comes next.  Two readouts are used:

* closed-form ridge probes (fast, deterministic)
* k-means cluster purity / normalized mutual information

The probe is diagnostic only; it does not change the model.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.evaluate import sample_contexts
from binarylm.model import BinaryLM, State


@torch.no_grad()
def collect_states(
    model: BinaryLM,
    text: bytes,
    *,
    n: int,
    context_bits: int,
    batch: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ctx, nxt = sample_contexts(text, n=n, context_bits=context_bits, seed=91)
    current = np.array(
        [int("".join(str(b) for b in row[-8:]), 2) for row in ctx], dtype=np.int64
    )
    states: list[np.ndarray] = []
    for lo in range(0, n, batch):
        hi = min(n, lo + batch)
        x = torch.from_numpy(ctx[lo:hi].copy()).to(device).float() * 2 - 1
        _, state = model(x, None)
        vec = torch.cat(
            [state.h[0]] + [state.banks[i] for i in range(model.n_banks)], dim=-1
        )
        states.append(vec.detach().cpu().numpy())
    return np.concatenate(states, axis=0).astype(np.float32), current, nxt


def ridge_probe(x: np.ndarray, y: np.ndarray, classes: int, lam: float = 1.0) -> dict:
    x = x.astype(np.float64)
    x = (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6)
    n = len(x)
    rng = np.random.default_rng(123)
    order = rng.permutation(n)
    split = int(n * 0.8)
    tr, te = order[:split], order[split:]
    xtr = np.c_[x[tr], np.ones(len(tr))]
    xte = np.c_[x[te], np.ones(len(te))]
    ytr = np.eye(classes)[y[tr]]
    reg = np.eye(xtr.shape[1]) * lam
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xtr.T @ xtr + reg, xtr.T @ ytr)
    pred_tr = (xtr @ w).argmax(1)
    pred_te = (xte @ w).argmax(1)
    return {
        "classes": classes,
        "train_accuracy": float((pred_tr == y[tr]).mean()),
        "test_accuracy": float((pred_te == y[te]).mean()),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
    }


def kmeans_nmi(x: np.ndarray, labels: np.ndarray, k: int = 64, iters: int = 25) -> dict:
    x = x.astype(np.float32)
    x = (x - x.mean(0, keepdims=True)) / (x.std(0, keepdims=True) + 1e-6)
    torch.manual_seed(0)
    xt = torch.from_numpy(x)
    # k-means++-lite: sample initial centers from the data.
    idx = torch.randperm(len(xt))[:k]
    centers = xt[idx].clone()
    assign = torch.zeros(len(xt), dtype=torch.long)
    for _ in range(iters):
        d = torch.cdist(xt, centers)
        assign = d.argmin(1)
        for c in range(k):
            mask = assign == c
            if mask.any():
                centers[c] = xt[mask].mean(0)
    # NMI between cluster assignment and byte label.
    a = assign.numpy()
    b = labels
    n = len(a)
    # Contingency table.
    ca = np.bincount(a, minlength=k)
    cb = np.bincount(b)
    table = np.zeros((k, len(cb)), dtype=np.float64)
    for i in range(n):
        table[a[i], b[i]] += 1
    pa = ca / n
    pb = cb / n
    pab = table / n
    eps = 1e-12
    mi = 0.0
    for i in range(k):
        for j in range(len(cb)):
            if pab[i, j] > 0:
                mi += pab[i, j] * math.log(pab[i, j] / (pa[i] * pb[j] + eps) + eps)
    ha = -(pa[pa > 0] * np.log(pa[pa > 0] + eps)).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0] + eps)).sum()
    nmi = mi / (0.5 * (ha + hb) + eps)
    # Purity: each cluster's majority label.
    purity = table.max(1).sum() / n
    return {
        "k": k,
        "nmi": float(nmi),
        "purity": float(purity),
        "cluster_sizes": ca.tolist(),
    }


def effective_rank(x: np.ndarray) -> float:
    x = x - x.mean(0, keepdims=True)
    cov = x.T @ x / max(1, len(x) - 1)
    e = np.linalg.eigvalsh(cov).clip(0)
    p = e / max(1e-30, e.sum())
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("artifacts/run/final.pt"))
    ap.add_argument("--val-text", type=Path, default=Path("artifacts/run/val_text.bin"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/run/alphabet_probe.json"))
    ap.add_argument("--contexts", type=int, default=20_000)
    ap.add_argument("--context-bits", type=int, default=128)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BinaryLM.from_state_dict(
        ck["model"], seed=ck.get("config", {}).get("seed", 1234)
    ).to(device)
    model.eval()
    text = args.val_text.read_bytes()
    states, current, nxt = collect_states(
        model,
        text,
        n=args.contexts,
        context_bits=args.context_bits,
        batch=args.batch,
        device=device,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "bits": int(ck.get("bits_seen", 0)),
        "n": int(len(states)),
        "state_dim": int(states.shape[1]),
        "context_bits": args.context_bits,
        "effective_rank": effective_rank(states),
        "current_byte": {
            "ridge_256": ridge_probe(states, current, 256),
            "ridge_letter_space": ridge_probe(
                states,
                np.where(
                    (current >= ord("a")) & (current <= ord("z")),
                    current - ord("a"),
                    np.where(current == 32, 26, 27),
                ),
                28,
            ),
        },
        "next_byte": {
            "ridge_256": ridge_probe(states, nxt, 256),
            "ridge_letter_space": ridge_probe(
                states,
                np.where(
                    (nxt >= ord("a")) & (nxt <= ord("z")),
                    nxt - ord("a"),
                    np.where(nxt == 32, 26, 27),
                ),
                28,
            ),
        },
        "clusters": {
            "current_byte": kmeans_nmi(states, current, k=64),
            "next_byte": kmeans_nmi(states, nxt, k=64),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
