#!/usr/bin/env python3
"""Select harder train-only clean-pool rows using only retrieval-feature BPB.

Calibration spans are typically harder than average random corpus rows.  This
script ranks pool rows by the raw BPB of a strong static char retrieval channel
(v7b channel 3, char_wb_dyn8) on bytes 1..1024 and writes a filtered pool with
the top fraction highest-loss rows (strictly train-only data; no calib/panels).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def row_scores(feats: np.ndarray, rows: np.ndarray, ch: int = 3) -> np.ndarray:
    # feats [N,T,C,8], rows [N,T] uint8. Target bytes 1..T-1 for feat idx 1..
    import torch
    import torch.nn.functional as F
    bits = torch.from_numpy(np.unpackbits(rows[:, 1:].reshape(-1)).reshape(-1, 8).astype(np.float32))
    logits = torch.from_numpy(np.ascontiguousarray(feats[:, 1:, ch, :]).astype(np.float32)).reshape(-1, 8)
    nll = F.binary_cross_entropy_with_logits(logits, bits, reduction="none").sum(-1) / np.log(2.0)
    return nll.reshape(rows.shape[0], -1).mean(dim=1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/ubuntu/data/retr_pool_v7b_clean_shards")
    ap.add_argument("--out", default="/home/ubuntu/data/retr_pool_v7b_hard_shards")
    ap.add_argument("--keep-frac", type=float, default=0.5)
    ap.add_argument("--channel", type=int, default=3)
    a = ap.parse_args()
    src = Path(a.src); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.npz"))
    all_scores = []
    parts = []
    for f in files:
        z = np.load(f)
        rows = np.asarray(z["bytes"], dtype=np.uint8)
        feats = np.asarray(z["feats"], dtype=np.float32)
        sc = row_scores(feats, rows, a.channel)
        all_scores.append(sc); parts.append((f, rows, feats, sc, [str(x) for x in z["channel_names"].tolist()]))
        print("SCORED", f.name, float(sc.mean()), flush=True)
    scores = np.concatenate(all_scores)
    thr = float(np.quantile(scores, 1.0 - float(a.keep_frac)))
    print("THRESHOLD", thr, "kept_frac", float((scores >= thr).mean()), flush=True)
    n_out = 0
    for idx, (f, rows, feats, sc, names) in enumerate(parts):
        mask = sc >= thr
        if not mask.any():
            continue
        r2 = np.ascontiguousarray(rows[mask]); f2 = np.ascontiguousarray(feats[mask])
        outp = out / f.name
        tmp = outp.with_name(outp.name + ".tmp.npz")
        np.savez(tmp, bytes=r2, feats=f2, channel_names=np.array(names))
        tmp.replace(outp)
        n_out += int(mask.sum())
        print("WROTE", outp.name, int(mask.sum()), flush=True)
    print("HARD_POOL_DONE", n_out, flush=True)


if __name__ == "__main__":
    main()
