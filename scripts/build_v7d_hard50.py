#!/usr/bin/env python3
"""Build v7d 40-channel features for the train-only top-50% hard clean pool.

Selects rows from the 12-shard v7b clean pool using the same channel-3 raw BPB
criterion as build_hard_pool.py, then computes the 12 count-local corpus+stream
channels and 8 online-mixer channels in one batch and writes 40-channel shards.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RAW = "/home/ubuntu/data/v3data/wiki.train.raw"
MASK = "/home/ubuntu/data/v3data/wiki.train.maskedpool.raw"
SRC = "/home/ubuntu/data/retr_pool_v7b_clean_shards"
OUT = "/home/ubuntu/data/retr_pool_v7d_hard50_shards"
CAL_LO, CAL_HI, HOLDOUT = 17_500_000, 17_508_192, 2_000_000
LOCAL_ALPHAS = [-4.0, -6.0, -8.0] * 4
LOCAL_WLOCALS = [0.0] * 3 + [1.0] * 3 + [2.0] * 3 + [4.0] * 3
LOCAL_NAMES = [f"corpus_local_w{w:g}_a{a:g}"
               for w in (0.0, 1.0, 2.0, 4.0) for a in (-4.0, -6.0, -8.0)]
MIX_NAMES = [
    "online_mix_k1b5_lr04", "online_mix_k3b2_lr05",
    "online_mix_k1b5_lr07", "online_mix_matchb4_lr04",
    "online_match", "online_lowerbyte", "online_order1", "online_order2",
]


def row_scores(feats: np.ndarray, rows: np.ndarray, ch: int = 3) -> np.ndarray:
    bits = torch.from_numpy(
        np.unpackbits(rows[:, 1:].reshape(-1)).reshape(-1, 8).astype(np.float32))
    logits = torch.from_numpy(
        np.ascontiguousarray(feats[:, 1:, ch, :]).astype(np.float32)).reshape(-1, 8)
    nll = F.binary_cross_entropy_with_logits(logits, bits, reduction="none").sum(-1) / np.log(2.0)
    return nll.reshape(rows.shape[0], -1).mean(dim=1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=SRC)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--keep-frac", type=float, default=0.5)
    a = ap.parse_args()
    files = sorted(glob.glob(str(Path(a.src_dir) / "shard_*.npz")))
    parts, counts = [], []
    names = None
    for f in files:
        z = np.load(f)
        r = np.asarray(z["bytes"], dtype=np.uint8)
        ft = np.asarray(z["feats"], dtype=np.float32)
        assert ft.ndim == 4 and ft.shape[1] == 1025 and ft.shape[2] == 20, (f, ft.shape)
        if names is None:
            names = [str(x) for x in z["channel_names"].tolist()]
        sc = row_scores(ft, r, 3)
        parts.append((r, ft[:, :, :20, :], sc))
        print("SCORED", f, float(sc.mean()), flush=True)
    allsc = np.concatenate([p[2] for p in parts])
    thr = float(np.quantile(allsc, 1.0 - float(a.keep_frac)))
    sel_rows, sel_f20, sel_counts = [], [], []
    for r, f20, sc in parts:
        m = sc >= thr
        if m.any():
            sel_rows.append(np.ascontiguousarray(r[m]))
            sel_f20.append(np.ascontiguousarray(f20[m]))
            sel_counts.append(int(m.sum()))
    rows = np.ascontiguousarray(np.concatenate(sel_rows, axis=0))
    f20 = np.ascontiguousarray(np.concatenate(sel_f20, axis=0), dtype=np.float32)
    print("SELECTED", json.dumps({"rows": int(rows.shape[0]), "threshold": thr,
                                  "shards": sel_counts}), flush=True)

    from binarylm.bitfirst_unified import (
        scan_corpus_local_mix, scan_online_mixer, MIX_CONFIGS, BASE_MASK,
    )
    t0 = time.time()
    lm, _ = scan_corpus_local_mix(
        MASK, rows, alphas=LOCAL_ALPHAS, wlocals=LOCAL_WLOCALS,
        exclude_span=(CAL_LO, CAL_HI), holdout_bytes=HOLDOUT)
    lm12 = np.ascontiguousarray(lm.transpose(1, 2, 0, 3), dtype=np.float32)
    print("LOCALMIX_DONE", lm12.shape, "sec", round(time.time() - t0, 1), flush=True)
    base = np.ascontiguousarray(np.concatenate([f20, lm12], axis=2), dtype=np.float32)
    t1 = time.time()
    om, _ = scan_online_mixer(rows, base, MIX_CONFIGS,
                              base_mask=BASE_MASK, uniform_base_init=True)
    om8 = np.ascontiguousarray(om.transpose(1, 2, 0, 3), dtype=np.float32)
    print("ONLINE_MIX_DONE", om8.shape, "sec", round(time.time() - t1, 1), flush=True)
    feats = np.ascontiguousarray(np.concatenate([f20, lm12, om8], axis=2), dtype=np.float32)
    out_names = list(names[:20]) + LOCAL_NAMES + MIX_NAMES
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    pos = 0
    for i, n in enumerate(sel_counts):
        outp = od / f"shard_{i:02d}.npz"
        tmp = outp.with_name(outp.name + ".tmp.npz")
        np.savez(tmp,
                 bytes=np.ascontiguousarray(rows[pos:pos + n]),
                 feats=np.ascontiguousarray(feats[pos:pos + n]),
                 channel_names=np.array(out_names))
        tmp.replace(outp)
        pos += n
        print("SHARD_SAVED", i, n, flush=True)
    print("HARD50_V7D_DONE", json.dumps({"rows": int(rows.shape[0]),
                                           "channels": int(feats.shape[2]),
                                           "sec": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
