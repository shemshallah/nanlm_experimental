#!/usr/bin/env python3
"""Build full 40-channel v7d memory features for all 12 v7b clean pool shards.

Processes groups of 4 shards (4096 rows) per localmix call to stay well inside
48GB host memory, then saves per-shard 40-channel shards compatible with the
v7d hard25/hard50 schema.  Strictly train-only pool rows.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MASK = "/home/ubuntu/data/v3data/wiki.train.maskedpool.raw"
SRC = "/home/ubuntu/data/retr_pool_v7b_clean_shards"
OUT = "/home/ubuntu/data/retr_pool_v7d_full_clean_shards"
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=SRC)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--batch-shards", type=int, default=4)
    a = ap.parse_args()
    files = sorted(glob.glob(str(Path(a.src_dir) / "shard_*.npz")))
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    from binarylm.bitfirst_unified import (
        scan_corpus_local_mix, scan_online_mixer, MIX_CONFIGS, BASE_MASK,
    )
    names20 = None
    for bs in range(0, len(files), int(a.batch_shards)):
        batch_files = files[bs:bs + int(a.batch_shards)]
        parts_r, parts_f, counts, indices = [], [], [], []
        for f in batch_files:
            z = np.load(f)
            r = np.asarray(z["bytes"], dtype=np.uint8)
            ft = np.asarray(z["feats"], dtype=np.float32)
            if ft.ndim != 4 or ft.shape[1] != 1025 or ft.shape[2] != 20:
                raise ValueError(f"unexpected v7b shard {f} {ft.shape}")
            if names20 is None:
                names20 = [str(x) for x in z["channel_names"].tolist()[:20]]
            parts_r.append(r); parts_f.append(ft[:, :, :20, :]); counts.append(int(r.shape[0]))
            indices.append(int(Path(f).stem.split("_")[1]))
        rows = np.ascontiguousarray(np.concatenate(parts_r, axis=0))
        f20 = np.ascontiguousarray(np.concatenate(parts_f, axis=0), dtype=np.float32)
        del parts_r, parts_f
        t0 = time.time()
        lm, _ = scan_corpus_local_mix(
            MASK, rows, alphas=LOCAL_ALPHAS, wlocals=LOCAL_WLOCALS,
            exclude_span=(CAL_LO, CAL_HI), holdout_bytes=HOLDOUT)
        lm12 = np.ascontiguousarray(lm.transpose(1, 2, 0, 3), dtype=np.float32)
        del lm
        print("BATCH_LOCALMIX", indices, lm12.shape, "sec", round(time.time() - t0, 1), flush=True)
        base = np.ascontiguousarray(np.concatenate([f20, lm12], axis=2), dtype=np.float32)
        t1 = time.time()
        om, _ = scan_online_mixer(rows, base, MIX_CONFIGS,
                                  base_mask=BASE_MASK, uniform_base_init=True)
        om8 = np.ascontiguousarray(om.transpose(1, 2, 0, 3), dtype=np.float32)
        del om, base
        print("BATCH_ONLINE_MIX", indices, om8.shape, "sec", round(time.time() - t1, 1), flush=True)
        feats = np.ascontiguousarray(np.concatenate([f20, lm12, om8], axis=2), dtype=np.float32)
        del f20, lm12, om8
        out_names = list(names20) + LOCAL_NAMES + MIX_NAMES
        pos = 0
        for idx, n in zip(indices, counts):
            outp = od / f"shard_{idx:02d}.npz"
            tmp = outp.with_name(outp.name + ".tmp.npz")
            np.savez(tmp,
                     bytes=np.ascontiguousarray(rows[pos:pos + n]),
                     feats=np.ascontiguousarray(feats[pos:pos + n]),
                     channel_names=np.array(out_names))
            tmp.replace(outp)
            pos += n
            print("SHARD_SAVED", idx, n, flush=True)
        del rows, feats
        gc.collect()
    print("FULL_CLEAN_V7D_DONE", json.dumps({"shards": len(files),
                                              "channels": 40}), flush=True)


if __name__ == "__main__":
    main()
