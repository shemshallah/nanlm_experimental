#!/usr/bin/env python3
"""Append online context-mixing channels to v7b pool and calibration cache."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

V7B = "/home/ubuntu/data/retr_pool_v7b_clean_shards"
OUT = "/home/ubuntu/data/retr_pool_v7c_clean_shards"
CAL7B = "/home/ubuntu/work/retr_calib_v7b.npz"
CAL7C = "/home/ubuntu/work/retr_calib_v7c.npz"
BASE_MASK = [1,1,1,1,1,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1]
CONFIGS = [
    dict(buckets=2, bucket_kind=3, lr=0.12),
    dict(buckets=5, bucket_kind=1, lr=0.12),
    dict(buckets=1, bucket_kind=0, lr=0.12),
    dict(raw_expert=30),  # local match model
    dict(raw_expert=25),  # lowercase byte-context model
]
NEW_NAMES = ["online_mix_k3_b2", "online_mix_k1_b5", "online_mix_plain",
             "online_match", "online_lowerbyte"]


def build_calib(out_path: Path):
    from binarylm.bitfirst_unified import scan_online_mixer
    z = np.load(CAL7B)
    segs = np.asarray(z["bytes"], dtype=np.uint8).reshape(4, 2048)
    old = np.asarray(z["feats"], dtype=np.float32)
    names = [str(x) for x in z["channel_names"].tolist()]
    flat_bytes = np.ascontiguousarray(segs.reshape(1, -1))
    flat_base = np.ascontiguousarray(old.reshape(1, 8192, 20, 8))
    t0 = time.time()
    bits, meta = scan_online_mixer(flat_bytes, flat_base, CONFIGS, base_mask=BASE_MASK)
    new = np.ascontiguousarray(bits.reshape(len(CONFIGS), 4, 2048, 8).transpose(1, 2, 0, 3), dtype=np.float32)
    feats = np.ascontiguousarray(np.concatenate([old, new], axis=2), dtype=np.float32)
    np.savez(out_path, bytes=segs, feats=feats, channel_names=np.array(names + NEW_NAMES),
             online_meta=meta.reshape(4, 2048))
    print("CALIB_V7C_SAVED", json.dumps({"path": str(out_path), "shape": list(feats.shape),
                                         "sec": round(time.time() - t0, 1)}), flush=True)


def build_shard(index: int, out_dir: Path, v7b_dir: Path):
    from binarylm.bitfirst_unified import scan_online_mixer
    out_path = out_dir / f"shard_{index:02d}.npz"
    if out_path.exists():
        z = np.load(out_path)
        if z["feats"].shape[2] == 25:
            print("SKIP", index, flush=True); return
    z = np.load(v7b_dir / f"shard_{index:02d}.npz")
    rows = np.ascontiguousarray(np.asarray(z["bytes"], dtype=np.uint8))
    old = np.asarray(z["feats"], dtype=np.float32)
    names = [str(x) for x in z["channel_names"].tolist()]
    t0 = time.time()
    bits, meta = scan_online_mixer(rows, old[:, :, :20, :], CONFIGS, base_mask=BASE_MASK)
    new = np.ascontiguousarray(bits.transpose(1, 2, 0, 3), dtype=np.float32)
    feats = np.ascontiguousarray(np.concatenate([old, new], axis=2), dtype=np.float32)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(tmp, bytes=rows, feats=feats, channel_names=np.array(names + NEW_NAMES),
             online_meta=meta)
    tmp.replace(out_path)
    print("SHARD_V7C_SAVED", index, "shape", feats.shape,
          "sec", round(time.time() - t0, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7b-dir", default=V7B)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--calib-out", default=CAL7C)
    ap.add_argument("--shard", type=int, default=-1)
    a = ap.parse_args()
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    if a.calib:
        build_calib(Path(a.calib_out))
    if a.shard >= 0:
        build_shard(int(a.shard), od, Path(a.v7b_dir))


if __name__ == "__main__":
    main()
