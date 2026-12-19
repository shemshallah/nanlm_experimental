"""Fail-closed GPU/data preflight for the universal byte-adapter experiment.

This performs no training and does not alter checkpoints. Run it in the prepared
Colab/T4 runtime before allocating GPU memory to the experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from binarylm.causal_residual_retrieval import load_index, sha256_file
from binarylm.adapters.sharded_byte_index import ShardedCausalByteIndex


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--base-checkpoint", type=Path, required=True)
    ap.add_argument("--sscf-checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--expected-exclusion", action="append", default=[],
                    help="required exact interval START:END; repeatable")
    args = ap.parse_args()

    for label, path in (("train", args.train),
                        ("base checkpoint", args.base_checkpoint),
                        ("SSCF checkpoint", args.sscf_checkpoint)):
        if not path.is_file():
            raise SystemExit(f"missing {label}: {path}")
    if not args.index.exists():
        raise SystemExit(f"missing index: {args.index}")

    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but torch.cuda.is_available() is false")
        device = torch.device(args.device)
        props = torch.cuda.get_device_properties(device)
        gpu = {"name": props.name, "total_memory_bytes": int(props.total_memory),
               "compute_capability": f"{props.major}.{props.minor}"}
    else:
        device = torch.device(args.device)
        gpu = None

    digest = sha256_file(args.train)
    if args.index.is_dir():
        sharded = ShardedCausalByteIndex(args.index, verify_hashes=True)
        index_meta = sharded.manifest
        context_bytes = sharded.context_bytes
        index_source_hash = index_meta["source_sha256"]
        index_stride = index_meta["stride"]
        index_records = index_meta["total_records"]
        index_unique = index_meta["total_unique_pairs"]
        index_exclusions = tuple(tuple(map(int, x)) for x in index_meta["exclude_ranges"])
        index_bytes = sum(p.stat().st_size for p in args.index.rglob("*") if p.is_file())
    else:
        index = load_index(args.index)
        context_bytes = index["context_bytes"]
        index_source_hash = index["source_sha256"]
        index_stride = index["stride"]
        index_records = int(index["counts"].sum())
        index_unique = int(index["keys"].size)
        index_exclusions = tuple(tuple(map(int, x)) for x in index["exclude_ranges"])
        index_bytes = args.index.stat().st_size
    if index_source_hash != digest:
        raise SystemExit("index source SHA-256 does not match the supplied training corpus")
    if context_bytes not in range(1, 7):
        raise SystemExit("unsupported context width")

    expected = []
    for spec in args.expected_exclusion:
        try:
            lo, hi = map(int, spec.split(":"))
        except Exception as exc:
            raise SystemExit(f"invalid exclusion {spec!r}; expected START:END") from exc
        expected.append((lo, hi))
    actual = index_exclusions
    if expected and tuple(sorted(expected)) != actual:
        raise SystemExit(f"index exclusions {actual} != required exclusions {tuple(sorted(expected))}")

    disk = shutil.disk_usage(args.index.parent)
    report = {
        "status": "PREFLIGHT_PASS",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "gpu": gpu,
        "train_path": str(args.train),
        "train_bytes": args.train.stat().st_size,
        "train_sha256": digest,
        "index_path": str(args.index),
        "index_context_bytes": context_bytes,
        "index_stride": index_stride,
        "index_records": index_records,
        "index_unique_pairs": index_unique,
        "index_exclusions": actual,
        "index_bytes": index_bytes,
        "base_checkpoint_bytes": args.base_checkpoint.stat().st_size,
        "sscf_checkpoint_bytes": args.sscf_checkpoint.stat().st_size,
        "disk_free_bytes_at_index_location": disk.free,
        "checkpoint_hashes": {
            "base": sha256_file(args.base_checkpoint),
            "sscf": sha256_file(args.sscf_checkpoint),
        },
        "note": "Preflight only: no model loaded, no GPU kernels run, no weights modified.",
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
