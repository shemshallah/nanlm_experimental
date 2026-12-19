"""Build a residual memory from a verified prequential prediction artifact.

Input NPZ arrays: contexts [N,C] uint8, targets [N] uint8, logits [N,8]
float. The artifact must contain predictions made before target updates, or
from a source partition disjoint from the model's training data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from binarylm.prequential_residual_memory import (
    build_residual_memory, save_residual_memory, sha256_file,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True,
                    help="exact source byte stream used for these prediction rows")
    ap.add_argument("--model", type=Path, required=True,
                    help="exact model checkpoint that generated the logits")
    ap.add_argument("--protocol", choices=("prequential", "disjoint"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for p in (args.predictions, args.source, args.model):
        if not p.is_file():
            raise SystemExit(f"missing input: {p}")
    with np.load(args.predictions, allow_pickle=False) as z:
        required = {"contexts", "targets", "logits"}
        if not required.issubset(z.files):
            raise SystemExit(f"prediction artifact missing arrays: {sorted(required-set(z.files))}")
        memory = build_residual_memory(
            z["contexts"], z["targets"], z["logits"],
            protocol=args.protocol, source_sha256=sha256_file(args.source),
            model_sha256=sha256_file(args.model),
        )
    save_residual_memory(args.out, memory)
    print(json.dumps({
        "format": memory["format"], "protocol": memory["protocol"],
        "records": memory["records"], "unique_states": int(len(memory["keys"])),
        "context_bytes": memory["context_bytes"],
        "source_sha256": memory["source_sha256"],
        "model_sha256": memory["model_sha256"], "output": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
