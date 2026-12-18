"""v3.79 handoff audit for the native 50M trainer checkpoint.

This is a read-only validator. It never rewrites weights, optimizer slots,
recurrent state, RNG state, or metadata. It intentionally rejects legacy
v3.56 consolidated-model artifacts: those are not interchangeable with the
50M NaNGenesis trainer checkpoint.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import torch
from nangenesis341 import NaNGenesis, PARAMETERS, VERSION


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def finite_tree(value, path="root"):
    if torch.is_tensor(value):
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"non-finite tensor in {path}")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            finite_tree(v, f"{path}.{k}")
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            finite_tree(v, f"{path}[{i}]")


def audit(path: str, expected_train_sha256: str | None = None,
          expected_weights_sha256: str | None = None) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    required = {"weights", "optimizer", "state", "metadata", "step", "history",
                "parent_bits", "rng", "cuda_rng"}
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"not a resumable native trainer checkpoint; missing {missing}")
    meta = payload["metadata"]
    if meta.get("version") != VERSION or meta.get("mode") != "episodic":
        raise ValueError(("wrong architecture lineage", meta.get("version"), meta.get("mode"), VERSION))
    scale = int(meta["scale"])
    if scale != 50:
        raise ValueError(f"expected 50M scale, got {scale}")
    if expected_train_sha256 and meta.get("train_sha256") != expected_train_sha256:
        raise ValueError("training corpus SHA256 mismatch")
    model = NaNGenesis(scale)
    model.load_state_dict(payload["weights"], strict=True)
    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != PARAMETERS[scale]:
        raise ValueError(("parameter count mismatch", parameter_count, PARAMETERS[scale]))
    optimizer = payload["optimizer"]
    if not isinstance(optimizer, dict) or "state" not in optimizer or "param_groups" not in optimizer:
        raise ValueError("optimizer state is missing or malformed")
    finite_tree(optimizer, "optimizer")
    finite_tree(payload["state"], "recurrent_state")
    step = int(payload["step"])
    parent_bits = int(payload["parent_bits"])
    if step < 0 or parent_bits < 0:
        raise ValueError("negative training progress")
    weights_hash = hashlib.sha256()
    for key, tensor in sorted(payload["weights"].items()):
        weights_hash.update(key.encode())
        weights_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    digest = weights_hash.hexdigest()
    if expected_weights_sha256 and digest != expected_weights_sha256:
        raise ValueError("native weights hash mismatch")
    if not torch.is_tensor(payload["rng"]):
        raise ValueError("CPU RNG state missing")
    return {
        "status": "NATIVE_50M_RESUME_CHECKPOINT_PASS",
        "path": str(Path(path)),
        "file_sha256": sha256(path),
        "weights_sha256": digest,
        "train_sha256": meta.get("train_sha256"),
        "valid_sha256": meta.get("valid_sha256"),
        "version": meta.get("version"),
        "mode": meta.get("mode"),
        "scale": scale,
        "parameters": parameter_count,
        "step": step,
        "parent_bits": parent_bits,
        "optimizer_state_entries": len(optimizer["state"]),
        "optimizer_parameter_groups": len(optimizer["param_groups"]),
        "has_recurrent_state": payload["state"] is not None,
        "has_cuda_rng": bool(payload["cuda_rng"]),
        "resumable": True,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--expected-train-sha256")
    p.add_argument("--expected-weights-sha256")
    p.add_argument("--out")
    a = p.parse_args()
    result = audit(a.checkpoint, a.expected_train_sha256, a.expected_weights_sha256)
    text = json.dumps(result, indent=2, allow_nan=False)
    if a.out:
        Path(a.out).write_text(text + "\\n")
    print(text)


if __name__ == "__main__":
    main()
