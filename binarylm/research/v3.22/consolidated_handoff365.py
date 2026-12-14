"""Read-only audit for v3.65 consolidated NaNGenesis candidates.

The v3.65 distillation writer stores native weights and AdamW state, but
not the recurrent stream state or RNG state. Such artifacts are valid
weight/optimizer warm starts, not exact mid-stream resumes.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from nangenesis341 import NaNGenesis, PARAMETERS
from train342_native import verify
from continue339 import fingerprint


def finite_tree(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tree(k) and finite_tree(v) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return all(finite_tree(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--scale", type=int, choices=(50, 128), default=50)
    p.add_argument("--expected-parent-hash")
    p.add_argument("--expected-weights-hash")
    p.add_argument("--require-exact-resume", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out")
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    path = Path(a.checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {"weights", "optimizer", "metadata", "step", "parent_bits", "distillation"}
    missing = sorted(required - set(payload))
    assert not missing, f"missing v3.65 consolidated fields: {missing}"

    meta = payload["metadata"]
    report = payload["distillation"]
    assert int(meta["scale"]) == a.scale
    assert int(report.get("bits", -1)) > 0
    assert int(report.get("steps", -1)) == int(payload["step"])
    assert int(payload["parent_bits"]) >= 0

    model = NaNGenesis(a.scale)
    model.load_state_dict(payload["weights"], strict=True)
    parameter_count = sum(x.numel() for x in model.parameters())
    assert parameter_count == PARAMETERS[a.scale], (parameter_count, PARAMETERS[a.scale])
    weights_hash = fingerprint(model.state_dict())
    parent_hash = report.get("parent_hash", meta.get("parent_hash"))
    declared_hash = report.get("weights_hash", meta.get("weights_hash"))
    if declared_hash:
        assert weights_hash == declared_hash, (weights_hash, declared_hash)
    if a.expected_parent_hash:
        assert parent_hash == a.expected_parent_hash, (parent_hash, a.expected_parent_hash)
    if a.expected_weights_hash:
        assert weights_hash == a.expected_weights_hash, (weights_hash, a.expected_weights_hash)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, foreach=False)
    optimizer.load_state_dict(payload["optimizer"])
    optimizer_finite = finite_tree(optimizer.state_dict())
    assert optimizer_finite, "non-finite optimizer state"

    probe = torch.zeros((1, 64), dtype=torch.long)
    _, checks = verify(model, probe)
    exact_resume_fields = {"state", "rng"}
    missing_resume = sorted(exact_resume_fields - set(payload))
    exact_resume = not missing_resume
    if a.require_exact_resume:
        assert exact_resume, (
            "checkpoint is not an exact mid-stream resume; missing "
            + ", ".join(missing_resume)
        )

    result = {
        "status": "PASS",
        "format": "v3.65-consolidated-distill",
        "checkpoint": str(path),
        "bytes": path.stat().st_size,
        "version": meta.get("version"),
        "scale": a.scale,
        "parameters": parameter_count,
        "step": int(payload["step"]),
        "distillation_bits": int(report["bits"]),
        "parent_bits": int(payload["parent_bits"]),
        "cumulative_bits": int(meta.get("cumulative_training_bits", 0)),
        "parent_hash": parent_hash,
        "weights_hash": weights_hash,
        "optimizer_restored_during_training": bool(report.get("optimizer_restored", False)),
        "optimizer_state_finite": optimizer_finite,
        "exact_midstream_resume": exact_resume,
        "missing_exact_resume_fields": missing_resume,
        "native_checks": checks,
        "distillation_report": report,
    }
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if a.out:
        Path(a.out).write_text(encoded + "\n")
    print("V365_HANDOFF_AUDIT", encoded, flush=True)


if __name__ == "__main__":
    main()
