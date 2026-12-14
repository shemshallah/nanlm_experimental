"""Matched four-panel evaluation for native v3.65 consolidated candidates.

Uses the same held-out panel construction as evaluate363: two disjoint
segments per panel, identical offsets and deterministic noise seeds.
No training, calibration, or checkpoint mutation occurs here.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from nangenesis341 import NaNGenesis, PARAMETERS
from train337_wide import rawbits
from train295 import gaps
from train342_native import verify
from train343 import WIKI_VALID
from continue339 import fingerprint
from recovery356 import generation

LOG2 = math.log(2)


@torch.no_grad()
def evaluate_panel(model, data, chunk, length, noisy, external):
    rows = []
    model.eval()
    for j, frac in enumerate((1, 3) if external else (0, 2)):
        off = ((len(data) - length) * frac // 4) // 8 * 8
        assert off + length <= len(data)
        bits = (
            gaps(data, off, length, np.random.default_rng(34510 + j))
            if noisy else data[off:off + length]
        )
        x = torch.as_tensor(bits, dtype=torch.long)[None]
        state = None
        loss = hits = all8 = 0.0
        for i in range(0, length, chunk):
            b = x[:, i:i + chunk]
            lp, state, *_ = model(b, state)
            loss += float(-lp.gather(-1, b[..., None]).sum() / LOG2)
            right = lp.argmax(-1) == b
            hits += int(right.sum())
            all8 += int(right.reshape(-1, 8).all(-1).sum())
        rows.append({
            "offset_bits": off,
            "bits": length,
            "bits_per_8bits": 8 * loss / length,
            "bit_accuracy": hits / length,
            "all8_correct": 8 * all8 / length,
        })
    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("bits_per_8bits", "bit_accuracy", "all8_correct")
    }
    return {"rows": rows, "metrics": metrics}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--scale", type=int, choices=(50, 128), default=50)
    p.add_argument("--dev", required=True)
    p.add_argument("--wiki-valid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-bits", type=int, default=65536)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--skip-generation", action="store_true")
    a = p.parse_args()
    assert a.eval_bits > 0 and a.eval_bits % a.chunk == 0
    assert a.chunk % 8 == 0
    torch.set_num_threads(a.threads)
    torch.manual_seed(36565)
    started = time.monotonic()

    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    assert {"weights", "optimizer", "metadata", "step", "parent_bits", "distillation"} <= set(payload)
    meta = payload["metadata"]
    assert int(meta["scale"]) == a.scale
    model = NaNGenesis(a.scale)
    model.load_state_dict(payload["weights"], strict=True)
    assert sum(x.numel() for x in model.parameters()) == PARAMETERS[a.scale]
    weights_hash = fingerprint(model.state_dict())
    declared_hash = payload["distillation"].get("weights_hash")
    if declared_hash:
        assert weights_hash == declared_hash
    _, checks = verify(model, torch.zeros((1, 128), dtype=torch.long))

    dev, dev_hash = rawbits(a.dev)
    wiki, wiki_hash = rawbits(a.wiki_valid)
    assert wiki_hash == WIKI_VALID, (wiki_hash, WIKI_VALID)
    panels = {
        "dev_clean": evaluate_panel(model, dev, a.chunk, a.eval_bits, False, False),
        "dev_noise": evaluate_panel(model, dev, a.chunk, a.eval_bits, True, False),
        "wiki_valid_clean": evaluate_panel(model, wiki, a.chunk, a.eval_bits, False, True),
        "wiki_valid_noise": evaluate_panel(model, wiki, a.chunk, a.eval_bits, True, True),
    }
    samples = [] if a.skip_generation else generation(model)
    report = {
        "status": "PASS",
        "version": "3.65-native-four-panel",
        "checkpoint": str(Path(a.checkpoint)),
        "scale": a.scale,
        "parameters": PARAMETERS[a.scale],
        "step": int(payload["step"]),
        "weights_hash": weights_hash,
        "parent_hash": payload["distillation"].get("parent_hash", meta.get("parent_hash")),
        "parent_bits": int(payload["parent_bits"]),
        "cumulative_training_bits": int(meta.get("cumulative_training_bits", 0)),
        "optimizer_restored_during_training": bool(payload["distillation"].get("optimizer_restored", False)),
        "dev_sha256": dev_hash,
        "wiki_valid_sha256": wiki_hash,
        "native_checks": checks,
        "panels": panels,
        "generation": samples,
        "seconds": time.monotonic() - started,
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(encoded + "\n")
    print("V365_FOUR_PANEL_EVALUATION", encoded, flush=True)


if __name__ == "__main__":
    main()
