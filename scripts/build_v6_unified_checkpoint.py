#!/usr/bin/env python3
"""Attach a trained v6 SelfExtension payload to a v5 unified checkpoint and save one file."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import torch
from binarylm.sscf_self_v6 import SelfExtension, attach_self_extension


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-checkpoint", required=True)
    ap.add_argument("--extension", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync-persistent", action="store_true",
                    help="seed persistent memory buffers from trained memory parameter values")
    ap.add_argument("--meta-json", default="{}")
    a = ap.parse_args()
    base = torch.load(a.base_checkpoint, map_location="cpu", weights_only=False)
    payload = torch.load(a.extension, map_location="cpu", weights_only=False)
    if "state_dict" not in payload and "weights" in payload:
        payload = payload["weights"]["self_extension"]
    ext = SelfExtension.from_payload(payload)
    if a.sync_persistent:
        ext.sync_persistent_memory_from_parameters()
    meta = json.loads(a.meta_json) if a.meta_json else {}
    meta.setdefault("v6_self_extension", {
        "source_extension": str(a.extension),
        "gate": float(ext.self_gate.detach()),
        "sync_persistent": bool(a.sync_persistent),
    })
    ck = attach_self_extension(base, ext, meta_update=meta)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    ex_params = sum(p.numel() for p in ext.parameters())
    print(json.dumps({"status": "V6_UNIFIED_CHECKPOINT_BUILT", "out": str(out),
                      "bytes": os.path.getsize(out), "sha256": h.hexdigest(),
                      "gate": float(ext.self_gate.detach()),
                      "extension_params": ex_params}))


if __name__ == "__main__":
    main()
