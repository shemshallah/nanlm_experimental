#!/usr/bin/env python3
"""Temporary: replace canonical 50M slot in promoted v2 checkpoint with fresh transformer."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, time
from pathlib import Path
import torch

BASE = "/home/ubuntu/data/ckpt/sscf_unified_stream_v2_best/sscf_unified_external_byte_joint_best.pt"
CAN = "/home/ubuntu/data/canonical_tx/canonical_best.pt"
OUTDIR = "/home/ubuntu/data/ckpt/sscf_unified_stream_v3_canonical_best"
OUTNAME = "sscf_unified_external_byte_joint_best.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", default=BASE)
    ap.add_argument("--canonical-state", default=CAN)
    ap.add_argument("--out-dir", default=OUTDIR)
    ap.add_argument("--out-name", default=OUTNAME)
    ap.add_argument("--canonical-temp", type=float, default=0.0)
    ap.add_argument("--meta-extra", default="")
    a = ap.parse_args()
    t0 = time.time()
    ck = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
    st = torch.load(a.canonical_state, map_location="cpu", weights_only=False)
    print("LOADED sec", round(time.time() - t0, 1), "canon state keys", list(st.keys()), flush=True)
    def to_fp32(sd):
        return {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    ck["weights"]["base_state_dict"] = to_fp32(st["base_state_dict"])
    ck["weights"]["wiki_shared"] = to_fp32(st["wiki_shared"])
    ck["weights"]["wiki_delta_wiki"] = to_fp32(st["wiki_delta_wiki"])
    ext = ck["config"]["external_hybrid"]
    ck["config"]["base_model"] = {"class": "CausalByteTransformer", "model_config": st["base_model"]["model_config"]}
    ck["config"]["wiki_adapter"] = st["wiki_adapter"]
    if a.canonical_temp > 0:
        ext.setdefault("canonical", {})["bit_temperature"] = float(a.canonical_temp)
    meta = ck.setdefault("meta", {})
    meta["canonical_replacement"] = {
        "class": "CausalByteTransformer",
        "model_config": st["base_model"]["model_config"],
        "wiki_adapter": st["wiki_adapter"],
        "train_calib_raw": st.get("calib"),
        "general_raw": st.get("general"),
        "general_mean": st.get("general_mean"),
        "step": st.get("step"),
        "base_checkpoint": a.base_ckpt,
        "note": "fresh dense causal byte transformer trained from scratch on train-only wiki + general train mix; calibration span and 2MB holdout excluded",
    }
    if a.meta_extra:
        meta["canonical_replacement"].update(json.loads(a.meta_extra))
    outdir = Path(a.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / a.out_name
    tmp = out.with_name(out.name + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, out)
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    (outdir / "SHA256").write_text(h.hexdigest() + "  " + out.name + "\n")
    print("DONE", out, out.stat().st_size, "sha", h.hexdigest(), "sec", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
