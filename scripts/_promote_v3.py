#!/usr/bin/env python3
"""Temporary: build promoted unified checkpoint v2 from preserved base + tuned JointBitHead scalars."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, time
from pathlib import Path
import torch

BASE = "/home/ubuntu/data/ckpt/sscf_unified_stream_best/sscf_unified_external_byte_joint_best.pt"
OUTDIR = "/home/ubuntu/data/ckpt/sscf_unified_stream_v2_best"
OUTNAME = "sscf_unified_external_byte_joint_best.pt"


def apply_overrides(cfg_full, ov):
    ext = cfg_full["external_hybrid"]
    port = cfg_full.setdefault("portable_static", {})
    if "canonical_temp" in ov:
        ext["canonical"]["bit_temperature"] = float(ov["canonical_temp"])
    if "static_temp" in ov:
        port["bit_temperature"] = float(ov["static_temp"])
    for bb in ext.get("backbones") or []:
        for v in bb.get("views", []) or []:
            vid = str(v.get("id"))
            if vid in (ov.get("temps") or {}):
                v["bit_temperature"] = float(ov["temps"][vid])
    for v in ext.get("extra_router_views") or []:
        vid = str(v.get("id"))
        if vid in (ov.get("extra_temps") or {}):
            v["bit_temperature"] = float(ov["extra_temps"][vid])
    for fe in ext.get("fusion_experts") or []:
        fname = str(fe.get("name", "wb"))
        fo = (ov.get("fusion") or {}).get(fname)
        if fo:
            if "canonical_weight" in fo:
                fe["canonical_weight"] = float(fo["canonical_weight"])
            for eid, w in (fo.get("external_weights") or {}).items():
                fe["external_weights"][eid] = float(w)
    r = ext.setdefault("router", {})
    ro = ov.get("router") or {}
    for k in ("alpha", "gamma"):
        if k in ro:
            r[k] = float(ro[k])
    if "priors" in ro:
        r["priors"] = [float(x) for x in ro["priors"]]
    if "online" in ov:
        ext["online_adaptation"] = copy.deepcopy(ov["online"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", default=BASE)
    ap.add_argument("--overrides", default="/home/ubuntu/data/joint_overrides_v3.json")
    ap.add_argument("--out-dir", default=OUTDIR)
    ap.add_argument("--out-name", default=OUTNAME)
    ap.add_argument("--stream-config", default='{"enabled":true,"canonical":1024,"notokenlm":1024,"bytelm":256,"bytelm_local":128,"full_byte_alignment":true}')
    ap.add_argument("--online-config", default='{"enabled":true,"lr":0.1,"update_rule":"adagrad"}')
    ap.add_argument("--meta-extra", default="")
    ap.add_argument("--no-keep-old-on-disk", action="store_true")
    a = ap.parse_args()
    t0 = time.monotonic()
    ck = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
    print("LOADED", a.base_ckpt, "sec", round(time.time() - t0, 1), flush=True)
    ov = json.load(open(a.overrides))
    if a.online_config:
        ov["online"] = json.loads(a.online_config)
    apply_overrides(ck["config"], ov)
    ck["config"]["external_hybrid"]["backbone_stream_context"] = json.loads(a.stream_config)
    meta = ck.setdefault("meta", {})
    meta["stream_v2_promotion"] = {
        "base_checkpoint": a.base_ckpt,
        "advances": {
            "causal_full_byte_stream_alignment": {
                "enabled": True, "note": "length-T aligned causal logits predict first byte of every row from prior stream prefix (row0 uses bytelm start-token prior); strictly causal"},
            "joint_bit_head_calibration": {
                "source": a.overrides,
                "note": "per-view bit temperatures, fusion weights, router alpha/gamma/priors and extra-view temperatures tuned on train-calib only"},
            "stronger_causal_online_adaptation": {
                "config": ov.get("online"),
                "note": "AdaGrad adaptive last-layer fusion head + causal discounted Bayesian strategy mixture"},
        },
        "tested_not_promoted": {
            "canonical_full_stream_state_carry": {"train_calib": 1.0000085, "baseline": 0.9999939, "note": "within noise, slightly worse"},
            "notokenlm_full_8kb_stream": {"train_calib": 1.02287, "note": "degrades row2/3 beyond 4096-byte trained window"},
            "notokenlm_prefix_1536_2048": {"train_calib": [1.00002, 1.00241], "note": "1024 prefix remains best"},
            "bytelm_prefix_512_1024": {"train_calib": [1.00061, 1.00623], "note": "256 prefix with 128-byte local tail remains best"},
            "enhanced_retrieval_channels": {"train_calib_head_plain": 1.00184, "val_bpb": 0.9092, "note": "word-bigram and causal in-stream adaptive PPM channels implemented/tested; no fused improvement over focused head"},
            "bytelm_longer_continuation": {"raw_calib": "1.14923->1.14099", "general_raw_mean": "0.98373->0.96833", "fused_with_old_head": 0.99924, "fused_baseline_old_state": 0.99820, "note": "improved general but regressed fused stream-calib; gated out of promoted checkpoint"},
            "notokenlm_longer_continuation": {"raw_calib": "1.09364->1.08994", "general_raw_mean": "0.92365->0.93566", "note": "general guard failed; general-replay retrain 400 steps restored general but did not beat train-calib raw; kept neighbor-adapted embedded state"},
        },
        "protocol": "selection/tuning only on train_calib__0..3; official panels closed; previous checkpoints preserved unchanged",
        "expected_train_calib_bpb": 0.99819539,
    }
    if a.meta_extra:
        me = json.loads(a.meta_extra)
        meta["stream_v2_promotion"].update(me)
    outdir = Path(a.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / a.out_name
    tmp = out.with_name(out.name + ".tmp")
    print("SAVING", out, flush=True)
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
