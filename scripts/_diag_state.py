#!/usr/bin/env python3
"""Diagnostics for current best unified checkpoint on train_calib__0..3."""
from __future__ import annotations
import json, os, time, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from binarylm.sscf_external_unified import (
    SSCFUnifiedExternalByteSystem, external_view_specs, _fusion_experts_from_config)
from binarylm.sscf_joint_diff import (
    JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch)
import scripts.train_unified_joint_1h as JT

LN2 = math.log(2.0)
DEV = torch.device("cuda")
CKPT = os.environ.get("CKPT", "/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt")
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
CAL_LO = 17_500_000
B, T = 4, 2048


def bpb(z, y):
    return float(F.binary_cross_entropy_with_logits(z.float(), y.float()).item() / LN2 * 8.0)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    raw = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg_full = raw["config"]
    ext = cfg_full["external_hybrid"]
    print("CONFIG_KEYS", sorted(cfg_full.keys()), flush=True)
    print("META", json.dumps(raw.get("meta", {}), default=str)[:2000], flush=True)
    print("ROUTER", json.dumps(ext.get("router")), flush=True)
    print("FUSION", json.dumps(ext.get("fusion_experts")), flush=True)
    print("STATIC_FUSION", json.dumps(ext.get("static_fusion_experts")), flush=True)
    print("EXTRA_VIEWS", json.dumps(ext.get("extra_router_views")), flush=True)
    print("CM", json.dumps(ext.get("corpus_memory")), flush=True)
    print("ONLINE", json.dumps(ext.get("online_adaptation")), flush=True)
    print("CACHED_HEAD", json.dumps(ext.get("cached_fusion_head")), flush=True)
    print("STREAM_CARRY", ext.get("stream_state_carry"), flush=True)
    print("EXT_KEYS", sorted((ext.get("extensions") or {}).keys()), flush=True)
    print("PORTABLE_STATIC", json.dumps({k: v for k, v in (cfg_full.get("portable_static") or {}).items() if k != "model_config"}), flush=True)
    se = raw.get("weights", {}).get("self_extension") or {}
    print("SELF_EXT_CFG", json.dumps(se.get("config")), flush=True)
    sdse = se.get("state_dict") or {}
    if "self_gate" in sdse:
        print("SELF_GATE_WEIGHT", float(torch.tensor(sdse["self_gate"]).float().item()), flush=True)

    mm = np.memmap(WIKI, mode="r", dtype=np.uint8)
    segs = np.stack([np.asarray(mm[CAL_LO + j * T: CAL_LO + (j + 1) * T], dtype=np.uint8).copy() for j in range(B)])
    Path("/home/ubuntu/data/diag_calib.txt").write_bytes(b"\n".join(segs[j].tobytes() for j in range(B)))
    print("CALIB_TEXTS", flush=True)
    for j in range(B):
        txt = bytes(segs[j]).decode("utf-8", errors="replace")
        print(f"--- seg{j} ---\n{txt[:700]!r}\n...\n{txt[-300:]!r}", flush=True)

    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(CKPT, device="cuda", verbose=True, load_external=True)
    head = JointBitHead(system.external_config, system.portable_static_config).cuda().eval()
    cfg = system.external_config
    nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    bytm_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
    static_window = int(system.portable_static_config.get("local_window", 64))
    ext_keys = sorted([str(v["id"]) for v in external_view_specs(cfg)])
    fusion_keys = sorted([str(fe.get("name", "wb")) for fe in _fusion_experts_from_config(cfg)])
    n_slots = 2 + len(ext_keys) + len(fusion_keys)
    print("N_SLOTS", n_slots, "EXT_KEYS", ext_keys, "FUSION_KEYS", fusion_keys,
          "NT_VIEWS", [v["id"] for v in nt_views], "BYTM_VIEWS", bytm_views, flush=True)
    calib_seg = torch.from_numpy(segs.astype(np.int64)).cuda()
    ext_graph = JT.ExtEvalStatefulGraph(system.self_extension, batch=4, n_experts=n_slots, chunk=256)
    ev = JT.evaluate_unified(system, head, ext_graph, calib_seg, nt_views, bytm_views, static_window, n_slots)
    print("CURRENT_EVAL", json.dumps(ev), flush=True)
    print("LOAD_AND_EVAL_SEC", round(time.monotonic() - t0, 2), flush=True)

    # cached backbone logits (arch1 cache may exist)
    cache_path = "/home/ubuntu/data/calib_arch1_logits.pt"
    seg_t = calib_seg
    tgt = seg_t[:, 1:]
    yb = bytes_to_bits(tgt)
    y_full = bytes_to_bits(seg_t)
    logits = {}
    if os.path.exists(cache_path):
        try:
            logits = {k: v.float().cuda() for k, v in torch.load(cache_path, map_location="cpu").items()}
            print("LOADED_LOGIT_CACHE", sorted(logits.keys()), flush=True)
        except Exception as e:
            print("CACHE_FAIL", repr(e), flush=True)
    nt_model = system._backbones["notokenlm"][1]
    by_model = system._backbones["bytelm"][1]
    if "canonical" not in logits:
        logits["canonical"] = JT.canonical_logits(system, seg_t)
    for v in nt_views:
        vid = str(v["id"])
        if vid not in logits:
            logits[vid] = JT.nt_logits(nt_model, v, seg_t)
    if "bytelm56" not in logits or "bytelm64" not in logits:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dual = JT.bytm_dual_view_logits(by_model, seg_t, [56, 64])
        logits.setdefault("bytelm56", dual[56][:, 1:].float())
        logits.setdefault("bytelm64", dual[64][:, 1:].float())
    for k in sorted(logits):
        if logits[k].shape[0] == B and logits[k].shape[1] == T - 1:
            print("EXPERT_BYTE_BPB", k, round(float(F.cross_entropy(logits[k].reshape(-1, 256), tgt.reshape(-1)).item() / LN2), 6), flush=True)
    print("TEMPS", {k: round(float(head.temp(k).detach().cpu()), 5) for k in head.temps.keys()}, flush=True)

    # retrieval scan diagnostics
    cm = system.corpus_memory
    if cm is not None:
        t1 = time.monotonic()
        pack = cm.scan(segs)
        print("RETRIEVAL_SCAN_SEC", round(time.monotonic() - t1, 2),
              "orders", cm.orders, "alphas", cm.alphas, "word_K", cm.word_K, "word_betas", cm.word_betas,
              "long_orders", cm.long_orders, "word_bigram_betas", cm.word_bigram_betas, flush=True)
        ctx_bits, ctx_meta, word_bits, word_meta = pack
        ctx_bits = torch.from_numpy(np.asarray(ctx_bits, dtype=np.float32)).cuda()
        word_bits = torch.from_numpy(np.asarray(word_bits, dtype=np.float32)).cuda()
        for i, al in enumerate(cm.alphas):
            z = ctx_bits[i][:, 1:, :]
            print("CTX_BPB", "alpha", al, round(bpb(z, yb), 6), "per_seg", [round(bpb(z[j], yb[j]), 5) for j in range(B)], flush=True)
        for i, be in enumerate(cm.word_betas):
            z = word_bits[i][:, 1:, :]
            print("WORD_BPB", "beta", be, round(bpb(z, yb), 6), "per_seg", [round(bpb(z[j], yb[j]), 5) for j in range(B)], flush=True)
        orders = (ctx_meta[:, 1:] >> 24) & 0xFF
        counts = ctx_meta[:, 1:] & 0xFFFFFF
        print("CTX_COVERAGE", float((counts > 0).mean()), "order_hist", [int((orders == o).sum()) for o in sorted(set(orders.flatten().tolist()))], flush=True)
        print("CTX_COUNT_MEAN_LOG", float(np.log1p(counts[counts > 0]).mean()) if (counts > 0).any() else 0.0, flush=True)
        wl = (word_meta[:, 1:] >> 24) & 0xFF
        wc = word_meta[:, 1:] & 0xFFFFFF
        print("WORD_COVERAGE", float((wc > 0).mean()), "wlen_hist", [int((wl == o).sum()) for o in sorted(set(wl.flatten().tolist()))], flush=True)

    # router / fusion expert stack diagnostics (manual using cached logits)
    try:
        with torch.no_grad():
            canb = torch_logits_to_bit_logits(logits["canonical"], tgt, float(head.temp("canonical")))
            ext_bits = {}
            for v in nt_views:
                vid = str(v["id"])
                ext_bits[vid] = torch_logits_to_bit_logits(logits[vid], tgt, float(head.temp(vid)))
            for v in bytm_views:
                vid = str(v["id"])
                w = int(v.get("local_window", static_window))
                key = "bytelm56" if w == 56 else "bytelm64"
                ext_bits[vid] = torch_logits_to_bit_logits(logits[key], tgt, float(head.temp(vid)))
            static_bits = torch_logits_to_bit_logits(logits["bytelm64"], tgt, float(head.temp("static")))
            fusion_bits, fd, sfb = head.fusion_from_bits(canb, ext_bits, static_bits)
            print("EXPERT_BIT_BPB", {
                "canonical": round(bpb(canb, yb), 6),
                "static": round(bpb(static_bits, yb), 6),
                **{k: round(bpb(v, yb), 6) for k, v in ext_bits.items()},
                **{k: round(bpb(v, yb), 6) for k, v in fusion_bits.items()},
                **{f"sf::{k}": round(bpb(v, yb), 6) for k, v in sfb.items()},
            }, flush=True)
            print("ORACLE_MIN_BIT", round(float(F.binary_cross_entropy_with_logits(
                torch.stack([canb, static_bits] + list(ext_bits.values()) + list(fusion_bits.values()), 0),
                yb.unsqueeze(0).expand(2 + len(ext_bits) + len(fusion_bits), B, T - 1, 8), reduction="none").amin(0).mean().item() / LN2 * 8.0), 6), flush=True)
    except Exception as e:
        print("STACK_DIAG_ERR", repr(e), flush=True)
    print("DONE_SEC", round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    main()
