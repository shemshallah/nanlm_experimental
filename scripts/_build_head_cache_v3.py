#!/usr/bin/env python3
"""Temporary: build clean train-only feature cache and new-state calib raw cache."""
from __future__ import annotations
import argparse, copy, json, math, shutil, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs, _fusion_experts_from_config
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_configured_torch
from binarylm.sscf_unified import CausalCorpusMemory, normalize_backbone_stream_context_config
import scripts.train_unified_joint_1h as JT

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_stream_v2_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
T = 2048
CAL_LO = 17_500_000
CAL_HI = 17_508_192


def load_state_into(model, path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    sd = st.get("state_dict", st.get("model_state_dict", st))
    sd = {str(k).replace("_orig_mod.", "").replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)


def apply_overrides(system, ov):
    if not ov:
        return
    cfg = system.external_config
    port = system.portable_static_config
    spec = _fusion_experts_from_config(cfg)
    if "canonical_temp" in ov:
        cfg["canonical"]["bit_temperature"] = float(ov["canonical_temp"])
    if "static_temp" in ov:
        port["bit_temperature"] = float(ov["static_temp"])
    temps = ov.get("temps") or {}
    if temps:
        for bb in cfg.get("backbones") or []:
            for v in bb.get("views", []) or []:
                if str(v.get("id")) in temps:
                    v["bit_temperature"] = float(temps[str(v.get("id"))])
    if "extra_temps" in ov:
        for v in cfg.get("extra_router_views") or []:
            if str(v.get("id")) in ov["extra_temps"]:
                v["bit_temperature"] = float(ov["extra_temps"][str(v.get("id"))])
        for v in getattr(system, "extra_router_views", []) or []:
            if str(v.get("id")) in ov["extra_temps"]:
                v["bit_temperature"] = float(ov["extra_temps"][str(v.get("id"))])
    for fe in cfg.get("fusion_experts") or []:
        fo = (ov.get("fusion") or {}).get(str(fe.get("name", "wb")))
        if fo:
            if "canonical_weight" in fo:
                fe["canonical_weight"] = float(fo["canonical_weight"])
            for eid, w in (fo.get("external_weights") or {}).items():
                fe["external_weights"][eid] = float(w)
    r = cfg.setdefault("router", {})
    ro = ov.get("router") or {}
    for k in ("alpha", "gamma"):
        if k in ro:
            r[k] = float(ro[k])
    if "priors" in ro:
        r["priors"] = [float(x) for x in ro["priors"]]
    if "online" in ov:
        cfg["online_adaptation"] = copy.deepcopy(ov["online"])
    if "stream" in ov:
        system.backbone_stream_context = normalize_backbone_stream_context_config(ov["stream"])


def get_views(cfg):
    nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    bytm_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
    extra_views = copy.deepcopy(cfg.get("extra_router_views") or [])
    return nt_views, bytm_views, extra_views


def bit_and_slots(system, head, seg_np, nt_views, bytm_views, extra_views, static_window, pack, align):
    seg_t = torch.from_numpy(seg_np.astype(np.int64)).cuda()
    B, T_ = seg_t.shape
    tgt = seg_t if align else seg_t[:, 1:]
    y_full = bytes_to_bits(seg_t)
    can_logits, nt_map, dual_all, extra_map = system.stream_backbone_logits(
        seg_t, nt_views, bytm_views, static_window, extra_views=extra_views)
    with torch.no_grad():
        canb = torch_logits_to_bit_logits(can_logits, tgt, float(head.temp("canonical")))
        ext_bits = {}
        for v in nt_views:
            vid = str(v["id"]); ext_bits[vid] = torch_logits_to_bit_logits(nt_map[vid], tgt, float(head.temp(vid)))
        for v in bytm_views:
            vid = str(v["id"]); w = int(v.get("local_window", static_window))
            ext_bits[vid] = torch_logits_to_bit_logits(dual_all[w], tgt, float(head.temp(vid)))
        static_bits = torch_logits_to_bit_logits(dual_all[int(static_window)], tgt, float(head.temp("static")))
        router_ext_bits = dict(ext_bits)
        for v in extra_views:
            vid = str(v["id"])
            router_ext_bits[vid] = torch_logits_to_bit_logits(extra_map[vid].to(seg_t.device), tgt, float(v.get("bit_temperature", 1.0)))
        fusion_bits, fusion_default, static_fusion_bits = head.fusion_from_bits(canb, ext_bits, static_bits)
        ctx_bits, ctx_meta, word_bits, word_meta = pack
        rd = None
        retr_names = [str(n) for n in system.external_config.get("router", {}).get("experts") or [] if str(n).startswith("corpus_memory")]
        if retr_names:
            if getattr(system.corpus_memory, "retrieval_v2", False):
                aidx = 0
            else:
                aidx = system.corpus_memory.alphas.index(1.0) if 1.0 in system.corpus_memory.alphas else 0
            sl = slice(None) if align else slice(1, None)
            if len(retr_names) == 1 and retr_names[0] == "corpus_memory":
                rd = torch.from_numpy(np.asarray(ctx_bits[aidx][:, sl, :], dtype=np.float32)).to(seg_t.device)
            else:
                rd = {nm: torch.from_numpy(np.asarray(ctx_bits[aidx][:, sl, :], dtype=np.float32)).to(seg_t.device) for nm in retr_names}
        z = head.router_expert_stack(static_bits, fusion_bits, fusion_default, static_fusion_bits,
                                     router_ext_bits, canb, retrieval_bits=rd)
        E = z.shape[1]
        z_bits_full = z if align else F.pad(z, (0, 0, 1, 0))
        z_stream = z_bits_full.permute(1, 0, 2, 3).reshape(1, E, B * T_ * 8)
        y_stream = y_full.reshape(1, B * T_ * 8)
        router_bits = bayes_router_configured_torch(
            z_stream, y_stream, head.alpha(), head.gamma(), head.router_priors,
            per_bit_positions=bool(system.external_config["router"].get("per_bit_positions", False))).reshape(B, T_, 8)
        slots = head.expert_slots_for_extension(static_bits, canb, ext_bits, fusion_bits)
        slots_full = slots if align else F.pad(slots, (0, 0, 1, 0))
    return {"router_bits": router_bits.half().cpu(), "slots_full": slots_full.half().cpu(),
            "z_experts": z_bits_full.half().cpu(), "y_bits": y_full.half().cpu(),
            "can_logits": can_logits.half().cpu(),
            "nt_logits": {k: v.half().cpu() for k, v in nt_map.items()},
            "dual_logits": {str(k): v.half().cpu() for k, v in dual_all.items()},
            "extra_logits": {k: v.half().cpu() for k, v in extra_map.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--bytm-state", default="")
    ap.add_argument("--nt-state", default="")
    ap.add_argument("--joint-overrides", default="")
    ap.add_argument("--stream-cfg", default='{"enabled":true,"full_byte_alignment":true}')
    ap.add_argument("--enhanced-retrieval", action="store_true")
    ap.add_argument("--retrieval-v2", action="store_true")
    ap.add_argument("--v2-cfg", default="")
    ap.add_argument("--extra-offsets", default="")
    ap.add_argument("--rag-topk", type=int, default=0)
    ap.add_argument("--rag-win", type=int, default=512)
    ap.add_argument("--rag-chunk", type=int, default=64)
    ap.add_argument("--rag-neg-word", type=float, default=4.0)
    ap.add_argument("--rag-group-rows", type=int, default=4)
    ap.add_argument("--n-groups", type=int, default=8)
    ap.add_argument("--val-groups", type=int, default=2)
    ap.add_argument("--seed", type=int, default=5551)
    ap.add_argument("--zeroed-corpus", default="/home/ubuntu/data/wiki_train_zeroed_head.raw")
    ap.add_argument("--out", default="/home/ubuntu/data/head_cache_v3.pt")
    ap.add_argument("--calib-out", default="/home/ubuntu/data/calib_raw_v3.pt")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(a.checkpoint, device="cuda", verbose=False, load_external=True)
    if a.bytm_state:
        load_state_into(system._backbones["bytelm"][1], a.bytm_state)
    if a.nt_state:
        load_state_into(system._backbones["notokenlm"][1], a.nt_state)
    ov = json.load(open(a.joint_overrides)) if a.joint_overrides else {}
    apply_overrides(system, ov)
    if "stream" not in ov:
        system.backbone_stream_context = normalize_backbone_stream_context_config(json.loads(a.stream_cfg))
    align = bool(system.backbone_stream_context.get("full_byte_alignment", False))
    cfg = system.external_config
    nt_views, bytm_views, extra_views = get_views(cfg)
    static_window = int(system.portable_static_config.get("local_window", 64))
    head = JointBitHead(system.external_config, system.portable_static_config).cuda().eval()
    raw = np.memmap(WIKI, mode="r", dtype=np.uint8)
    max_start = len(raw) - 2_000_000 - 8192
    rng = np.random.default_rng(a.seed)
    cand = np.arange(0, max_start, 8192, dtype=np.int64)
    cand = cand[~((cand < CAL_HI) & (cand + 8192 > CAL_LO))]
    sel = np.sort(rng.choice(len(cand), size=a.n_groups, replace=False))
    offsets = [int(cand[int(i)]) for i in sel]
    if a.extra_offsets:
        nears = [int(x) for x in json.load(open(a.extra_offsets))]
        offsets = nears + offsets
        a.n_groups = len(offsets) // 4
    queries_np = np.concatenate([
        np.stack([np.asarray(raw[off + j * T:off + (j + 1) * T], dtype=np.uint8).copy() for j in range(4)], 0)
        for off in offsets], 0)
    zpath = Path(a.zeroed_corpus)
    if not zpath.exists():
        print("BUILD_ZEROED_CORPUS", zpath, flush=True)
        shutil.copyfile(WIKI, zpath)
    with open(zpath, "r+b") as f:
        f.seek(CAL_LO); f.write(b"\x00" * (CAL_HI - CAL_LO))
        for off in offsets:
            f.seek(off); f.write(b"\x00" * 8192)
        f.flush()
    old = system.corpus_memory
    cm_kwargs = dict(orders=old.orders, alphas=old.alphas, word_K=old.word_K, word_betas=old.word_betas,
                     exclude_span=(0, 0), holdout_bytes=2_000_000, cache_dir=None,
                     extra_corpus_paths=None, long_orders=old.long_orders, long_alpha=old.long_alpha,
                     word_bigram_betas=None, adaptive_orders=None, adaptive_alphas=None)
    if a.enhanced_retrieval:
        cm_kwargs["word_bigram_betas"] = (0.001, 0.02, 0.1)
        cm_kwargs["adaptive_orders"] = (1, 2, 3, 4, 6, 8, 12, 16)
        cm_kwargs["adaptive_alphas"] = (0.5, 1.0, 2.0)
    if a.retrieval_v2:
        cm_kwargs["retrieval_v2"] = True
        if a.v2_cfg:
            v2o = json.loads(a.v2_cfg)
            for k in ("v2_orders", "v2_ctx_alphas", "v2_word_models", "word_K"):
                if k in v2o:
                    cm_kwargs[k] = tuple(v2o[k]) if isinstance(v2o[k], list) else v2o[k]
    if a.rag_topk > 0:
        cm_kwargs["rag_channels"] = 3
        cm_kwargs["rag_chunk"] = a.rag_chunk
        cm_kwargs["rag_win"] = a.rag_win
        cm_kwargs["rag_topk"] = a.rag_topk
        cm_kwargs["rag_neg_word"] = a.rag_neg_word
        cm_kwargs["rag_group_rows"] = a.rag_group_rows
    cm = CausalCorpusMemory(str(zpath), **cm_kwargs)
    system.corpus_memory = cm
    calib_np = np.stack([np.asarray(raw[CAL_LO + j * T:CAL_LO + (j + 1) * T], dtype=np.uint8).copy() for j in range(4)])
    Nq = queries_np.shape[0]
    combined = np.concatenate([queries_np, calib_np], 0)
    print("PACK_SCAN_START enhanced", a.enhanced_retrieval, "rows", combined.shape, flush=True)
    t1 = time.monotonic()
    pack_comb = cm.scan(combined, use_cache=False)
    print("PACK_SCAN_DONE sec", round(time.monotonic() - t1, 1),
          "ctx_ch", pack_comb[0].shape[0], "word_ch", pack_comb[2].shape[0], flush=True)
    def split_pack(pk, sl):
        return (pk[0][:, sl], pk[1][sl], pk[2][:, sl], pk[3][sl])
    pack_q = split_pack(pack_comb, slice(0, Nq))
    pack_c = split_pack(pack_comb, slice(Nq, Nq + 4))
    router_rows, slots_rows, z_rows, y_rows = [], [], [], []
    for g in range(a.n_groups):
        idxs = list(range(g * 4, (g + 1) * 4))
        seg_np = queries_np[idxs]
        pack_g = split_pack(pack_comb, idxs)
        r = bit_and_slots(system, head, seg_np, nt_views, bytm_views, extra_views, static_window, pack_g, align)
        router_rows.append(r["router_bits"]); slots_rows.append(r["slots_full"])
        z_rows.append(r["z_experts"]); y_rows.append(r["y_bits"])
        print("GROUP", g, "offset", offsets[g], "sec", round(time.monotonic() - t1, 1), flush=True)
    out = {
        "router_bits": torch.cat(router_rows, 0),
        "slots_full": torch.cat(slots_rows, 0),
        "z_experts": torch.cat(z_rows, 0),
        "y_bits": torch.cat(y_rows, 0),
        "ctx_bits": torch.from_numpy(np.asarray(pack_q[0], dtype=np.float16)),
        "ctx_meta": torch.from_numpy(np.asarray(pack_q[1], dtype=np.int32)),
        "word_bits": torch.from_numpy(np.asarray(pack_q[2], dtype=np.float16)),
        "word_meta": torch.from_numpy(np.asarray(pack_q[3], dtype=np.int32)),
        "n_groups": a.n_groups, "val_groups": a.val_groups, "group_offsets": offsets,
        "stream_cfg": dict(system.backbone_stream_context),
        "retrieval_enhanced": bool(a.enhanced_retrieval),
        "retrieval_v2": bool(a.retrieval_v2),
        "retrieval_rag": bool(a.rag_topk > 0),
        "joint_overrides": ov,
        "bytm_state": a.bytm_state, "nt_state": a.nt_state,
    }
    torch.save(out, a.out)
    print("SAVED_CACHE", a.out, "size_MB", round(Path(a.out).stat().st_size / 1e6, 1),
          "sec", round(time.monotonic() - t0, 1), flush=True)
    if a.calib_out:
        seg_np = calib_np
        if a.retrieval_v2:
            cm_orig = CausalCorpusMemory(WIKI, **{**cm_kwargs, "exclude_span": (CAL_LO, CAL_HI), "holdout_bytes": 2_000_000})
            system.corpus_memory = cm_orig
            pack_c = cm_orig.scan(seg_np, use_cache=False)
            cm = cm_orig
        rc = bit_and_slots(system, head, seg_np, nt_views, bytm_views, extra_views, static_window, pack_c, align)
        cout = {
            "stream_cfg": dict(system.backbone_stream_context), "static_window": static_window,
            "seg_np": torch.from_numpy(seg_np),
            "can_logits": rc["can_logits"], "nt_logits": rc["nt_logits"],
            "dual_logits": rc["dual_logits"], "extra_logits": rc["extra_logits"],
            "ctx_bits": torch.from_numpy(np.asarray(pack_c[0], dtype=np.float16)),
            "ctx_meta": torch.from_numpy(np.asarray(pack_c[1], dtype=np.int32)),
            "word_bits": torch.from_numpy(np.asarray(pack_c[2], dtype=np.float16)),
            "word_meta": torch.from_numpy(np.asarray(pack_c[3], dtype=np.int32)),
            "router_bits": rc["router_bits"], "slots_full": rc["slots_full"],
            "retrieval_enhanced": bool(a.enhanced_retrieval),
            "retrieval_v2": bool(a.retrieval_v2),
            "retrieval_rag": bool(a.rag_topk > 0),
            "joint_overrides": ov,
        }
        torch.save(cout, a.calib_out)
        print("SAVED_CALIB", a.calib_out, "size_MB", round(Path(a.calib_out).stat().st_size / 1e6, 1), flush=True)


if __name__ == "__main__":
    main()
