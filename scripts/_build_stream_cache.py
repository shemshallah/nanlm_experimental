#!/usr/bin/env python3
"""Build train-only stream feature cache for cached fusion head retraining."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from binarylm.sscf_external_unified import (
    SSCFUnifiedExternalByteSystem, external_view_specs, _fusion_experts_from_config)
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits
from binarylm.sscf_unified import CausalCorpusMemory
import scripts.train_unified_joint_1h as JT

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
T = 2048


def load_state_into(model, path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    sd = st.get("state_dict", st.get("model_state_dict", st))
    sd = {str(k).replace("_orig_mod.", "").replace("module.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-groups", type=int, default=24)
    ap.add_argument("--val-groups", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5551)
    ap.add_argument("--out", default="/home/ubuntu/data/v2_stream_cache.pt")
    ap.add_argument("--bytm-state", default="/home/ubuntu/data/ft_pilot_bytm_nb2/bytelm_best.pt")
    ap.add_argument("--nt-state", default="/home/ubuntu/data/ft_pilot_nt_multitheta/notokenlm_best.pt")
    ap.add_argument("--v2-config", default="")
    ap.add_argument("--stream-cfg", default='{"enabled": true, "canonical": 1024, "notokenlm": 1024, "bytelm": 256, "bytelm_local": 128}')
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--zeroed-corpus", default="/home/ubuntu/data/wiki_train_zeroed_head.raw")
    ap.add_argument("--sample-train-all", action="store_true", default=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(CKPT, device="cuda", verbose=False, load_external=True)
    if a.bytm_state:
        load_state_into(system._backbones["bytelm"][1], a.bytm_state)
    if a.nt_state:
        load_state_into(system._backbones["notokenlm"][1], a.nt_state)
    from binarylm.sscf_unified import normalize_backbone_stream_context_config
    system.backbone_stream_context = normalize_backbone_stream_context_config(json.loads(a.stream_cfg))
    old = system.corpus_memory
    v2cfg = json.loads(a.v2_config) if a.v2_config else {}
    cfg = system.external_config
    nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    bytm_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
    static_window = int(system.portable_static_config.get("local_window", 64))
    extra_views = getattr(system, "extra_router_views", None) or []
    head = JointBitHead(system.external_config, system.portable_static_config).cuda().eval()

    raw = np.memmap(WIKI, mode="r", dtype=np.uint8)
    max_start = len(raw) - 2_000_000 - 8192
    rng = np.random.default_rng(a.seed)
    cand = np.arange(0, max_start, 8192, dtype=np.int64)
    cand = cand[~((cand < 17_508_192) & (cand + 8192 > 17_500_000))]
    sel = np.sort(rng.choice(len(cand), size=a.n_groups, replace=False))
    offsets = [int(cand[int(i)]) for i in sel]
    groups_np = []
    for off in offsets:
        segs = np.stack([np.asarray(raw[off + j * T:off + (j + 1) * T], dtype=np.uint8).copy() for j in range(4)])
        groups_np.append(segs)
    from pathlib import Path
    import shutil
    zpath = Path(a.zeroed_corpus)
    if not zpath.exists():
        print("BUILD_ZEROED_CORPUS", zpath, flush=True)
        shutil.copyfile(WIKI, zpath)
        with open(zpath, "r+b") as f:
            f.seek(17_500_000); f.write(b"\x00" * 8192)
            for off in offsets:
                f.seek(off); f.write(b"\x00" * 8192)
            f.flush()
    cm = CausalCorpusMemory(
        str(zpath), orders=old.orders, alphas=old.alphas, word_K=old.word_K,
        word_betas=old.word_betas, exclude_span=(0, 0), holdout_bytes=2_000_000,
        cache_dir=None,
        extra_corpus_paths=None, long_orders=old.long_orders,
        long_alpha=old.long_alpha, word_bigram_betas=old.word_bigram_betas,
        v2_orders=v2cfg.get("v2_orders", old.v2_orders),
        v2_ctx_alphas=v2cfg.get("v2_ctx_alphas", old.v2_ctx_alphas),
        v2_word_models=v2cfg.get("v2_word_models", old.v2_word_models),
        retrieval_v2=True)
    system.corpus_memory = cm
    queries = np.stack([g for grp in groups_np for g in grp], 0)
    print("GROUPS", a.n_groups, "queries", queries.shape, "off_minmax", min(offsets), max(offsets), flush=True)
    t1 = time.monotonic()
    pack = cm.scan_v2(queries, use_cache=not a.no_cache)
    print("SCAN_DONE sec", round(time.monotonic() - t1, 1), flush=True)
    ctx_bits_np, ctx_meta_np, word_bits_np, word_meta_np = pack
    cm_experts = cfg.get("router", {}).get("experts") or []
    retr_names = [str(n) for n in cm_experts if str(n).startswith("corpus_memory")]

    def fetch_retr_bits(name, idxs):
        if name == "corpus_memory":
            return ctx_bits_np[0][idxs]
        if name.startswith("corpus_memory_v2_ctx"):
            k = int(name.rsplit("ctx", 1)[-1]); return ctx_bits_np[k][idxs]
        if name.startswith("corpus_memory_v2_word"):
            k = int(name.rsplit("word", 1)[-1]); return word_bits_np[k][idxs]
        return cm.router_expert_bits(queries[idxs], name)

    router_rows, slots_rows, y_rows = [], [], []
    for g in range(a.n_groups):
        idxs = list(range(g * 4, (g + 1) * 4))
        seg_np = queries[idxs]
        seg_t = torch.from_numpy(seg_np.astype(np.int64)).cuda()
        B = 4
        tgt = seg_t[:, 1:]
        y_full = bytes_to_bits(seg_t)
        can_logits, nt_lg_map, dual_all, extra_lgs = system.stream_backbone_logits(
            seg_t, nt_views, bytm_views, static_window, extra_views=extra_views)
        with torch.no_grad():
            canb = torch_logits_to_bit_logits(can_logits, tgt, float(head.temp("canonical")))
            ext_bits = {}
            for v in nt_views:
                vid = str(v["id"])
                ext_bits[vid] = torch_logits_to_bit_logits(nt_lg_map[vid], tgt, float(head.temp(vid)))
            for v in bytm_views:
                vid = str(v["id"])
                w = int(v.get("local_window", static_window))
                ext_bits[vid] = torch_logits_to_bit_logits(dual_all[w], tgt, float(head.temp(vid)))
            static_bits = torch_logits_to_bit_logits(dual_all[int(static_window)], tgt, float(head.temp("static")))
            router_ext_bits = dict(ext_bits)
            for v in extra_views:
                vid = str(v["id"])
                lg = extra_lgs.get(vid)
                if lg is None:
                    lg = torch.zeros((B, T - 1, 256), dtype=torch.float32, device=seg_t.device)
                router_ext_bits[vid] = torch_logits_to_bit_logits(lg.to(seg_t.device), tgt, float(v.get("bit_temperature", 1.0)))
            fusion_bits, fusion_default, static_fusion_bits = head.fusion_from_bits(canb, ext_bits, static_bits)
            retrieval_arg = None
            if retr_names:
                if len(retr_names) == 1:
                    arr = fetch_retr_bits(retr_names[0], idxs)
                    retrieval_arg = torch.from_numpy(np.asarray(arr[:, 1:, :], dtype=np.float32)).to(seg_t.device)
                else:
                    rd = {}
                    for nm in retr_names:
                        arr = fetch_retr_bits(nm, idxs)
                        rd[nm] = torch.from_numpy(np.asarray(arr[:, 1:, :], dtype=np.float32)).to(seg_t.device)
                    retrieval_arg = rd
            z = head.router_expert_stack(static_bits, fusion_bits, fusion_default,
                                         static_fusion_bits, router_ext_bits, canb,
                                         retrieval_bits=retrieval_arg)
            E = z.shape[1]
            z_bits_full = F.pad(z, (0, 0, 1, 0))
            if bool(getattr(system, "stream_state_carry", False)):
                z_stream = z_bits_full.permute(1, 0, 2, 3).reshape(1, E, B * T, 8)
                y_stream = y_full.reshape(1, B * T, 8)
                seg_stream = seg_t.reshape(1, B * T)
                router_bits = JT._route_expert_bits_torch(system, head, z_stream, y_stream, seg_stream).reshape(B, T, 8)
            else:
                router_bits = JT._route_expert_bits_torch(system, head, z_bits_full, y_full, seg_t).reshape(B, T, 8)
            slots = head.expert_slots_for_extension(static_bits, canb, ext_bits, fusion_bits)
            slots_full = F.pad(slots, (0, 0, 1, 0))
            router_rows.append(router_bits.half().cpu())
            slots_rows.append(slots_full.half().cpu())
            y_rows.append(y_full.half().cpu())
        if g % 4 == 0 or g == a.n_groups - 1:
            print("GROUP", g, "sec", round(time.monotonic() - t1, 1), flush=True)
    out = {
        "router_bits": torch.cat(router_rows, 0),
        "slots_full": torch.cat(slots_rows, 0),
        "y_bits": torch.cat(y_rows, 0),
        "ctx_bits": torch.from_numpy(np.asarray(ctx_bits_np, dtype=np.float16)),
        "ctx_meta": torch.from_numpy(np.asarray(ctx_meta_np, dtype=np.int32)),
        "word_bits": torch.from_numpy(np.asarray(word_bits_np, dtype=np.float16)),
        "word_meta": torch.from_numpy(np.asarray(word_meta_np, dtype=np.int32)),
        "n_groups": a.n_groups, "val_groups": a.val_groups,
        "group_offsets": offsets,
        "meta": {"bytm_state": a.bytm_state, "nt_state": a.nt_state,
                 "stream_cfg": json.loads(a.stream_cfg), "v2": v2cfg},
    }
    torch.save(out, a.out)
    print("SAVED", a.out, {k: (tuple(v.shape) if torch.is_tensor(v) else v) for k, v in out.items() if k != "meta"},
          "sec", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
