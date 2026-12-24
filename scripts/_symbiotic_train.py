#!/usr/bin/env python3
"""Unified symbiotic joint trainer: one pipeline, one final BPB, all layers jointly.

No transformer / no isolated backbone training. Every step runs the unified
causal stream path through canonical hash-context/GRU/delta, active NoTokenLM
view, active bytelm window, causal retrieval features, JointBitHead fusion/router
and cached fusion head, and backprops the single final unified BPB loss into all
layers jointly.
"""
from __future__ import annotations
import argparse, copy, json, math, os, shutil, time
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F

from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_configured_torch
from binarylm.sscf_unified import CausalCorpusMemory, CausalRetrievalFusionHead
from binarylm.notokenlm_gen55_native import NoTokenGen55ForCausalLM
import scripts.train_unified_joint_1h as JT

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_stream_v2_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
GEN_DIR = "/home/ubuntu/data/general_train"
CAL_LO, CAL_HI = 17_500_000, 17_508_192
T = 2048
B = 4
HOLDOUT = 2_000_000


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_bytm_window(model, window):
    model.byte_decoder.window = int(window)
    for blk in model.byte_decoder.blocks:
        if hasattr(blk, "attn"):
            blk.attn.window = int(window)


def nt_stream_active_logits(nt_model, view, seg_np, P_nt=1024, use_ckpt=True):
    """Differentiable full-byte aligned causal stream logits for one active NT view."""
    JT.set_nt_view(nt_model, view)
    Bn, Tn = seg_np.shape
    flat = np.ascontiguousarray(seg_np.reshape(-1))
    out_rows = [None] * Bn
    groups = {}
    for j in range(Bn):
        P = min(int(P_nt), j * Tn)
        groups.setdefault(P, []).append(j)
    for P, rows in groups.items():
        seqs = []
        for j in rows:
            row = seg_np[j]
            if P > 0:
                pref = flat[j * Tn - P:j * Tn]
                seqs.append(np.concatenate([pref, row]))
            else:
                seqs.append(row)
        seq_t = torch.from_numpy(np.stack(seqs, 0).astype(np.int64)).cuda()
        x_prev = seq_t[:, :-1]
        if use_ckpt:
            def _f(inp):
                return nt_model(input_ids=inp).logits.float()
            out = torch.utils.checkpoint.checkpoint(_f, x_prev, use_reentrant=False)
        else:
            out = nt_model(input_ids=x_prev).logits.float()
        if P > 0:
            sl = out[:, P - 1:P + Tn - 1, :]
        else:
            zero = torch.zeros((len(rows), 1, 256), device=out.device, dtype=out.dtype)
            sl = torch.cat([zero, out[:, :Tn - 1, :]], dim=1)
        for k, j in enumerate(rows):
            out_rows[j] = sl[k:k + 1]
    return torch.cat(out_rows, 0)


def bytm_stream_active_logits(by_model, seg_np, window, P_bt=256, L_bt=128):
    """Differentiable full-byte aligned causal stream logits for one bytelm window."""
    set_bytm_window(by_model, window)
    p = int(by_model.pool_factor)
    Bn, Tn = seg_np.shape
    flat = np.ascontiguousarray(seg_np.reshape(-1))
    out_rows = [None] * Bn
    groups = {}
    for j in range(Bn):
        P = min(int(P_bt), j * Tn)
        groups.setdefault(P, []).append(j)
    dec = by_model.byte_decoder
    for P, rows in groups.items():
        seqs = []
        for j in rows:
            row = seg_np[j]
            if P > 0:
                pref = flat[j * Tn - P:j * Tn]
                seqs.append(np.concatenate([pref, row]))
            else:
                seqs.append(row)
        seq_t = torch.from_numpy(np.stack(seqs, 0).astype(np.int64)).cuda()
        bsz, length = seq_t.shape
        past = (length // p) * p
        emb = by_model.encode_patches(seq_t[:, :past])
        h_seq = by_model.patch_transformer(emb)
        extra = 1 if length > past else 0
        cond_p = torch.zeros(bsz, past // p + extra, by_model.d_model, device=seq_t.device, dtype=h_seq.dtype)
        if extra:
            if h_seq.shape[1] > 0:
                cond_p[:, 1:1 + h_seq.shape[1], :] = h_seq
        elif cond_p.shape[1] > 1 and h_seq.shape[1] > 0:
            cond_p[:, 1:1 + h_seq.shape[1], :] = h_seq[:, :-1, :]
        cond_bytes = cond_p.repeat_interleave(p, dim=1)[:, :length]
        L = min(int(L_bt), int(P))
        if P <= 0:
            out = dec.decode(cond_bytes, seq_t)  # [k,T,256] start-token prior at pos0
            aligned = out[:, :Tn, :].float()
        elif L <= 0:
            out = dec.decode(cond_bytes, seq_t)
            aligned = out[:, P:P + Tn, :].float()
        else:
            dec_seq = seq_t[:, P - L:]
            dec_cond = cond_bytes[:, P - L:]
            old_pe = dec.pos.pe
            old_fwd = dec.pos.forward
            dloc = old_pe.shape[2]
            pos = torch.arange(-L, Tn, dtype=torch.float32, device=seq_t.device).unsqueeze(1)
            div = torch.exp(torch.arange(0, dloc, 2, dtype=torch.float32, device=seq_t.device) *
                            (-math.log(10000.0) / dloc))
            pe_new = torch.zeros(L + Tn, dloc, device=seq_t.device)
            pe_new[:, 0::2] = torch.sin(pos * div)
            pe_new[:, 1::2] = torch.cos(pos * div)
            dec.pos.pe = pe_new[None]
            dec.pos.forward = lambda x, start_pos=0, _p=dec.pos: x + _p.pe[:, start_pos:start_pos + x.size(1)]
            try:
                out = dec.decode(dec_cond, dec_seq.contiguous())
            finally:
                dec.pos.pe = old_pe
                dec.pos.forward = old_fwd
            aligned = out[:, L:L + Tn, :].float()
        for k, j in enumerate(rows):
            out_rows[j] = aligned[k:k + 1]
    return torch.cat(out_rows, 0)


def canonical_stream_logits(system, seg):
    """Differentiable full-byte aligned causal stream logits for canonical."""
    Bn, Tn = seg.shape
    flat = seg.reshape(-1)
    x_prev = flat[:-1].unsqueeze(0)  # [1, B*T-1]
    bl, hf, _ = system.base.forward_hidden(x_prev, detach_state=True)
    hf32 = hf.float()
    with torch.amp.autocast("cuda", enabled=False):
        lg = bl.float() + system.wiki_shared(hf32)[0] + system.wiki_delta(hf32)[0]  # [1, B*T-1, 256]
    rows = [torch.cat([torch.zeros((1, 1, 256), device=lg.device, dtype=lg.dtype), lg[:, 0:Tn - 1, :]], dim=1)]
    for j in range(1, Bn):
        rows.append(lg[:, j * Tn - 1:j * Tn + Tn - 1, :])
    return torch.cat(rows, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--out-dir", default="/home/ubuntu/data/symbiotic_joint")
    ap.add_argument("--pool-groups", type=int, default=24)
    ap.add_argument("--wiki-groups", type=int, default=16)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lr-canonical", type=float, default=2e-6)
    ap.add_argument("--lr-nt", type=float, default=1e-6)
    ap.add_argument("--lr-bytelm", type=float, default=1e-6)
    ap.add_argument("--lr-head", type=float, default=2e-5)
    ap.add_argument("--lr-cached", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=9401)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--nt-no-ckpt", action="store_true")
    ap.add_argument("--zeroed-corpus", default="/home/ubuntu/data/wiki_zeroed_symbiotic.raw")
    ap.add_argument("--skip-init-eval", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    raw_ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    system = SSCFUnifiedExternalByteSystem(raw_ck, device="cuda", verbose=True, load_external=True)
    cfg = system.external_config
    portable = dict(system.portable_static_config or {})
    head = JointBitHead(cfg, portable).cuda().train()
    cfh = system.cached_fusion_head
    if cfh is None:
        raise RuntimeError("checkpoint lacks cached fusion head")
    cfh.train()
    for p in cfh.parameters():
        p.requires_grad_(True)

    nt_model = system._backbones["notokenlm"][1]
    by_model = system._backbones["bytelm"][1]
    nts = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    bytms = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
    extra_views = getattr(system, "extra_router_views", None) or []
    static_window = int(portable.get("local_window", 64))
    windows = sorted(set([int(v.get("local_window", static_window)) for v in bytms] + [int(static_window)]))

    # Trainable layers (self-extension gate stays 0; not part of final score path)
    for mod in (system.base, system.wiki_shared, system.wiki_delta, nt_model, by_model, head, cfh):
        mod.train()
        for p in mod.parameters():
            p.requires_grad_(True)
    for p in nt_model.patcher.parameters():
        p.requires_grad_(False); p.grad = None
    try:
        by_model.gradient_checkpointing = True
    except Exception:
        pass
    print("SYMBIOTIC_SETUP", json.dumps({
        "params_canonical": sum(p.numel() for p in list(system.base.parameters()) + list(system.wiki_shared.parameters()) + list(system.wiki_delta.parameters())),
        "params_nt": sum(p.numel() for p in nt_model.parameters() if p.requires_grad),
        "params_bytelm": sum(p.numel() for p in by_model.parameters() if p.requires_grad),
        "params_jointbithead": sum(p.numel() for p in head.parameters()),
        "params_cached_head": sum(p.numel() for p in cfh.parameters()),
        "nt_views": [v["id"] for v in nts],
        "windows": windows,
        "stream_ctx": getattr(system, "backbone_stream_context", {}),
    }), flush=True)

    # ---------------- build train-only pool + causal retrieval features ----------------
    raw_mm = np.memmap(WIKI, mode="r", dtype=np.uint8)
    rng = np.random.default_rng(a.seed)
    n_wiki = min(a.wiki_groups, a.pool_groups)
    n_gen = max(0, a.pool_groups - n_wiki)
    train_end = len(raw_mm) - HOLDOUT
    wiki_offsets = []
    while len(wiki_offsets) < n_wiki:
        s = int(rng.integers(0, max(1, train_end - B * T)))
        if s < CAL_HI and s + B * T > CAL_LO:
            continue
        if any(abs(s - o) < B * T for o in wiki_offsets):
            continue
        wiki_offsets.append(s)
    gen_files = sorted(Path(GEN_DIR).glob("*.raw"))
    gen_maps = [np.memmap(p, mode="r", dtype=np.uint8) for p in gen_files if p.stat().st_size > B * T]
    group_meta = []
    pool_groups = []
    for s in wiki_offsets:
        seg = np.stack([np.asarray(raw_mm[s + j * T:s + (j + 1) * T], dtype=np.uint8).copy() for j in range(B)])
        pool_groups.append(seg)
        group_meta.append({"kind": "wiki", "offset": s})
    for gi in range(n_gen):
        gm = gen_maps[int(rng.integers(0, len(gen_maps)))]
        s = int(rng.integers(0, max(1, len(gm) - B * T)))
        seg = np.stack([np.asarray(gm[s + j * T:s + (j + 1) * T], dtype=np.uint8).copy() for j in range(B)])
        pool_groups.append(seg)
        group_meta.append({"kind": "general", "offset": s})
    print("POOL_GROUPS", len(pool_groups), "wiki", n_wiki, "general", n_gen, flush=True)

    zp = Path(a.zeroed_corpus)
    if not zp.exists():
        print("COPY_ZEROED_CORPUS", zp, flush=True)
        shutil.copyfile(WIKI, zp)
    with open(zp, "r+b") as f:
        f.seek(CAL_LO); f.write(b"\x00" * (CAL_HI - CAL_LO))
        for g in group_meta:
            if g["kind"] == "wiki":
                f.seek(g["offset"]); f.write(b"\x00" * (B * T))
        f.flush()
    # Build causal retrieval pack for all pool groups in one clean-copy scan
    cmcfg = copy.deepcopy(cfg.get("corpus_memory") or {})
    cm_pool = CausalCorpusMemory(
        str(zp), orders=tuple(cmcfg.get("orders", (2, 4, 6, 8, 10, 12, 16))),
        alphas=tuple(cmcfg.get("alphas", (0.5, 1.0, 2.0))), word_K=int(cmcfg.get("word_K", 16)),
        word_betas=tuple(cmcfg.get("word_betas", (0.001, 0.02, 0.1))),
        exclude_span=(0, 0), holdout_bytes=HOLDOUT, cache_dir=None,
        extra_corpus_paths=None, long_orders=cmcfg.get("long_orders"),
        long_alpha=float(cmcfg.get("long_alpha", 0.05)), word_bigram_betas=None,
        adaptive_orders=None, adaptive_alphas=None, retrieval_v2=False)
    all_rows = np.concatenate(pool_groups, axis=0)  # [G*B, T]
    t_pool = time.monotonic()
    pack_all = cm_pool.scan(all_rows, use_cache=False)
    print("POOL_RETRIEVAL_READY", "sec", round(time.monotonic() - t_pool, 1),
          "ctx", pack_all[0].shape, "word", pack_all[2].shape, flush=True)
    pool_packs = []
    for gi in range(len(pool_groups)):
        idx = list(range(gi * B, (gi + 1) * B))
        pool_packs.append((
            torch.from_numpy(np.asarray(pack_all[0][:, idx], dtype=np.float32)).cuda(),
            torch.from_numpy(np.asarray(pack_all[1][idx], dtype=np.int64)).cuda(),
            torch.from_numpy(np.asarray(pack_all[2][:, idx], dtype=np.float32)).cuda(),
            torch.from_numpy(np.asarray(pack_all[3][idx], dtype=np.int64)).cuda(),
        ))
    pool_segs = [torch.from_numpy(g.astype(np.int64)).cuda() for g in pool_groups]
    ctx_ch = pack_all[0].shape[0]
    word_ch = pack_all[2].shape[0]
    print("POOL_READY", "sec", round(time.monotonic() - t0, 1), "ctx_ch", ctx_ch, "word_ch", word_ch, flush=True)

    # ---------------- optimizer over all unified layers ----------------
    param_groups = [
        {"name": "canonical", "params": list(system.base.parameters()) + list(system.wiki_shared.parameters()) + list(system.wiki_delta.parameters()), "lr": a.lr_canonical, "weight_decay": a.weight_decay},
        {"name": "notokenlm", "params": [p for p in nt_model.parameters() if p.requires_grad], "lr": a.lr_nt, "weight_decay": a.weight_decay},
        {"name": "bytelm", "params": [p for p in by_model.parameters() if p.requires_grad], "lr": a.lr_bytelm, "weight_decay": a.weight_decay},
        {"name": "joint_bit_head", "params": [p for p in head.parameters() if p.requires_grad], "lr": a.lr_head, "weight_decay": 0.0},
        {"name": "cached_fusion_head", "params": [p for p in cfh.parameters() if p.requires_grad], "lr": a.lr_cached, "weight_decay": 0.0},
    ]
    base_lrs = {g["name"]: float(g["lr"]) for g in param_groups}
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)
    print("TRAINABLE", sum(p.numel() for g in param_groups for p in g["params"]), {g["name"]: sum(p.numel() for p in g["params"]) for g in param_groups}, flush=True)

    # calibration eval graph and initial eval
    calib_np = np.stack([np.asarray(raw_mm[CAL_LO + j * T:CAL_LO + (j + 1) * T], dtype=np.uint8).copy() for j in range(B)])
    calib_seg = torch.from_numpy(calib_np.astype(np.int64)).cuda()
    n_slots = 2 + len(sorted([str(v["id"]) for v in external_view_specs(cfg)])) + len(sorted([str(fe.get("name", "wb")) for fe in (cfg.get("fusion_experts") or [])]))
    ext_eval_graph = JT.ExtEvalStatefulGraph(system.self_extension, batch=4, n_experts=n_slots, chunk=256)

    def lr_scale(step):
        if step < a.warmup:
            return float(step + 1) / max(1, a.warmup)
        prog = (time.monotonic() - t0) / max(1.0, a.time_limit) if a.time_limit > 0 else min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
        prog = min(1.0, max(0.0, prog))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    best_path = out_dir / "sscf_unified_external_byte_joint_best.pt"
    latest_path = out_dir / "sscf_unified_external_byte_joint_latest.pt"
    report_path = out_dir / "symbiotic_report.json"
    history = []
    best_score = None; best_step = -1

    def evaluate():
        return JT.evaluate_unified(system, head, ext_eval_graph, calib_seg, nts, bytms, static_window, n_slots)

    if not a.skip_init_eval:
        ev0 = evaluate()
        best_score = float(ev0["extension_bpb"]); best_step = 0
        print("INIT_EVAL", json.dumps(ev0), flush=True)
        history.append({"step": 0, "eval": ev0})

    def save_ckpt(path, step, score, tag):
        meta = {
            "step": step, "tag": tag, "score_train_calib_bpb": score,
            "pipeline": "unified_symbiotic_joint_single_bpb",
            "source_checkpoint": a.checkpoint, "elapsed_sec": time.monotonic() - t0,
            "params_total": system.param_count(),
        }
        ck = JT.build_updated_checkpoint(raw_ck, system, head, meta)
        atomic_save(ck, path)
        print("SAVED", tag, str(path), "step", step, "sec", round(time.monotonic() - t0, 1), flush=True)

    def write_report(status):
        rep = {
            "status": status, "checkpoint": a.checkpoint, "out_dir": str(out_dir),
            "best_score": best_score, "best_step": best_step,
            "steps": steps_done, "lrs": base_lrs, "pool_groups": len(pool_groups),
            "history": history[-200:], "elapsed": time.monotonic() - t0,
            "best_checkpoint": str(best_path) if best_path.exists() else None,
        }
        tmp = report_path.with_name(report_path.name + ".tmp")
        tmp.write_text(json.dumps(rep, indent=2) + "\n"); os.replace(tmp, report_path)

    steps_done = 0
    for step in range(a.steps):
        if a.time_limit > 0 and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT", step, flush=True); break
        ts = time.monotonic()
        if a.profile: torch.cuda.synchronize()
        gi = int(rng.integers(0, len(pool_groups)))
        seg = pool_segs[gi]
        seg_np = pool_groups[gi]
        pack = pool_packs[gi]
        y_full = bytes_to_bits(seg)
        y_f = y_full.float()
        active_nt = nts[step % len(nts)]
        active_vid = str(active_nt["id"])
        active_w = windows[step % len(windows)]

        # -------- joint unified forward (differentiable stream context) --------
        can_lg = canonical_stream_logits(system, seg)  # [B,T,256]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            nt_lg = nt_stream_active_logits(nt_model, active_nt, seg_np, P_nt=1024, use_ckpt=not a.nt_no_ckpt)
            by_lg_active = bytm_stream_active_logits(by_model, seg_np, active_w, P_bt=256, L_bt=128)
        if a.profile:
            torch.cuda.synchronize(); t_fwd = time.monotonic()
        canb = torch_logits_to_bit_logits(can_lg, seg, head.temp("canonical"))
        ext_bits = {}
        for v in nts:
            vid = str(v["id"])
            if vid == active_vid:
                ext_bits[vid] = torch_logits_to_bit_logits(nt_lg, seg, head.temp(vid))
            else:
                with torch.no_grad():
                    ext_bits[vid] = torch_logits_to_bit_logits(nt_lg.detach(), seg, head.temp(vid).detach())
        # bytelm views: active window gets gradient; other windows use detached active logits
        dual = {w: (by_lg_active if w == active_w else by_lg_active.detach()) for w in windows}
        for v in bytms:
            vid = str(v["id"]); w = int(v.get("local_window", static_window))
            ext_bits[vid] = torch_logits_to_bit_logits(dual[w], seg, head.temp(vid))
        static_bits = torch_logits_to_bit_logits(dual[int(static_window)], seg, head.temp("static"))
        router_ext_bits = dict(ext_bits)
        for v in extra_views:
            vid = str(v["id"])
            router_ext_bits[vid] = torch_logits_to_bit_logits(nt_lg.detach(), seg, float(v.get("bit_temperature", 1.0)))
        fusion_bits, fusion_default, static_fusion_bits = head.fusion_from_bits(canb, ext_bits, static_bits)
        # retrieval primary channel from pooled clean causal retrieval
        retr_names = [str(n) for n in (cfg.get("router", {}).get("experts") or []) if str(n).startswith("corpus_memory")]
        ctx_bits_t, ctx_meta_t, word_bits_t, word_meta_t = pack
        if retr_names:
            aidx = system.corpus_memory.alphas.index(1.0) if 1.0 in system.corpus_memory.alphas else 0
            primary = ctx_bits_t[aidx]  # [B,T,8]
            if len(retr_names) == 1 and retr_names[0] == "corpus_memory":
                retr_arg = primary
            else:
                retr_arg = {nm: primary for nm in retr_names}
        else:
            retr_arg = None
        z = head.router_expert_stack(static_bits, fusion_bits, fusion_default, static_fusion_bits,
                                     router_ext_bits, canb, retrieval_bits=retr_arg)  # [B,E,T,8]
        E = z.shape[1]
        z_stream = z.permute(1, 0, 2, 3).reshape(1, E, B * T, 8)
        y_stream = y_full.reshape(1, B * T, 8)
        seg_stream = seg.reshape(1, B * T)
        r_stream = JT._route_expert_bits_torch(system, head, z_stream, y_stream, seg_stream)
        router_bits = r_stream.reshape(B, T, 8)
        slots = head.expert_slots_for_extension(static_bits, canb, ext_bits, fusion_bits)
        # cached fusion head: same feature contract as evaluation
        X = CausalRetrievalFusionHead.build_features(
            router_bits.float(), slots.float(),
            [ctx_bits_t[i] for i in range(ctx_bits_t.shape[0])], ctx_meta_t,
            [word_bits_t[i] for i in range(word_bits_t.shape[0])], word_meta_t, y_f)
        fin = int(cfh.fin)
        final_bits = cfh(X.reshape(-1, fin), router_bits.reshape(-1).float()).reshape(B, T, 8)
        loss = F.binary_cross_entropy_with_logits(final_bits, y_f)
        if a.profile:
            torch.cuda.synchronize(); t_loss = time.monotonic()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.profile:
            torch.cuda.synchronize(); t_bwd = time.monotonic()
        gn = {}
        for g in opt.param_groups:
            norm = torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
            gn[g["name"]] = float(norm.detach().cpu()) if torch.is_tensor(norm) else float(norm)
        sc = lr_scale(step)
        for g in opt.param_groups:
            g["lr"] = base_lrs[g["name"]] * sc
        opt.step()
        if a.profile:
            torch.cuda.synchronize(); t_opt = time.monotonic()
        steps_done = step + 1
        dt = time.monotonic() - ts
        if a.profile and step < 4:
            print("PROFILE", step, json.dumps({
                "fwd_backbone": round(t_fwd - ts, 3), "bits_router": round(t_loss - t_fwd, 3),
                "backward": round(t_bwd - t_loss, 3), "opt": round(t_opt - t_bwd, 3),
                "total": round(t_opt - ts, 3), "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }), flush=True)
        if step % a.log_every == 0:
            rec = {"step": steps_done, "group": gi, "loss_bpb": float(loss.detach().cpu()) / math.log(2.0) * 8.0,
                   "loss_nats": float(loss.detach().cpu()), "active_nt": active_vid, "active_w": active_w,
                   "lr_scale": sc, "sec": dt, "elapsed": time.monotonic() - t0,
                   "gn": {k: round(v, 3) for k, v in gn.items()},
                   "head": {"can_temp": float(head.temp("canonical").detach().cpu()),
                            "alpha": float(head.alpha().detach().cpu()), "gamma": float(head.gamma().detach().cpu())}}
            history.append(rec)
            print("STEP", step, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items() if k != 'gn'}),
                  "gn", rec["gn"], flush=True)
            write_report("RUNNING")
        del seg, pack, y_full, y_f, can_lg, nt_lg, by_lg_active, canb, ext_bits, dual, static_bits, fusion_bits
        del fusion_default, static_fusion_bits, router_ext_bits, z, z_stream, r_stream, router_bits, slots, X, final_bits, loss
        if a.eval_every > 0 and steps_done % a.eval_every == 0:
            ev = evaluate()
            score = float(ev["extension_bpb"])
            improved = best_score is None or score < best_score - 1e-6
            if improved:
                best_score = score; best_step = steps_done
                save_ckpt(best_path, steps_done, score, "best")
            print("EVAL", steps_done, json.dumps(ev), "best", best_score, flush=True)
            history.append({"step": steps_done, "eval": ev})
            write_report("RUNNING")
        if a.save_every > 0 and steps_done % a.save_every == 0:
            save_ckpt(latest_path, steps_done, best_score, "latest")

    save_ckpt(latest_path, steps_done, best_score, "latest_final")
    write_report("SYMBIOTIC_DONE")
    print("DONE", json.dumps({"steps": steps_done, "best": best_score, "best_step": best_step,
                              "elapsed": time.monotonic() - t0}), flush=True)


if __name__ == "__main__":
    main()
