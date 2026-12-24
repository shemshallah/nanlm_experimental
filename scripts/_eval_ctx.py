#!/usr/bin/env python3
"""Evaluate best unified checkpoint with configurable backbone context per segment."""
from __future__ import annotations
import argparse, copy, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from binarylm.sscf_external_unified import (
    SSCFUnifiedExternalByteSystem, external_view_specs, _fusion_experts_from_config)
from binarylm.sscf_joint_diff import (
    JointBitHead, torch_logits_to_bit_logits, bytes_to_bits)
import scripts.train_unified_joint_1h as JT

LN2 = math.log(2.0)
CKPT = "/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
CAL_LO = 17_500_000
B, T = 4, 2048


def bpb_bits(pred, y):
    per = []
    for j in range(pred.shape[0]):
        per.append(float(F.binary_cross_entropy_with_logits(pred[j].reshape(-1), y[j].reshape(-1)).item() / LN2 * 8.0))
    return float(np.mean(per)), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="none", choices=["none", "stream512", "stream1024", "stream2048", "oracle512", "oracle1024", "lead1024", "oracle_stream512"])
    ap.add_argument("--out", default="")
    ap.add_argument("--save-logits", default="")
    ap.add_argument("--bytm-state", default="")
    ap.add_argument("--nt-state", default="")
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(a.ckpt, device="cuda", verbose=False, load_external=True)
    if a.bytm_state:
        st = torch.load(a.bytm_state, map_location="cpu", weights_only=False)
        sd = st.get("state_dict", st)
        sd = {k.replace("_orig_mod.", ""): (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        system._backbones["bytelm"][1].load_state_dict(sd, strict=True)
        print("LOADED_BYTM_STATE", a.bytm_state, "calib_mean", st.get("calib_mean"), flush=True)
    if a.nt_state:
        st = torch.load(a.nt_state, map_location="cpu", weights_only=False)
        sd = st.get("state_dict", st.get("model_state_dict", st))
        sd = {str(k).replace("_orig_mod.", "").replace("module.", ""): (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        system._backbones["notokenlm"][1].load_state_dict(sd, strict=True)
        print("LOADED_NT_STATE", a.nt_state, "calib_mean", st.get("calib_mean") if isinstance(st, dict) else None, flush=True)
    head = JointBitHead(system.external_config, system.portable_static_config).cuda().eval()
    cfg = system.external_config
    nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    bytm_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
    static_window = int(system.portable_static_config.get("local_window", 64))
    nt_model = system._backbones["notokenlm"][1]
    by_model = system._backbones["bytelm"][1]
    extra_views = getattr(system, "extra_router_views", None) or []
    mm = np.memmap(WIKI, mode="r", dtype=np.uint8)
    calib = np.stack([np.asarray(mm[CAL_LO + j * T:CAL_LO + (j + 1) * T], dtype=np.uint8).copy() for j in range(B)])
    pre_pool = np.asarray(mm[CAL_LO - 4096:CAL_LO + 4 * T], dtype=np.uint8).copy()
    # index of calib start in pre_pool is 4096; preceding bytes at [4096-P:4096]
    # build prefixes per row
    prefixes = []
    for j in range(B):
        if a.mode == "none":
            prefixes.append(b"")
        elif a.mode.startswith("stream"):
            P = int("".join(ch for ch in a.mode if ch.isdigit()))
            if j == 0:
                prefixes.append(b"")
            else:
                start = CAL_LO + j * T - P
                prefixes.append(bytes(mm[start:CAL_LO + j * T]))
        elif a.mode.startswith("oracle_stream"):
            P = int("".join(ch for ch in a.mode if ch.isdigit()))
            start = CAL_LO + j * T - P
            prefixes.append(bytes(mm[start:CAL_LO + j * T]))
        elif a.mode.startswith("oracle"):
            P = int("".join(ch for ch in a.mode if ch.isdigit()))
            prefixes.append(bytes(mm[CAL_LO - P:CAL_LO])) if j == 0 else prefixes.append(bytes(mm[CAL_LO + j * T - P:CAL_LO + j * T]))
        elif a.mode.startswith("lead"):
            P = int("".join(ch for ch in a.mode if ch.isdigit()))
            prefixes.append(bytes(mm[17_480_917:17_480_917 + P])) if j == 0 else prefixes.append(bytes(mm[CAL_LO + j * T - P:CAL_LO + j * T]))
        else:
            raise ValueError(a.mode)
    print("MODE", a.mode, "prefix lens", [len(p) for p in prefixes], flush=True)

    def run_backbones(seq_np, P):
        """seq_np [n, P+T] uint8; returns can [n,T-1,256], nt_map, dual_map, extra_map."""
        n, L = seq_np.shape
        seg_t = torch.from_numpy(seq_np.astype(np.int64)).cuda()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # canonical
                x_prev = seg_t[:, :-1]
                bl, hf, _ = system.base.forward_hidden(x_prev, detach_state=True)
                lg_can = bl.float() + system.wiki_shared(hf.float())[0] + system.wiki_delta(hf.float())[0]
                can = lg_can[:, P:P + T - 1, :].contiguous()
                nt_map = {}
                for v in nt_views:
                    JT.set_nt_view(nt_model, v)
                    out = nt_model(input_ids=x_prev).logits
                    nt_map[str(v["id"])] = out[:, P:P + T - 1, :].float().contiguous()
                # bytelm dual: limited 256B prefix patches + position-preserving local decode
                P_bt = min(P, 256)
                L_bt = min(128, P_bt)
                bt_seq = seg_t[:, P - P_bt:]
                p = int(getattr(by_model, "pool_factor", 4))
                bsz, length = bt_seq.shape
                past = (length // p) * p
                emb = by_model.encode_patches(bt_seq[:, :past])
                h_seq = by_model.patch_transformer(emb)
                extra = 1 if length > past else 0
                cond_p = torch.zeros(bsz, past // p + extra, by_model.d_model, device=bt_seq.device, dtype=h_seq.dtype)
                if extra:
                    cond_p[:, 1:, :] = h_seq
                elif cond_p.shape[1] > 1:
                    cond_p[:, 1:, :] = h_seq[:, :-1, :]
                cond_bytes = cond_p.repeat_interleave(p, dim=1)[:, :length]
                dual = {}
                dec = by_model.byte_decoder
                for w in sorted(set([int(v.get("local_window", static_window)) for v in bytm_views] + [static_window])):
                    JT.set_bytm_window(by_model, w)
                    if L_bt <= 0:
                        out = dec.decode(cond_bytes, bt_seq)
                        dual[w] = out[:, 1:T, :].float().contiguous()
                    else:
                        dec_seq = bt_seq[:, P_bt - L_bt:]
                        dec_cond = cond_bytes[:, P_bt - L_bt:]
                        old_pe = dec.pos.pe
                        old_fwd = dec.pos.forward
                        dloc = int(getattr(dec, "local_d_model", old_pe.shape[2]))
                        pos = torch.arange(-L_bt, T, dtype=torch.float32, device=bt_seq.device).unsqueeze(1)
                        div = torch.exp(torch.arange(0, dloc, 2, dtype=torch.float32, device=bt_seq.device) * (-math.log(10000.0) / dloc))
                        pe_new = torch.zeros(L_bt + T, dloc, device=bt_seq.device)
                        pe_new[:, 0::2] = torch.sin(pos * div)
                        pe_new[:, 1::2] = torch.cos(pos * div)
                        dec.pos.pe = pe_new[None]
                        dec.pos.forward = lambda x, start_pos=0, _p=dec.pos: x + _p.pe[:, start_pos:start_pos + x.size(1)]
                        try:
                            out = dec.decode(dec_cond, dec_seq.contiguous())
                        finally:
                            dec.pos.pe = old_pe
                            dec.pos.forward = old_fwd
                        dual[w] = out[:, L_bt + 1:L_bt + T, :].float().contiguous()
                extra_map = {}
                for v in extra_views:
                    vid = str(v["id"]).replace("extra_nt_", "notokenlm_")
                    # build view dict for model set_nt_view (needs theta etc)
                    vv = dict(v)
                    vv["kind"] = "notokenlm"
                    JT.set_nt_view(nt_model, vv)
                    out = nt_model(input_ids=x_prev).logits
                    extra_map[str(v["id"])] = out[:, P:P + T - 1, :].float().contiguous()
        return can, nt_map, dual, extra_map

    # group rows by prefix length
    logits_all = {}
    groups = {}
    for j in range(B):
        groups.setdefault(len(prefixes[j]), []).append(j)
    can_all = [None] * B
    nt_all = {str(v["id"]): [None] * B for v in nt_views}
    dual_all = {w: [None] * B for w in sorted(set([int(v.get("local_window", static_window)) for v in bytm_views] + [static_window]))}
    extra_all = {str(v["id"]): [None] * B for v in extra_views}
    for P, rows in groups.items():
        seqs = []
        for j in rows:
            pref = np.frombuffer(prefixes[j], dtype=np.uint8)
            seqs.append(np.concatenate([pref, calib[j]]))
        seq_np = np.stack(seqs, 0)
        can, nt_map, dual, extra_map = run_backbones(seq_np, P)
        for k, j in enumerate(rows):
            can_all[j] = can[k:k + 1]
            for vid in nt_all:
                nt_all[vid][j] = nt_map[vid][k:k + 1]
            for w in dual_all:
                dual_all[w][j] = dual[w][k:k + 1]
            for vid in extra_all:
                extra_all[vid][j] = extra_map[vid][k:k + 1]
        del can, nt_map, dual, extra_map
        torch.cuda.empty_cache()
        print("RAN_GROUP", P, rows, round(time.monotonic() - t0, 1), flush=True)
    can_logits = torch.cat(can_all, 0)
    nt_lg_map = {k: torch.cat(v, 0) for k, v in nt_all.items()}
    dual_all = {w: torch.cat(v, 0) for w, v in dual_all.items()}
    extra_lg = {k: torch.cat(v, 0) for k, v in extra_all.items()}
    print("BACKBONES_DONE", round(time.monotonic() - t0, 1), flush=True)
    if a.save_logits:
        torch.save({"canonical": can_logits.cpu(), **{k: v.cpu() for k, v in nt_lg_map.items()},
                    **{f"byt{w}": v.cpu() for w, v in dual_all.items()},
                    **{f"ex::{k}": v.cpu() for k, v in extra_lg.items()}, "prefixes": [len(x) for x in prefixes]}, a.save_logits)

    seg = torch.from_numpy(calib.astype(np.int64)).cuda()
    tgt = seg[:, 1:]
    yb = bytes_to_bits(tgt)
    y_full = bytes_to_bits(seg)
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
            temp = float(v.get("bit_temperature", 1.0))
            router_ext_bits[vid] = torch_logits_to_bit_logits(extra_lg[vid], tgt, temp)
        fusion_bits, fusion_default, static_fusion_bits = head.fusion_from_bits(canb, ext_bits, static_bits)
        cm = system.corpus_memory
        cm_experts = cfg.get("router", {}).get("experts") or []
        retr_names = [str(n) for n in cm_experts if str(n).startswith("corpus_memory")]
        retrieval_pack = cm.scan(calib)
        retrieval_arg = None
        if retr_names:
            if len(retr_names) == 1 and retr_names[0] == "corpus_memory":
                idx_a = cm.alphas.index(1.0) if 1.0 in cm.alphas else 0
                rb_np = retrieval_pack[0][idx_a]
                retrieval_arg = torch.from_numpy(np.asarray(rb_np[:, 1:, :], dtype=np.float32)).to(seg.device)
            else:
                rd = {}
                for nm in retr_names:
                    if nm == "corpus_memory":
                        idx_a = cm.alphas.index(1.0) if 1.0 in cm.alphas else 0
                        rb_np = retrieval_pack[0][idx_a]
                    else:
                        rb_np = cm.router_expert_bits(calib, nm)
                    rd[nm] = torch.from_numpy(np.asarray(rb_np[:, 1:, :], dtype=np.float32)).to(seg.device)
                retrieval_arg = rd
        z = head.router_expert_stack(static_bits, fusion_bits, fusion_default,
                                     static_fusion_bits, router_ext_bits, canb,
                                     retrieval_bits=retrieval_arg)
        E = z.shape[1]
        z_bits_full = F.pad(z, (0, 0, 1, 0))
        if bool(getattr(system, "stream_state_carry", False)):
            z_stream = z_bits_full.permute(1, 0, 2, 3).reshape(1, E, B * T, 8)
            y_stream = y_full.reshape(1, B * T, 8)
            seg_stream = seg.reshape(1, B * T)
            r_stream = JT._route_expert_bits_torch(system, head, z_stream, y_stream, seg_stream)
            router_bits = r_stream.reshape(B, T, 8)
        else:
            r_flat = JT._route_expert_bits_torch(system, head, z_bits_full, y_full, seg)
            router_bits = r_flat.reshape(B, T, 8)
        slots = head.expert_slots_for_extension(static_bits, canb, ext_bits, fusion_bits)
        slots_full = F.pad(slots, (0, 0, 1, 0))
        base_router_bpb, base_seg = bpb_bits(router_bits, y_full)
        if system.cached_fusion_head is not None:
            router_bits = system.apply_cached_fusion_head_torch(
                router_bits, slots_full, retrieval_pack, y_full,
                stream_carry=bool(getattr(system, "stream_state_carry", False)))
        r_mean, r_seg = bpb_bits(router_bits, y_full)
    out = {"mode": a.mode, "prefix_lens": [len(p) for p in prefixes],
           "base_router_bpb": base_router_bpb, "base_router_segments": base_seg,
           "router_bpb": r_mean, "router_segments": r_seg, "elapsed": time.monotonic() - t0}
    print("RESULT", json.dumps(out), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
