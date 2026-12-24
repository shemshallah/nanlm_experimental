#!/usr/bin/env python3
"""Per-expert raw BPB vs preceding stream-context length on calib segments 1..3."""
import argparse, math, time
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
import scripts.train_unified_joint_1h as JT

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
CAL_LO = 17_500_000


def extend_pe(pe_mod, need_len):
    old = pe_mod.pe
    if old.shape[1] >= need_len:
        return
    d = old.shape[2]
    pos = torch.arange(need_len, dtype=torch.float32, device=old.device).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32, device=old.device) * (-math.log(10000.0) / d))
    pe = torch.zeros(need_len, d, device=old.device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    pe_mod.pe = pe[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ps", default="0,128,256,512,768,1024,1536,2048")
    a = ap.parse_args()
    ps = [int(x) for x in a.ps.split(",") if x.strip()]
    system = SSCFUnifiedExternalByteSystem(CKPT, device="cuda", verbose=False, load_external=True)
    cfg = system.external_config
    nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    nt = system._backbones["notokenlm"][1]
    by = system._backbones["bytelm"][1]
    view = next(v for v in nt_views if str(v["id"]) == "notokenlm_ft18")
    mm = np.memmap(WIKI, mode="r", dtype=np.uint8)
    rows = [1, 2, 3]
    T = 2048
    calib = np.stack([np.asarray(mm[CAL_LO + j * T:CAL_LO + (j + 1) * T], dtype=np.uint8).copy() for j in rows])
    base_starts = [CAL_LO + j * T for j in rows]

    for P in ps:
        seqs = []
        for j, st in zip(rows, base_starts):
            pref = np.asarray(mm[st - P:st], dtype=np.uint8) if P > 0 else np.zeros(0, dtype=np.uint8)
            seqs.append(np.concatenate([pref, calib[len(seqs)]]) if False else None)
        # build properly
        seqs = []
        for k, (j, st) in enumerate(zip(rows, base_starts)):
            pref = np.asarray(mm[st - P:st], dtype=np.uint8) if P > 0 else np.zeros(0, dtype=np.uint8)
            seqs.append(np.concatenate([pref, calib[k]]))
        seq = torch.from_numpy(np.stack(seqs).astype(np.int64)).cuda()
        tgt = torch.from_numpy(calib[:, 1:].astype(np.int64)).cuda()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_prev = seq[:, :-1]
            bl, hf, _ = system.base.forward_hidden(x_prev, detach_state=True)
            lg_can = (bl.float() + system.wiki_shared(hf.float())[0] + system.wiki_delta(hf.float())[0])[:, P:P + T - 1].contiguous()
            JT.set_nt_view(nt, view)
            lg_nt = nt(input_ids=x_prev).logits[:, P:P + T - 1].float().contiguous()
            # bytelm with dynamic pe extension
            p = int(by.pool_factor)
            bsz, length = seq.shape
            past = (length // p) * p
            emb = by.encode_patches(seq[:, :past])
            h_seq = by.patch_transformer(emb)
            extra = 1 if length > past else 0
            cond_p = torch.zeros(bsz, past // p + extra, by.d_model, device=seq.device, dtype=h_seq.dtype)
            if extra:
                cond_p[:, 1:, :] = h_seq
            elif cond_p.shape[1] > 1:
                cond_p[:, 1:, :] = h_seq[:, :-1, :]
            cond_bytes = cond_p.repeat_interleave(p, dim=1)[:, :length]
            JT.set_bytm_window(by, 64)
            extend_pe(by.byte_decoder.pos, length)
            lg_by = by.byte_decoder.decode(cond_bytes, seq)[:, P + 1:P + T].float().contiguous()
        def ce(lg):
            per = []
            for r in range(len(rows)):
                per.append(float(F.cross_entropy(lg[r].reshape(-1, 256), tgt[r].reshape(-1)).item() / math.log(2)))
            return float(np.mean(per)), per
        c_m, c_s = ce(lg_can); n_m, n_s = ce(lg_nt); b_m, b_s = ce(lg_by)
        print(f"P={P:4d} can {c_m:.6f} {[round(x,5) for x in c_s]}  nt {n_m:.6f} {[round(x,5) for x in n_s]}  by {b_m:.6f} {[round(x,5) for x in b_s]}", flush=True)


if __name__ == "__main__":
    main()
