#!/usr/bin/env python3
"""Test position-preserving bytelm prefix-context decoding on calib segments 1..3."""
import argparse, math
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem
import scripts.train_unified_joint_1h as JT

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
CAL_LO = 17_500_000
T = 2048


def pe_table(d, length, device, start_pos=0):
    pos = torch.arange(start_pos, start_pos + length, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / d))
    pe = torch.zeros(length, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe[None]


def bytm_logits_ctx(model, seq, P, L=128):
    """seq [B, P+T], returns logits [B,T-1,256] aligned to seg[1:]."""
    p = int(model.pool_factor)
    bsz, length = seq.shape
    past = (length // p) * p
    emb = model.encode_patches(seq[:, :past])
    h_seq = model.patch_transformer(emb)
    extra = 1 if length > past else 0
    cond_p = torch.zeros(bsz, past // p + extra, model.d_model, device=seq.device, dtype=h_seq.dtype)
    if extra:
        cond_p[:, 1:, :] = h_seq
    else:
        cond_p[:, 1:, :] = h_seq[:, :-1, :]
    cond_bytes = cond_p.repeat_interleave(p, dim=1)[:, :length]
    dec = model.byte_decoder
    L2 = min(L, P)
    if L2 <= 0:
        out = dec.decode(cond_bytes, seq)
        return out[:, 1:T, :]
    dec_seq = seq[:, P - L2:]
    dec_cond = cond_bytes[:, P - L2:]
    # local decoder causal window; temporarily override pos to use positions -L2..T-1
    old_pe = dec.pos.pe
    old_forward = dec.pos.forward
    dec.pos.pe = pe_table(dec.local_d_model, L2 + T, seq.device, -L2)
    dec.pos.forward = lambda x, start_pos=0: x + dec.pos.pe[:, start_pos:start_pos + x.size(1)]
    try:
        out = dec.decode(dec_cond, dec_seq.contiguous())
    finally:
        dec.pos.pe = old_pe
        dec.pos.forward = old_forward
    # dec_seq index i corresponds full seq index P-L2+i; predicts dec_seq[i+?] Actually decode logits[i] predicts target_bytes[i]
    # target seg[t] t=1..T-1 is dec_seq index L2+t -> slice L2+1 : L2+T
    return out[:, L2 + 1:L2 + T, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ps", default="0,128,256,512,1024,1536,2048")
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--state", default="")
    a = ap.parse_args()
    system = SSCFUnifiedExternalByteSystem(CKPT, device="cuda", verbose=False, load_external=True)
    by = system._backbones["bytelm"][1]
    if a.state:
        st = torch.load(a.state, map_location="cpu", weights_only=False)
        sd = st.get("state_dict", st)
        sd = {k.replace("_orig_mod.", ""): (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        by.load_state_dict(sd, strict=True)
        print("LOADED_STATE", a.state, flush=True)
    mm = np.memmap(WIKI, mode="r", dtype=np.uint8)
    rows = [1, 2, 3]
    calib = np.stack([np.asarray(mm[CAL_LO + j * T:CAL_LO + (j + 1) * T], dtype=np.uint8).copy() for j in rows])
    tgt = torch.from_numpy(calib[:, 1:].astype(np.int64)).cuda()
    for P in [int(x) for x in a.ps.split(",") if x.strip()]:
        seqs = []
        for k, j in enumerate(rows):
            st = CAL_LO + j * T
            pref = np.asarray(mm[st - P:st], dtype=np.uint8) if P > 0 else np.zeros(0, dtype=np.uint8)
            seqs.append(np.concatenate([pref, calib[k]]))
        seq = torch.from_numpy(np.stack(seqs).astype(np.int64)).cuda()
        JT.set_bytm_window(by, 64)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = bytm_logits_ctx(by, seq, P, a.L).float()
        per = [float(F.cross_entropy(out[r].reshape(-1, 256), tgt[r].reshape(-1)).item() / math.log(2)) for r in range(len(rows))]
        print(f"P={P:4d} bytm_ctx {np.mean(per):.6f} {[round(x,5) for x in per]}", flush=True)


if __name__ == "__main__":
    main()
