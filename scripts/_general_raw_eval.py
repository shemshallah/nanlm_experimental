#!/usr/bin/env python3
"""Quick raw backbone BPB check on held-out general/coding domains."""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
import scripts.train_unified_joint_1h as JT

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt"
VAL_DIR = "/home/ubuntu/data/public_mix_valid"
DOMAINS = ["code", "fineweb_edu", "finemath", "openwebmath", "ultrachat"]


def load_state_into(model, path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    sd = st.get("state_dict", st.get("model_state_dict", st))
    sd = {str(k).replace("_orig_mod.", "").replace("module.", ""): (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytm-state", default="")
    ap.add_argument("--nt-state", default="")
    ap.add_argument("--segs", type=int, default=4)
    a = ap.parse_args()
    system = SSCFUnifiedExternalByteSystem(CKPT, device="cuda", verbose=False, load_external=True)
    if a.bytm_state:
        load_state_into(system._backbones["bytelm"][1], a.bytm_state)
    if a.nt_state:
        load_state_into(system._backbones["notokenlm"][1], a.nt_state)
    cfg = system.external_config
    nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    nt = system._backbones["notokenlm"][1]
    by = system._backbones["bytelm"][1]
    view = next(v for v in nt_views if str(v["id"]) == "notokenlm_ft18")
    out = {}
    for dom in DOMAINS:
        fp = Path(VAL_DIR) / f"valid_{dom}.raw"
        if not fp.exists():
            continue
        arr = np.fromfile(fp, dtype=np.uint8)
        if len(arr) < 2048:
            continue
        offs = np.unique(np.linspace(0, len(arr) - 2048, a.segs, dtype=np.int64))
        seqs = np.stack([arr[int(o):int(o) + 2048].copy() for o in offs])
        seq = torch.from_numpy(seqs.astype(np.int64)).cuda()
        tgt = seq[:, 1:]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bl, hf, _ = system.base.forward_hidden(seq[:, :-1], detach_state=True)
            can = (bl.float() + system.wiki_shared(hf.float())[0] + system.wiki_delta(hf.float())[0])
            JT.set_nt_view(nt, view)
            nt_lg = nt(input_ids=seq[:, :-1]).logits.float()
            JT.set_bytm_window(by, 64)
            by_lg = by._byte_logits(seq)[:, 1:].float()
        def bp(lg):
            return float(F.cross_entropy(lg.reshape(-1, 256), tgt.reshape(-1)).item() / math.log(2))
        out[dom] = {"canonical": bp(can), "nt_ft18": bp(nt_lg), "bytelm64": bp(by_lg)}
        print("DOMAIN", dom, json.dumps({k: round(v, 5) for k, v in out[dom].items()}), flush=True)
    for k in ["canonical", "nt_ft18", "bytelm64"]:
        vals = [out[d][k] for d in out]
        if vals:
            print("MEAN", k, round(float(np.mean(vals)), 6), flush=True)


if __name__ == "__main__":
    main()
