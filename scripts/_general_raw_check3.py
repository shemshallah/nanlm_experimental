#!/usr/bin/env python3
"""Temporary general-domain raw guard comparison for two checkpoints."""
import math, sys, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
import scripts.train_unified_joint_1h as JT

VAL_DIR="/home/ubuntu/data/public_mix_valid"
DOMAINS=["code","fineweb_edu","finemath","openwebmath","ultrachat"]

def eval_ckpt(path):
    system=SSCFUnifiedExternalByteSystem(path,device="cuda",verbose=False,load_external=True)
    cfg=system.external_config
    nt_views=[dict(v) for v in external_view_specs(cfg) if v.get("kind")=="notokenlm"]
    view=next(v for v in nt_views if str(v["id"])=="notokenlm_ft18")
    nt=system._backbones["notokenlm"][1]; by=system._backbones["bytelm"][1]
    out={}
    for dom in DOMAINS:
        fp=Path(VAL_DIR)/f"valid_{dom}.raw"
        arr=np.fromfile(fp,dtype=np.uint8)
        offs=np.unique(np.linspace(0,len(arr)-2048,4,dtype=np.int64))
        seqs=np.stack([arr[int(o):int(o)+2048].copy() for o in offs])
        seq=torch.from_numpy(seqs.astype(np.int64)).cuda(); tgt=seq[:,1:]
        with torch.no_grad(), torch.amp.autocast("cuda",dtype=torch.bfloat16):
            JT.set_nt_view(nt,view); nt_lg=nt(input_ids=seq[:,:-1]).logits.float()
            JT.set_bytm_window(by,64); by_lg=by._byte_logits(seq)[:,1:].float()
            x=seq[:,:-1]
            bl,hf,_=system.base.forward_hidden(x, detach_state=True)
            can=(bl.float()+system.wiki_shared(hf.float())[0]+system.wiki_delta(hf.float())[0])
        def bp(lg): return float(F.cross_entropy(lg.reshape(-1,256),tgt.reshape(-1)).item()/math.log(2))
        out[dom]={"nt":bp(nt_lg),"bytelm":bp(by_lg),"canonical":bp(can)}
    return out

def main():
    paths=sys.argv[1:]
    for path in paths:
        out=eval_ckpt(path)
        print("CKPT",path,flush=True)
        print(" PER_DOMAIN",json.dumps({d:{k:round(v,5) for k,v in x.items()} for d,x in out.items()}),flush=True)
        print(" MEANS",{k:round(float(np.mean([out[d][k] for d in out])),6) for k in ("nt","bytelm","canonical")},flush=True)

if __name__=="__main__": main()
