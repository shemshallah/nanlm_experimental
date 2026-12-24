#!/usr/bin/env python3
"""Temporary general/coding-domain raw BPB guard for backbone continuation states."""
import json, math
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
import scripts.train_unified_joint_1h as JT

CKPT="/home/ubuntu/data/ckpt/sscf_unified_stream_best/sscf_unified_external_byte_joint_best.pt"
VAL_DIR="/home/ubuntu/data/public_mix_valid"
DOMAINS=["code","fineweb_edu","finemath","openwebmath","ultrachat"]

def load_state_into(model, path):
    st=torch.load(path,map_location="cpu",weights_only=False)
    sd=st.get("state_dict",st.get("model_state_dict",st))
    sd={str(k).replace("_orig_mod.","").replace("module.",""):(v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k,v in sd.items()}
    model.load_state_dict(sd,strict=True)

def eval_raw(system, nt, by, nt_view, nsegs=4):
    out={}
    for dom in DOMAINS:
        fp=Path(VAL_DIR)/f"valid_{dom}.raw"
        if not fp.exists(): continue
        arr=np.fromfile(fp,dtype=np.uint8)
        if len(arr)<2048: continue
        offs=np.unique(np.linspace(0,len(arr)-2048,nsegs,dtype=np.int64))
        seqs=np.stack([arr[int(o):int(o)+2048].copy() for o in offs])
        seq=torch.from_numpy(seqs.astype(np.int64)).cuda(); tgt=seq[:,1:]
        with torch.no_grad(), torch.amp.autocast("cuda",dtype=torch.bfloat16):
            JT.set_nt_view(nt,nt_view); nt_lg=nt(input_ids=seq[:,:-1]).logits.float()
            JT.set_bytm_window(by,64); by_lg=by._byte_logits(seq)[:,1:].float()
        def bp(lg): return float(F.cross_entropy(lg.reshape(-1,256),tgt.reshape(-1)).item()/math.log(2))
        out[dom]={"nt":bp(nt_lg),"bytelm":bp(by_lg)}
    return out

def main():
    system=SSCFUnifiedExternalByteSystem(CKPT,device="cuda",verbose=False,load_external=True)
    cfg=system.external_config
    nt_views=[dict(v) for v in external_view_specs(cfg) if v.get("kind")=="notokenlm"]
    view=next(v for v in nt_views if str(v["id"])=="notokenlm_ft18")
    nt=system._backbones["notokenlm"][1]; by=system._backbones["bytelm"][1]
    base=eval_raw(system,nt,by,view)
    print("BASE_DOMAINS",json.dumps({d:{k:round(v,5) for k,v in x.items()} for d,x in base.items()}),flush=True)
    print("BASE_MEANS",{k:round(float(np.mean([base[d][k] for d in base])),6) for k in ("nt","bytelm")},flush=True)
    load_state_into(nt,"/home/ubuntu/data/ft_long2_nt/notokenlm_best.pt")
    load_state_into(by,"/home/ubuntu/data/ft_long2_bytm/bytelm_best.pt")
    new=eval_raw(system,nt,by,view)
    print("NEW_DOMAINS",json.dumps({d:{k:round(v,5) for k,v in x.items()} for d,x in new.items()}),flush=True)
    print("NEW_MEANS",{k:round(float(np.mean([new[d][k] for d in new])),6) for k in ("nt","bytelm")},flush=True)

if __name__=="__main__": main()
