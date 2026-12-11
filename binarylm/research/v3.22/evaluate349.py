"""v3.49: matched full-size experiential composition benchmark."""
import argparse,json,math,time,hashlib,resource
from pathlib import Path
import numpy as np
import torch
from symbiotic349 import SymbioticField,operator_check
from train343 import WIKI_VALID,PARENT
from train337_wide import rawbits
from continue339 import fingerprint
from train295 import gaps
from audit338 import sample
from model import detach

LOG2=math.log(2)
def load_interface(model,path,scale,mode,original,th):
    payload=torch.load(path,map_location="cpu",weights_only=True)
    meta=payload["metadata"]
    assert meta["scale"]==scale and meta["mode"]==mode
    assert meta["parent_weights_sha256"]==original and meta["train_sha256"]==th
    expected={k for k in model.state_dict() if not k.startswith("trunk.")}
    assert set(payload["delta"])==expected
    missing,unexpected=model.load_state_dict(payload["delta"],strict=False)
    assert not unexpected and all(k.startswith("trunk.") for k in missing)
    return fingerprint(payload["delta"])

@torch.no_grad()
def check(model,b):
    # Shared trunk execution agrees with standalone v3.43 interface.
    r,_=model.residual(b,None)
    p,_=model.posterior(b,None)
    _,_=model(b,None)
    d=max(float((r-model.last_laws["residual"]).abs().max()),
          float((p-model.last_laws["posterior"]).abs().max()))
    n=dict(model.last_laws)
    changed=b.clone();changed[:,32:]^=1
    model(changed,None);a=dict(model.last_laws)
    model(b[:,:32],None);first=dict(model.last_laws)
    _,s=model(b[:,:32],None)
    model(b[:,32:],s);last=dict(model.last_laws)
    checks={k:dict(causal=float((n[k][:,:33]-a[k][:,:33]).abs().max()),
                    split=float((n[k]-torch.cat((first[k],last[k]),1)).abs().max()),
                    norm=float((n[k].exp().sum(-1)-1).abs().max()))
            for k in n}
    assert d<5e-5 and all(v["causal"]<5e-5 and v["split"]<5e-4 and v["norm"]<5e-5 for v in checks.values()),(d,checks)
    return dict(shared_trunk_delta=d,arms=checks)

@torch.no_grad()
def evaluate(model,data,chunk,length,noisy,external):
    rows=[]
    # Two new long segments. Wiki validation only, never test.
    for j,frac in enumerate((1,3) if external else (0,2)):
        off=((len(data)-length)*frac//4)//8*8
        arr=gaps(data,off,length,np.random.default_rng(34510+j)) if noisy else data[off:off+length]
        x=torch.tensor(arr,dtype=torch.long)[None]
        s=None;names=model.names
        sums=np.zeros((4,len(names)));hits=sums.copy();byte=sums.copy()
        weights=np.zeros((2,3));trajectory=np.zeros((2,4));newton=np.zeros(3)
        for i in range(0,length,chunk):
            b=x[:,i:i+chunk]
            _,s=model(b,s);s=detach(s)
            quartile=min(3,4*i//length)
            for a,k in enumerate(names):
                law=model.last_laws[k]
                sums[quartile,a]+=float(-law.gather(-1,b[...,None]).sum()/LOG2)
                right=law.argmax(-1)==b
                hits[quartile,a]+=int(right.sum())
                byte[quartile,a]+=int(right.reshape(-1,8).all(-1).sum())
            for a,w in enumerate(model.last_weights):weights[a]+=w.mean((0,1)).numpy()
            newton+=np.asarray(model.last_newton)
            for a,v in enumerate(model.last_correction):
                trajectory[a,0]+=v[0];trajectory[a,1:]+=v[0]*v[1:]
        rows.append(dict(offset=off,bits=length,
            metrics={k:dict(bits_per_bit=float(sums[:,a].sum()/length),
                bits_per_8bits=float(8*sums[:,a].sum()/length),
                bit_accuracy=float(hits[:,a].sum()/length),
                all8_correct=float(8*byte[:,a].sum()/length),
                quartiles=(sums[:,a]/(length/4)).tolist()) for a,k in enumerate(names)},
            mean_weights=(weights/(length//chunk)).tolist(),mean_newton_correction=(newton/(length//chunk)).tolist(),trajectory_support=(trajectory[:,0]/(length//chunk)).tolist(),trajectory_conditional_stats=(trajectory[:,1:]/np.maximum(trajectory[:,:1],1e-12)).tolist()))
        print("SEGMENT",external,noisy,j,json.dumps(rows[-1]),flush=True)
    return dict(rows=rows,bits=2*length,metrics={k:{m:float(np.mean([r["metrics"][k][m] for r in rows])) for m in ("bits_per_bit","bits_per_8bits","bit_accuracy","all8_correct")} for k in model.names})

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","residual","posterior","dev","wiki-valid","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--eval-bits",type=int,default=65536)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    assert a.chunk%8==0 and a.eval_bits%(4*a.chunk)==0
    torch.set_num_threads(a.threads);torch.manual_seed(34501)
    start=time.monotonic()
    dev,dh=rawbits(a.dev);wiki,wh=rawbits(a.wiki_valid)
    assert wh==WIKI_VALID and dh!=wh
    assert operator_check()
    model=SymbioticField(a.scale)
    payload=torch.load(a.parent,map_location="cpu",weights_only=True)
    pm=payload["metadata"]
    assert pm["scale"]==a.scale and pm["dev_sha256"]==dh
    model.residual.trunk.load_state_dict(payload["weights"],strict=True)
    original=fingerprint(model.residual.trunk.state_dict())
    assert original==PARENT[a.scale]
    del payload
    delta_hashes={mode:load_interface(getattr(model,mode),getattr(a,mode),a.scale,mode,original,pm["train_sha256"]) for mode in ("residual","posterior")}
    model.eval()
    initial=fingerprint(model.state_dict())
    checks=check(model,torch.tensor(dev[:128],dtype=torch.long)[None])
    # Carry actual acquired state through a longer prefix before causal/split tests.
    probe=torch.tensor(dev[:1280],dtype=torch.long)[None]
    s=None
    for i in range(0,1024,256):_,s=model(probe[:,i:i+256],s)
    b=probe[:,1024:]
    model(b,s);full=dict(model.last_laws)
    altered=b.clone();altered[:,64:]^=1
    model(altered,s);other=dict(model.last_laws)
    _,st=model(b[:,:64],s);first=dict(model.last_laws)
    model(b[:,64:],st);last=dict(model.last_laws)
    warm={k:dict(causal=float((v[:,:65]-other[k][:,:65]).abs().max()),split=float((v-torch.cat((first[k],last[k]),1)).abs().max())) for k,v in full.items()}
    assert all(v['causal']<5e-5 and v['split']<5e-4 for v in warm.values()),warm
    checks['warm']=warm
    results={name:evaluate(model,data,a.chunk,a.eval_bits,noisy,external) for name,data,noisy,external in (
       ("dev_clean",dev,False,False),("dev_noise",dev,True,False),
       ("wiki_valid_clean",wiki,False,True),("wiki_valid_noise",wiki,True,True))}
    generation={}
    # Same prompts and seeds across each intervention. No decoding constraint.
    for mode in ("adaptive2048","context_newton","trajectory_long","newton_then_trajectory","trajectory_then_newton","joint_experiential"):
        model.mode=mode
        generation[mode]=[sample(model,prompt,seed,32,1.) for prompt,seed in (
            ("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904))]
        for row in generation[mode]:
            raw=bytes.fromhex(row["generated_hex"])
            row["printable_ascii_fraction"]=sum(32<=v<=126 or v in (9,10,13) for v in raw)/len(raw)
        print("GENERATION",mode,json.dumps(generation[mode]),flush=True)
    assert fingerprint(model.state_dict())==initial
    interaction={}
    for panel,v in results.items():
        m={k:r['bits_per_8bits'] for k,r in v['metrics'].items()}
        interaction[panel]={k:m[k]-m['context_newton']-m['trajectory_long']+m['adaptive2048'] for k in ('newton_then_trajectory','trajectory_then_newton','joint_experiential')}
    report=dict(scale=a.scale,training_bits=0,interaction_bpb=interaction,parent_run=48723070902,persistent_run=48834382920,
         parent_sha256=original,delta_sha256=delta_hashes,dev_sha256=dh,wiki_valid_sha256=wh,
         checks=checks,operator_check=True,results=results,generation=generation,weights_unchanged=True,
         seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
