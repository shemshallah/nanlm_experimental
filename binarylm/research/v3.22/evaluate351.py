"""v3.51: full-size evidence protection and matched generation audit."""
import argparse,json,math,time,hashlib,resource
from pathlib import Path
import numpy as np
import torch
from evidence351 import EvidenceField,operator_check
from train343 import WIKI_VALID,PARENT
from train337_wide import rawbits
from continue339 import fingerprint
from train295 import gaps
from audit338 import clone_state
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
        weights=np.zeros((2,3))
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
        rows.append(dict(offset=off,bits=length,
            metrics={k:dict(bits_per_bit=float(sums[:,a].sum()/length),
                bits_per_8bits=float(8*sums[:,a].sum()/length),
                bit_accuracy=float(hits[:,a].sum()/length),
                all8_correct=float(8*byte[:,a].sum()/length),
                quartiles=(sums[:,a]/(length/4)).tolist()) for a,k in enumerate(names)},
            mean_weights=(weights/(length//chunk)).tolist()))
        print("SEGMENT",external,noisy,j,json.dumps(rows[-1]),flush=True)
    return dict(rows=rows,bits=2*length,metrics={k:{m:float(np.mean([r["metrics"][k][m] for r in rows])) for m in ("bits_per_bit","bits_per_8bits","bit_accuracy","all8_correct")} for k in model.names})

@torch.no_grad()
def sample_evidence(model,prompt,seed,bytes_out):
    raw=prompt.encode("utf-8")
    bits=torch.tensor(np.unpackbits(np.frombuffer(raw,np.uint8)),dtype=torch.long)[None]
    state=None;model.generated=False
    for i in range(0,bits.shape[1],256):
        _,state=model(bits[:,i:i+256],state)
    trusted=state[3][0]
    start=int(trusted[0][1]);rng=torch.Generator().manual_seed(seed)
    generated=[];model.generated=True
    try:
        for _ in range(bytes_out):
            block=torch.zeros(1,8,dtype=torch.long);forecasts=[]
            for t in range(8):
                law=model(block,clone_state(state))[0][0,t].float()
                bit=int(torch.multinomial(law.exp(),1,generator=rng))
                forecasts.append(law);block[0,t]=bit;generated.append(bit)
            law,state=model(block,state)
            assert float((law[0]-torch.stack(forecasts)).abs().max())<5e-4
        assert int(state[3][0][0][1])==start
        assert int(state[2][0][0][1])==start+8*bytes_out
        assert all(np.array_equal(trusted[i],state[3][0][i]) for i in (2,3,4,5,8))
    finally:model.generated=False
    out=np.packbits(np.asarray(generated,np.uint8)).tobytes()
    text=out.decode("utf-8",errors="replace")
    try:out.decode("utf-8");valid=True
    except UnicodeDecodeError:valid=False
    grams=[out[i:i+4] for i in range(len(out)-3)]
    return dict(prompt=prompt,seed=seed,temperature=1.,generated_hex=out.hex(),
        decoded_utf8=text,valid_utf8=valid,generated_bits=len(generated),
        repeated_4gram_fraction=1-len(set(grams))/max(1,len(grams)),
        verified_source_bits=start,protected_new_evidence=0,unprotected_new_evidence=8*bytes_out)

@torch.no_grad()
def mixed_audit(model,data,chunk):
    # Same externally supplied hypothetical bits for all arms, not separate
    # sampled rollouts. Then observe the same genuine continuation.
    off=(len(data)//8)*2 # byte alignment
    off=off//8*8
    warm=16384;branch=16384;future=16384
    x=torch.tensor(data[off:off+warm+future],dtype=torch.long)[None]
    assert x.shape[1]==warm+future
    rng=np.random.default_rng(35121)
    fake=torch.tensor(rng.integers(0,2,size=(1,branch)),dtype=torch.long)
    s=None;model.generated=False
    for i in range(0,warm,chunk):_,s=model(x[:,i:i+chunk],s)
    trusted=s[3][0]
    warm_laws=dict(model.last_laws)
    assert (warm_laws["evidence_unprotected"]-warm_laws["evidence_protected"]).abs().max()==0
    selected=0;selected_fake=0
    model.generated=True
    try:
        for i in range(0,branch,chunk):
            _,s=model(fake[:,i:i+chunk],s)
            us,ps,ui,pi=model.last_evidence
            selected+=int(np.count_nonzero(ui>=0))
            selected_fake+=int(np.count_nonzero(ui>=warm))
            assert not np.any(pi>=warm)
        assert all(np.array_equal(trusted[i],s[3][0][i]) for i in (2,3,4,5,8))
        assert int(s[3][0][0][1])==warm and int(s[2][0][0][1])==warm+branch
    finally:model.generated=False
    names=("adaptive2048","trajectory_long","evidence_unprotected","evidence_protected")
    totals={k:0. for k in names}
    first={k:0. for k in names}
    for i in range(0,future,chunk):
        b=x[:,warm+i:warm+i+chunk];_,s=model(b,s)
        for k in names:
            loss=float(-model.last_laws[k].gather(-1,b[...,None]).sum()/LOG2)
            totals[k]+=loss
            if i<4096:first[k]+=loss
    return dict(offset=off,warm_bits=warm,hypothetical_bits=branch,followup_bits=future,
        protected_new_source_bits=0,unprotected_new_source_bits=branch,
        unprotected_retrievals=selected,unprotected_hypothetical_retrievals=selected_fake,
        protected_hypothetical_retrievals=0,
        followup_bpb={k:v/future*8 for k,v in totals.items()},
        first4096_bpb={k:v/4096*8 for k,v in first.items()},
        evidence_arrays_unchanged=True)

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
    model=EvidenceField(a.scale)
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
    results={name:evaluate(model,data,a.chunk,a.eval_bits,noisy,external) for name,data,noisy,external in (
       ("dev_clean",dev,False,False),("dev_noise",dev,True,False),
       ("wiki_valid_clean",wiki,False,True),("wiki_valid_noise",wiki,True,True))}
    mixed=mixed_audit(model,wiki,a.chunk)
    generation={}
    # Same prompts and seeds across each intervention. No decoding constraint.
    for mode in ("adaptive2048","trajectory_long","evidence_unprotected","evidence_protected"):
        model.mode=mode
        generation[mode]=[sample_evidence(model,prompt,seed,32) for prompt,seed in (
            ("The meaning of ",34501),("There was a time when ",34502),("The history of ",35103),("In the beginning, ",35104))]
        for row in generation[mode]:
            raw=bytes.fromhex(row["generated_hex"])
            row["printable_ascii_fraction"]=sum(32<=v<=126 or v in (9,10,13) for v in raw)/len(raw)
        print("GENERATION",mode,json.dumps(generation[mode]),flush=True)
    assert fingerprint(model.state_dict())==initial
    report=dict(scale=a.scale,training_bits=0,parent_run=48723070902,persistent_run=48834382920,
         parent_sha256=original,delta_sha256=delta_hashes,dev_sha256=dh,wiki_valid_sha256=wh,
         checks=checks,results=results,generation=generation,mixed_evidence=mixed,weights_unchanged=True,
         seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
