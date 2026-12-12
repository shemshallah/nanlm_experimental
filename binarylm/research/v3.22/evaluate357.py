"""Full-size consolidation, explicit checkpoint transfer, and provenance tests."""
import argparse,json,math,time,resource
from pathlib import Path
import numpy as np
import torch
from geometric357 import GeometricField,operator_check
from evaluate349 import load_interface,check
from train343 import PARENT,WIKI_VALID
from train337_wide import rawbits
from train295 import gaps
from continue339 import fingerprint
from audit338 import clone_state

MATURE={50:"276b8b1c32f212c4e4f5e841adad50d76801f69fc9e6aeaec9133d9b3d16327f",128:"2b90b0662b6ffd47ea583331ddccee8522e3c94f42f397acb61e5069a50b1a95"}
LOG2=math.log(2)

def protected_snapshot(s):
    rm,pm,h,c,t,n=s[2]
    # Persistent evidence tables/tags, arbitration history, Newton
    # weights/covariances, verified trajectory arrays and evidence count.
    return (rm[1],pm[1],h,c[2],c[3],n[2],n[3],tuple((q[0][1],q[2],q[3],q[4],q[5],q[8]) for q in t),tuple(tuple((q[0][1],q[1],q[2],q[3],q[4],q[5],q[7]) for q in k) for k in s[3:5]),s[5][2:],s[6][2:])

def digest(s):
    # The inherited fingerprint handles tensors but not numpy arrays:
    # convert array leaves to tensors, preserving shape and dtype.
    def conv(q):
        if isinstance(q,np.ndarray):return torch.from_numpy(q.copy())
        if isinstance(q,np.generic):return q.item()
        if isinstance(q,(tuple,list)):return tuple(conv(v) for v in q)
        return q
    return fingerprint(conv(s))

def parity(model):
    pairs=(("adaptive2048","protected_adaptive"),("context_newton","protected_context"),
           ("trajectory_long","protected_trajectory"),("trajectory_then_newton","protected_composed"))
    return {a:float((model.last_laws[a]-model.last_laws[b]).abs().max()) for a,b in pairs}

@torch.no_grad()
def evaluate(model,data,chunk,length,noisy,external):
    rows=[]
    for j,frac in enumerate((1,3) if external else (0,2)):
        off=((len(data)-length)*frac//4)//8*8
        arr=gaps(data,off,length,np.random.default_rng(34510+j)) if noisy else data[off:off+length]
        x=torch.tensor(arr,dtype=torch.long)[None];s=None;model.generated=False
        sums=np.zeros(len(model.names));hits=sums.copy();byte=sums.copy()
        worst=0.;geo=np.zeros((2,4))
        for i in range(0,length,chunk):
            b=x[:,i:i+chunk];_,s=model(b,s)
            worst=max(worst,max(parity(model).values()))
            geo+=np.asarray(model.last_geometric).sum(1)
            for a,k in enumerate(model.names):
                lp=model.last_laws[k]
                sums[a]+=float(-lp.gather(-1,b[...,None]).sum()/LOG2)
                right=lp.argmax(-1)==b
                hits[a]+=int(right.sum());byte[a]+=int(right.reshape(-1,8).all(-1).sum())
        assert worst<5e-4,("all-observed parity",worst)
        rows.append(dict(offset=off,bits=length,parity=worst,geometric_support=(geo[:,0]/length).tolist(),geometric_conditional=(geo[:,1:]/np.maximum(geo[:,:1],1.)).tolist(),metrics={k:dict(bits_per_8bits=float(8*sums[a]/length),bit_accuracy=float(hits[a]/length),all8_correct=float(8*byte[a]/length)) for a,k in enumerate(model.names)}))
        print("SEGMENT",external,noisy,j,json.dumps(rows[-1]),flush=True)
    return dict(rows=rows,metrics={k:{m:float(np.mean([r["metrics"][k][m] for r in rows])) for m in ("bits_per_8bits","bit_accuracy","all8_correct")} for k in model.names})

@torch.no_grad()
def mixed(model,data,chunk):
    warm=16384;branch=16384;future=16384;off=(len(data)//4)//8*8
    x=torch.tensor(data[off:off+warm+future],dtype=torch.long)[None]
    fake=torch.tensor(np.random.default_rng(35121).integers(0,2,size=(1,branch)),dtype=torch.long)
    s=None;model.generated=False
    for i in range(0,warm,chunk):_,s=model(x[:,i:i+chunk],s)
    before=digest(protected_snapshot(s));model.generated=True
    try:
        for i in range(0,branch,chunk):
            _,s=model(fake[:,i:i+chunk],s)
            assert not np.any(model.last_sources>=warm)
            assert all(not np.any(j>=warm) for j in model.last_geo_sources)
        assert digest(protected_snapshot(s))==before
    finally:model.generated=False
    names=("native","adaptive2048","trajectory_then_newton","protected_adaptive","protected_composed","exact_composed","tolerant_composed")
    totals={k:0. for k in names}
    for i in range(0,future,chunk):
        b=x[:,warm+i:warm+i+chunk];_,s=model(b,s)
        for k in names:totals[k]+=float(-model.last_laws[k].gather(-1,b[...,None]).sum()/LOG2)
    return dict(warm_bits=warm,hypothetical_bits=branch,followup_bits=future,protected_state_unchanged=True,followup_bpb={k:v*8/future for k,v in totals.items()})

@torch.no_grad()
def sample(model,prompt,seed,length=32):
    b=torch.tensor(np.unpackbits(np.frombuffer(prompt.encode(),np.uint8)),dtype=torch.long)[None]
    s=None;model.generated=False
    for i in range(0,b.shape[1],256):_,s=model(b[:,i:i+256],s)
    initial=digest(protected_snapshot(s));rng=torch.Generator().manual_seed(seed)
    bits=[];model.generated=True
    try:
        for _ in range(length):
            block=torch.zeros(1,8,dtype=torch.long);laws=[]
            for t in range(8):
                lp=model(block,clone_state(s))[0][0,t].float()
                bit=int(torch.multinomial(lp.softmax(-1),1,generator=rng))
                block[0,t]=bit;bits.append(bit);laws.append(lp)
            lp,s=model(block,s)
            assert float((lp[0]-torch.stack(laws)).abs().max())<5e-4
        assert digest(protected_snapshot(s))==initial
    finally:model.generated=False
    out=np.packbits(np.asarray(bits,np.uint8)).tobytes()
    try:out.decode("utf8");valid=True
    except UnicodeDecodeError:valid=False
    grams=[out[i:i+4] for i in range(len(out)-3)]
    return dict(prompt=prompt,seed=seed,temperature=1.,generated_hex=out.hex(),decoded_utf8=out.decode("utf8",errors="replace"),valid_utf8=valid,printable_ascii_fraction=sum(32<=v<=126 or v in (9,10,13) for v in out)/len(out),repeated_4gram_fraction=1-len(set(grams))/max(1,len(grams)))

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","residual","posterior","dev","wiki-valid","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--lineage",choices=("339","340"),required=True)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--eval-bits",type=int,default=65536)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(35301)
    assert a.chunk%8==0 and a.eval_bits%a.chunk==0 and 16384%a.chunk==0
    start=time.monotonic();assert operator_check()
    dev,dh=rawbits(a.dev);wiki,wh=rawbits(a.wiki_valid);assert wh==WIKI_VALID
    model=GeometricField(a.scale)
    payload=torch.load(a.parent,map_location="cpu",weights_only=True);pm=payload["metadata"]
    assert pm["scale"]==a.scale and pm["dev_sha256"]==dh
    model.residual.trunk.load_state_dict(payload["weights"],strict=True)
    original=fingerprint(model.residual.trunk.state_dict());del payload
    assert original==(PARENT if a.lineage=="339" else MATURE)[a.scale]
    # Old interface provenance always checked against original v3.39,
    # even for intentional transfer to the more-trained v3.40 weights.
    hashes={mode:load_interface(getattr(model,mode),getattr(a,mode),a.scale,mode,PARENT[a.scale],pm["train_sha256"]) for mode in ("residual","posterior")}
    model.sync_interfaces();model.eval();initial=fingerprint(model.state_dict())
    checks=check(model,torch.tensor(dev[:128],dtype=torch.long)[None])
    results={name:evaluate(model,data,a.chunk,a.eval_bits,noisy,external) for name,data,noisy,external in (
      ("dev_clean",dev,False,False),("dev_noise",dev,True,False),("wiki_valid_clean",wiki,False,True),("wiki_valid_noise",wiki,True,True))}
    branch=mixed(model,wiki,a.chunk)
    print("MIXED",json.dumps(branch),flush=True)
    generation={}
    for mode in ("protected_composed","exact_composed","tolerant_composed"):
        model.mode=mode
        generation[mode]=[sample(model,prompt,seed) for prompt,seed in (("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904))]
        print("GENERATION",mode,json.dumps(generation[mode]),flush=True)
    assert fingerprint(model.state_dict())==initial
    report=dict(scale=a.scale,lineage=a.lineage,transferred_interfaces=a.lineage=="340",parent_sha256=original,delta_sha256=hashes,checks=checks,operator_check=True,results=results,mixed=branch,generation=generation,weights_unchanged=True,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
