"""Full-size acquisition-transfer benchmark on disjoint training text."""
import argparse,json,math,time,resource,hashlib
from pathlib import Path
import numpy as np
import torch
from consolidated353 import ConsolidatedField,operator_check
from transfer358 import acquire,fresh_query
from evaluate353 import MATURE,protected_snapshot,digest
from evaluate349 import load_interface,check
from train343 import PARENT,WIKI_VALID
from train337_wide import rawbits
from train295 import gaps
from continue339 import fingerprint
from train341_native import sha
from audit338 import clone_state

TRAIN="654bc80019123bc43d7438bf067061cefb6c9f5136d0aa4d74a72dee5198ee41"
LEGACY="a39ec970a0894c63a226c2ddcc797b7a4c0765d1460dcc10300be6c9224194af"
LOG2=math.log(2)
LENGTH=262144

def load_span(path,offset,length):
    assert offset%8==length%8==0
    data=np.memmap(path,mode="r",dtype=np.uint8)
    assert offset+length<=len(data)*8
    return torch.tensor(np.unpackbits(data[offset//8:(offset+length)//8]),dtype=torch.long)[None]

def evidence_hash(p):
    return digest(protected_snapshot((None,None,p)))

@torch.no_grad()
def check_transfer(model,p,x):
    s=fresh_query(p);rm,pm,h,c,t,n=s[2]
    assert s[:2]==(None,None)
    for v in (rm,pm):
        assert v[2:]==(0,0) and torch.count_nonzero(v[0])==0
    for v in (c,n):
        assert torch.count_nonzero(v[0])==torch.count_nonzero(v[1])==0
    for q in t:
        assert q[0][0]==q[0][2]==q[0][3]==q[0][4]==0
        assert q[0][1]==LENGTH and np.all(q[6]==-1)
    before=evidence_hash(p);assert evidence_hash(s[2])==before
    model.generated=False
    lp,_=model(x,s);native=model.last_laws["native"].clone()
    flip=x.clone();flip[:,64:]^=1
    q,_=model(flip,s)
    a,st=model(x[:,:64],s);b,_=model(x[:,64:],st)
    model(x,None);d=float((native-model.last_laws["native"]).abs().max())
    checks=dict(native_delta=d,causal=float((lp[:,:65]-q[:,:65]).abs().max()),
                split=float((lp-torch.cat((a,b),1)).abs().max()),norm=float((lp.exp().sum(-1)-1).abs().max()))
    assert checks["native_delta"]==0 and checks["causal"]<5e-5 and checks["split"]<5e-4 and checks["norm"]<5e-5,checks
    assert evidence_hash(p)==before
    model.generated=True
    try:
        _,st=model(x,s)
        assert evidence_hash(st[2])==before
        assert np.all(model.last_sources<LENGTH)
    finally:model.generated=False
    return checks

@torch.no_grad()
def evaluate(model,data,chunk,length,noisy,external,primed):
    rows=[]
    for j,frac in enumerate((1,3) if external else (0,2)):
        off=((len(data)-length)*frac//4)//8*8
        arr=gaps(data,off,length,np.random.default_rng(34510+j)) if noisy else data[off:off+length]
        x=torch.tensor(arr,dtype=torch.long)[None]
        result={};native_reference=None
        for key,prime in primed.items():
            s=fresh_query(prime);model.generated=False;model.mode="protected_composed"
            sums=np.zeros(4);hits=np.zeros(4);all8=np.zeros(4);support=0;prior_sources=0
            natives=[]
            for i in range(0,length,chunk):
                b=x[:,i:i+chunk];lp,s=model(b,s)
                n=model.last_laws["native"]
                # Native recurrence must be identical regardless of transferred evidence.
                if native_reference is None:natives.append(n.clone())
                else:assert torch.equal(n,native_reference[i//chunk])
                q=min(3,4*i//length)
                sums[q]+=float(-lp.gather(-1,b[...,None]).sum()/LOG2)
                right=lp.argmax(-1)==b
                hits[q]+=int(right.sum());all8[q]+=int(right.reshape(-1,8).all(-1).sum())
                src=model.last_sources
                support+=int(np.count_nonzero(src>=0))
                if prime is not None:prior_sources+=int(np.count_nonzero((src>=0)&(src<LENGTH)))
            if native_reference is None:native_reference=natives
            result[key]=dict(bits_per_8bits=float(8*sums.sum()/length),bit_accuracy=float(hits.sum()/length),
                all8_correct=float(8*all8.sum()/length),quartile_bpb=(32*sums/length).tolist(),
                trajectory_support=support/length,transferred_source_fraction=prior_sources/length)
        rows.append(dict(offset=off,bits=length,metrics=result))
        print("SEGMENT",external,noisy,j,json.dumps(rows[-1]),flush=True)
    return dict(rows=rows,metrics={k:{m:float(np.mean([r["metrics"][k][m] for r in rows])) for m in
        ("bits_per_8bits","bit_accuracy","all8_correct","trajectory_support","transferred_source_fraction")} for k in primed})

@torch.no_grad()
def sample(model,prompt,seed,prime,length=32):
    model.mode="protected_composed";model.generated=False
    b=torch.tensor(np.unpackbits(np.frombuffer(prompt.encode(),np.uint8)),dtype=torch.long)[None]
    s=fresh_query(prime)
    for i in range(0,b.shape[1],256):_,s=model(b[:,i:i+256],s)
    before=evidence_hash(s[2]);rng=torch.Generator().manual_seed(seed)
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
        assert evidence_hash(s[2])==before
    finally:model.generated=False
    out=np.packbits(np.asarray(bits,np.uint8)).tobytes()
    try:out.decode("utf8");valid=True
    except UnicodeDecodeError:valid=False
    grams=[out[i:i+4] for i in range(len(out)-3)]
    return dict(prompt=prompt,seed=seed,temperature=1.,generated_hex=out.hex(),decoded_utf8=out.decode("utf8",errors="replace"),valid_utf8=valid,
       printable_ascii_fraction=sum(32<=v<=126 or v in (9,10,13) for v in out)/len(out),repeated_4gram_fraction=1-len(set(grams))/max(1,len(grams)))

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","residual","posterior","dev","legacy-train","wiki-train","wiki-valid","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--eval-bits",type=int,default=65536)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(35801)
    assert a.chunk%8==0 and LENGTH%a.chunk==0 and a.eval_bits%(4*a.chunk)==0
    start=time.monotonic();assert operator_check()
    dev,dh=rawbits(a.dev);wiki,wh=rawbits(a.wiki_valid)
    assert wh==WIKI_VALID and sha(a.wiki_train)==TRAIN and sha(a.legacy_train)==LEGACY
    model=ConsolidatedField(a.scale)
    payload=torch.load(a.parent,map_location="cpu",weights_only=True);pm=payload["metadata"]
    assert pm["scale"]==a.scale and pm["dev_sha256"]==dh and pm["cumulative_training_bits"]==4194304
    model.residual.trunk.load_state_dict(payload["weights"],strict=True)
    original=fingerprint(model.residual.trunk.state_dict());del payload
    assert original==MATURE[a.scale]
    hashes={mode:load_interface(getattr(model,mode),getattr(a,mode),a.scale,mode,PARENT[a.scale],pm["train_sha256"]) for mode in ("residual","posterior")}
    model.sync_interfaces();model.eval();initial=fingerprint(model.state_dict())
    model.mode="protected_composed"
    checks=check(model,torch.tensor(dev[:128],dtype=torch.long)[None])
    # Wiki acquisition disjoint from v3.56's reserved training span;
    # legacy acquisition in training split, not validation.
    offsets={"legacy":6800000,"wiki":16000000}
    primed={"cold":None}
    prime_hash={};transfer_checks={}
    for name,path in (("legacy",a.legacy_train),("wiki",a.wiki_train)):
        x=load_span(path,offsets[name],LENGTH)
        primed[name]=acquire(model,x,a.chunk)
        prime_hash[name]=evidence_hash(primed[name])
        transfer_checks[name]=check_transfer(model,primed[name],torch.tensor(dev[:128],dtype=torch.long)[None])
        print("ACQUIRED",name,LENGTH,prime_hash[name],transfer_checks[name],flush=True)
    results={name:evaluate(model,data,a.chunk,a.eval_bits,noisy,external,primed) for name,data,noisy,external in (
        ("dev_clean",dev,False,False),("dev_noise",dev,True,False),("wiki_valid_clean",wiki,False,True),("wiki_valid_noise",wiki,True,True))}
    generation={}
    for name,prime in primed.items():
        generation[name]=[sample(model,prompt,seed,prime) for prompt,seed in (
            ("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904),
            ("A man walked ",35605),("The world is ",35606),("One day, ",35607),("I would like ",35608))]
        print("GENERATION",name,json.dumps(generation[name]),flush=True)
    assert all(evidence_hash(primed[k])==v for k,v in prime_hash.items())
    assert fingerprint(model.state_dict())==initial
    report=dict(scale=a.scale,training_bits=0,acquisition_bits=LENGTH,acquisition_offsets=offsets,acquisition_hash=prime_hash,
        parent_sha256=original,delta_sha256=hashes,checks=checks,transfer_checks=transfer_checks,
        results=results,generation=generation,weights_unchanged=True,source_snapshots_unchanged=True,
        seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
