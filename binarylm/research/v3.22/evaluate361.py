"""Matched v3.60 integration benchmark: v3.40, v3.56 control and recovery."""
import argparse,json,math,time,resource
from pathlib import Path
import numpy as np
import torch
from consolidated353 import ConsolidatedField,operator_check
from multi361 import MultiTransfer,operator_check as router_check
from selective360 import SelectiveTransfer
from transfer358 import acquire,fresh_query
from evaluate358 import TRAIN,LENGTH,load_span,evidence_hash,check_transfer
from evaluate353 import MATURE,digest,protected_snapshot
from evaluate349 import load_interface,check
from train343 import PARENT,WIKI_VALID
from train337_wide import rawbits
from train295 import gaps
from train341_native import sha
from continue339 import fingerprint
from audit338 import clone_state

EXPECTED={50:{"control":"cf34f93aefc800e15859d908099d37a965a40f52de12326959f976a94cf94fa7","recovery":"5b5ff1d2bf5d3ee3518480bd716267d7f9152efdd88fb8b5fa4663d475a9a7c6"},128:{"control":"35e654a3ec538c4d7d1020b98a7d619f51da75d650624efbf7b1393c5386213c","recovery":"ffda282cce2341b285f64aeb1f40b0c112124357760f970f59bad9dc7af8fb4b"}}
LEGACY_TRAIN="a39ec970a0894c63a226c2ddcc797b7a4c0765d1460dcc10300be6c9224194af"
LOG2=math.log(2)

def state_hash(s):
    return digest((tuple(protected_snapshot((None,None,q)) for q in s[1]),s[2],s[3],s[4][0],s[4][1][:2]))

@torch.no_grad()
def verify(model,b):
    parent=model.parent;parent.generated=False;parent.mode="protected_composed"
    model.generated=False;model.mode="contextual5"
    _,s=model(b,None);laws={k:v.clone() for k,v in model.last_laws.items()}
    ref=SelectiveTransfer(parent,model.prime);ref.mode="adaptive";p,_=ref(b,None)
    d=max(float((ref.last_laws[k]-laws[k]).abs().max()) for k in ("native","cold","wiki","adaptive"))
    alt=b.clone();alt[:,64:]^=1
    model(alt,None);other=dict(model.last_laws)
    _,st=model(b[:,:64],None);first=dict(model.last_laws)
    model(b[:,64:],st);last=dict(model.last_laws)
    checks={k:dict(causal=float((v[:,:65]-other[k][:,:65]).abs().max()),
        split=float((v-torch.cat((first[k],last[k]),1)).abs().max()),
        norm=float((v.exp().sum(-1)-1).abs().max())) for k,v in laws.items()}
    assert d<5e-5 and all(v["causal"]<5e-5 and v["split"]<5e-4 and v["norm"]<5e-5 for v in checks.values()),(d,checks)
    before=state_hash(s);model.generated=True
    try:
        _,u=model(b,s)
        assert state_hash(u)==before
    finally:model.generated=False
    return dict(parent_delta=d,arms=checks,generated_state_unchanged=True)

@torch.no_grad()
def evaluate(model,data,chunk,length,noisy,external):
    rows=[];model.generated=False
    for j,frac in enumerate((1,3) if external else (0,2)):
        off=((len(data)-length)*frac//4)//8*8
        a=gaps(data,off,length,np.random.default_rng(34510+j)) if noisy else data[off:off+length]
        x=torch.tensor(a,dtype=torch.long)[None];s=None
        loss=np.zeros((4,len(model.names)));hits=loss.copy();all8=loss.copy()
        weights=np.zeros((4,5));sources=np.zeros((4,3))
        for i in range(0,length,chunk):
            b=x[:,i:i+chunk];_,s=model(b,s)
            q=min(3,4*i//length)
            for k,name in enumerate(model.names):
                lp=model.last_laws[name]
                loss[q,k]+=float(-lp.gather(-1,b[...,None]).sum()/LOG2)
                right=lp.argmax(-1)==b
                hits[q,k]+=int(right.sum());all8[q,k]+=int(right.reshape(-1,8).all(-1).sum())
            weights[q]+=model.last_weights*chunk
            for k,src in enumerate(model.last_sources):sources[q,k]+=int(np.count_nonzero((src>=0)&(src<LENGTH)))
        rows.append(dict(offset=off,bits=length,metrics={name:dict(bits_per_8bits=float(8*loss[:,k].sum()/length),
            bit_accuracy=float(hits[:,k].sum()/length),all8_correct=float(8*all8[:,k].sum()/length),
            quartile_bpb=(32*loss[:,k]/length).tolist()) for k,name in enumerate(model.names)},
            quartile_weights=(4*weights/length).tolist(),transferred_source_fraction=(sources.sum(0)/length).tolist()))
        print("SEGMENT",external,noisy,j,json.dumps(rows[-1]),flush=True)
    return dict(rows=rows,metrics={k:{m:float(np.mean([r["metrics"][k][m] for r in rows]))
        for m in ("bits_per_8bits","bit_accuracy","all8_correct")} for k in model.names})

@torch.no_grad()
def sample(model,prompt,seed,length=32):
    model.generated=False
    b=torch.tensor(np.unpackbits(np.frombuffer(prompt.encode(),np.uint8)),dtype=torch.long)[None]
    s=None
    for i in range(0,b.shape[1],256):_,s=model(b[:,i:i+256],s)
    before=state_hash(s);rng=torch.Generator().manual_seed(seed);bits=[]
    model.generated=True
    try:
        for _ in range(length):
            b=torch.zeros(1,8,dtype=torch.long);laws=[]
            for t in range(8):
                lp=model(b,clone_state(s))[0][0,t]
                bit=int(torch.multinomial(lp.softmax(-1),1,generator=rng))
                b[0,t]=bit;bits.append(bit);laws.append(lp)
            lp,s=model(b,s)
            assert float((lp[0]-torch.stack(laws)).abs().max())<5e-4
        assert state_hash(s)==before
    finally:model.generated=False
    out=np.packbits(np.asarray(bits,np.uint8)).tobytes()
    try:out.decode("utf8");valid=True
    except UnicodeDecodeError:valid=False
    grams=[out[i:i+4] for i in range(len(out)-3)]
    return dict(prompt=prompt,seed=seed,temperature=1.,generated_hex=out.hex(),decoded_utf8=out.decode("utf8",errors="replace"),
        valid_utf8=valid,printable_ascii_fraction=sum(32<=v<=126 or v in (9,10,13) for v in out)/len(out),
        repeated_4gram_fraction=1-len(set(grams))/max(1,len(grams)))

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","residual","posterior","dev","wiki-train","legacy-train","wiki-valid","out","prime-out"):p.add_argument("--"+k,required=True)
    p.add_argument("--lineage",choices=("control","recovery"),required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--eval-bits",type=int,default=65536)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(36001)
    assert a.chunk%8==0 and a.eval_bits%(4*a.chunk)==0 and LENGTH%a.chunk==0
    start=time.monotonic();assert operator_check() and router_check()
    dev,dh=rawbits(a.dev);wiki,wh=rawbits(a.wiki_valid)
    assert wh==WIKI_VALID and sha(a.wiki_train)==TRAIN and sha(a.legacy_train)==LEGACY_TRAIN
    parent=ConsolidatedField(a.scale)
    q=torch.load(a.parent,map_location="cpu",weights_only=True);pm=q["metadata"]
    assert pm["scale"]==a.scale and pm["version"]=="3.56" and pm["mode"]==a.lineage
    assert pm["train_sha256"]==TRAIN and pm["parent_weights_sha256"]==MATURE[a.scale]
    assert pm["training_offset_bits"]==8000000 and pm["training_bits"]==524288
    parent.residual.trunk.load_state_dict(q["weights"],strict=True);del q
    original=fingerprint(parent.residual.trunk.state_dict());assert original==EXPECTED[a.scale][a.lineage]
    hashes={mode:load_interface(getattr(parent,mode),getattr(a,mode),a.scale,mode,PARENT[a.scale],LEGACY_TRAIN) for mode in ("residual","posterior")}
    parent.sync_interfaces();parent.eval();initial=fingerprint(parent.state_dict())
    parent.mode="protected_composed"
    probe=torch.tensor(dev[:128],dtype=torch.long)[None]
    parent_checks=check(parent,probe)
    offsets=(16000000,32000000,6800000)
    paths=(a.wiki_train,a.wiki_train,a.legacy_train)
    primes=tuple(acquire(parent,load_span(path,offset,LENGTH),a.chunk) for path,offset in zip(paths,offsets))
    original_prime=tuple(evidence_hash(p) for p in primes)
    transfer_checks=[check_transfer(parent,p,probe) for p in primes]
    # Serialize ndarray leaves as tensors with explicit provenance; this
    # is evidence data, not a new trained neural checkpoint.
    def pack(v):
        if isinstance(v,np.ndarray):return {"array":torch.from_numpy(v.copy())}
        if isinstance(v,tuple):return tuple(pack(q) for q in v)
        return v
    def unpack(v):
        if isinstance(v,dict) and set(v)=={"array"}:return v["array"].numpy().copy()
        if isinstance(v,tuple):return tuple(unpack(q) for q in v)
        return v
    Path(a.prime_out).parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(scale=a.scale,lineage=a.lineage,parent_sha256=original,interface_hashes=hashes,
        source_sha256=(TRAIN,TRAIN,LEGACY_TRAIN),offsets=offsets,source_bits=LENGTH,
        hashes=original_prime,primes=pack(primes)),a.prime_out)
    reload=torch.load(a.prime_out,map_location="cpu",weights_only=True)
    assert tuple(evidence_hash(p) for p in unpack(reload["primes"]))==original_prime
    model=MultiTransfer(parent,primes);model.eval()
    checks=verify(model,probe)
    print("SELECTIVE_PREFLIGHT_PASS",json.dumps(checks),flush=True)
    results={name:evaluate(model,data,a.chunk,a.eval_bits,noisy,external) for name,data,noisy,external in (
        ("dev_clean",dev,False,False),("dev_noise",dev,True,False),("wiki_valid_clean",wiki,False,True),("wiki_valid_noise",wiki,True,True))}
    generation={}
    for name in ("native","adaptive","global5","contextual5"):
        model.mode=name
        generation[name]=[sample(model,prompt,seed) for prompt,seed in (
            ("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904),
            ("A man walked ",35605),("The world is ",35606),("One day, ",35607),("I would like ",35608))]
        print("GENERATION",name,json.dumps(generation[name]),flush=True)
    assert tuple(evidence_hash(p) for p in primes)==original_prime and fingerprint(parent.state_dict())==initial
    report=dict(scale=a.scale,lineage=a.lineage,training_bits=0,acquisition_bits=3*LENGTH,acquisition_offsets=offsets,
        acquisition_hash=original_prime,parent_sha256=original,interface_hashes=hashes,parent_checks=parent_checks,
        checks=checks,transfer_checks=transfer_checks,results=results,generation=generation,
        parent_unchanged=True,prime_unchanged=True,seconds=time.monotonic()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
