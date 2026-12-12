"""v3.63: 64M vs 512M evidence; protect general-domain prediction."""
import argparse,hashlib,json,math,time,resource
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from promoted361 import load
from promoted362 import acquire64,load_calibrator,HASHES,Promoted362
from extended363 import ExtendedEvidence,router_check
from evaluate353 import digest
from large362 import initialize,acquire_bits,read,operator_check,Calibration,SLOTS
from evaluate361 import state_hash
from evaluate358 import TRAIN
from train343 import WIKI_VALID
from train337_wide import rawbits
from train341_native import sha
from train295 import gaps
from continue339 import fingerprint
from audit338 import clone_state

SMALL=67108864
LARGE=536870912
OFFSET=64000000
EXT_OFFSET=160000000
ACQUISITION_CHUNK=8388608
CAL_OFFSET=140000000
CAL_BITS=65536
LOG2=math.log(2)

def span(path,offset,length):
    assert offset%8==length%8==0
    raw=np.memmap(path,mode="r",dtype=np.uint8)
    assert offset+length<=len(raw)*8
    return np.unpackbits(raw[offset//8:(offset+length)//8])

def dict_hash(tables):
    h=hashlib.sha256()
    for v in tables:h.update(memoryview(v).cast("B"))
    return h.hexdigest()

@torch.no_grad()
def calibration_data(parent,small,large,x,chunk):
    st=q1=q2=None;ps=[];fs=[];gs=[]
    parent.mode="contextual5";parent.generated=False
    for i in range(0,x.shape[1],chunk):
        b=x[:,i:i+chunk];p,st=parent(b,st)
        f,_,q1=read(b,small,q1);g,_,q2=read(b,large,q2)
        ps.append(p);fs.append(f);gs.append(g)
    return torch.cat(ps,1),torch.cat(fs,1),torch.cat(gs,1)

def fit(f,p,x):
    torch.manual_seed(36201);m=Calibration()
    opt=torch.optim.LBFGS(m.parameters(),lr=.5,max_iter=40,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(set_to_none=True)
        lp=m(f,p);loss=-lp.gather(-1,x[...,None]).mean()
        loss=loss+.001*sum(v.square().mean() for v in m.parameters())
        loss.backward();return loss
    opt.step(closure);m.eval()
    with torch.no_grad():bpb=float(-m(f,p).gather(-1,x[...,None]).mean()*8/LOG2)
    return m,bpb

@torch.no_grad()
def protected_hash(s):
    return digest((state_hash(s[0]),s[3],s[4][0],s[4][1][:2]))

@torch.no_grad()
def verify(model,x):
    model.generated=False;model.mode="calibrated_large"
    p,s=model(x,None);laws={k:v.clone() for k,v in model.last_laws.items()}
    alt=x.clone();alt[:,64:]^=1;model(alt,None);other=dict(model.last_laws)
    _,t=model(x[:,:64],None);first=dict(model.last_laws)
    model(x[:,64:],t);second=dict(model.last_laws)
    checks={k:dict(causal=float((v[:,:65]-other[k][:,:65]).abs().max()),
        split=float((v-torch.cat((first[k],second[k]),1)).abs().max()),
        norm=float((v.exp().sum(-1)-1).abs().max())) for k,v in laws.items()}
    assert all(v["causal"]<5e-5 and v["split"]<5e-4 and v["norm"]<5e-5 for v in checks.values()),checks
    before=protected_hash(s);model.generated=True
    try:
        _,t=model(x,s);assert protected_hash(t)==before
    finally:model.generated=False
    return checks

@torch.no_grad()
def evaluate(model,data,chunk,length,noisy,external):
    rows=[];model.generated=False
    for j,frac in enumerate((1,3) if external else (0,2)):
        off=((len(data)-length)*frac//4)//8*8
        a=gaps(data,off,length,np.random.default_rng(34510+j)) if noisy else data[off:off+length]
        x=torch.tensor(a,dtype=torch.long)[None];s=None
        loss=np.zeros(len(model.names));hits=loss.copy();all8=loss.copy()
        for i in range(0,length,chunk):
            b=x[:,i:i+chunk];_,s=model(b,s)
            for k,name in enumerate(model.names):
                lp=model.last_laws[name];loss[k]+=float(-lp.gather(-1,b[...,None]).sum()/LOG2)
                right=lp.argmax(-1)==b;hits[k]+=int(right.sum());all8[k]+=int(right.reshape(-1,8).all(-1).sum())
        rows.append(dict(offset=off,bits=length,metrics={name:dict(bits_per_8bits=float(8*loss[k]/length),
             bit_accuracy=float(hits[k]/length),all8_correct=float(8*all8[k]/length)) for k,name in enumerate(model.names)}))
        print("SEGMENT",external,noisy,j,json.dumps(rows[-1]),flush=True)
    return dict(rows=rows,metrics={k:{m:float(np.mean([r["metrics"][k][m] for r in rows]))
        for m in ("bits_per_8bits","bit_accuracy","all8_correct")} for k in model.names})

@torch.no_grad()
def sample(model,prompt,seed,length=32):
    model.generated=False;s=None
    x=torch.tensor(np.unpackbits(np.frombuffer(prompt.encode(),np.uint8)),dtype=torch.long)[None]
    for i in range(0,x.shape[1],256):_,s=model(x[:,i:i+256],s)
    before=protected_hash(s);rng=torch.Generator().manual_seed(seed);bits=[];model.generated=True
    try:
        for _ in range(length):
            b=torch.zeros(1,8,dtype=torch.long);laws=[]
            for t in range(8):
                lp=model(b,clone_state(s))[0][0,t]
                bit=int(torch.multinomial(lp.softmax(-1),1,generator=rng))
                b[0,t]=bit;bits.append(bit);laws.append(lp)
            lp,s=model(b,s);assert float((lp[0]-torch.stack(laws)).abs().max())<5e-4
        assert protected_hash(s)==before
    finally:model.generated=False
    raw=np.packbits(np.asarray(bits,np.uint8)).tobytes()
    try:raw.decode("utf8");valid=True
    except UnicodeDecodeError:valid=False
    return dict(prompt=prompt,seed=seed,temperature=1.,generated_hex=raw.hex(),decoded_utf8=raw.decode("utf8",errors="replace"),
        valid_utf8=valid,printable_ascii_fraction=sum(32<=v<=126 or v in (9,10,13) for v in raw)/len(raw))

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","residual","posterior","primes","prior-delta","dev","wiki-train","wiki-valid","out","delta"):p.add_argument("--"+k,required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--lineage",choices=("control","recovery"),required=True)
    p.add_argument("--chunk",type=int,default=256);p.add_argument("--eval-bits",type=int,default=65536)
    p.add_argument("--threads",type=int,default=4);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(36201)
    assert a.chunk%8==0 and CAL_BITS%a.chunk==0 and a.eval_bits%a.chunk==0
    start=time.monotonic();assert operator_check() and router_check()
    dev,dh=rawbits(a.dev);wiki,wh=rawbits(a.wiki_valid)
    assert wh==WIKI_VALID and sha(a.wiki_train)==TRAIN
    parent=load(a.parent,a.residual,a.posterior,a.primes,a.scale,a.lineage)
    frozen=fingerprint(parent.state_dict())
    small=acquire64(a.wiki_train)
    c=load_calibrator(a.prior_delta,a.scale,a.lineage)
    assert dict_hash(small)==HASHES[1]
    large=tuple(v.copy() for v in small)
    # Discontinuous source segment: reset suffix clock at the gap.
    # The original calibration region at 140M is never acquired.
    code=clock=0;extra=LARGE-SMALL
    for i in range(0,extra,ACQUISITION_CHUNK):
        n=min(ACQUISITION_CHUNK,extra-i)
        code,clock=acquire_bits(span(a.wiki_train,EXT_OFFSET+i,n),*large,code,clock)
        if (i+n)%(8*ACQUISITION_CHUNK)==0 or i+n==extra:
            print("ACQUIRED",SMALL+i+n,flush=True)
    assert clock==extra
    hashes=(dict_hash(small),dict_hash(large))
    print("ACQUIRED",LARGE,hashes[1],flush=True)
    cal=torch.tensor(span(a.wiki_train,CAL_OFFSET,CAL_BITS),dtype=torch.long)[None]
    p,f,g=calibration_data(parent,small,large,cal,a.chunk)
    with torch.no_grad():cb=float(-c(f,p).gather(-1,cal[...,None]).mean()*8/LOG2)
    d,db=fit(g,p,cal)
    print("CALIBRATION",float(-p.gather(-1,cal[...,None]).mean()*8/LOG2),cb,db,flush=True)
    model=ExtendedEvidence(parent,small,large,(c,d));model.eval()
    # Exact promoted path parity before full validation.
    ref=Promoted362(parent,small,c);ref.eval()
    probe=torch.tensor(dev[:128],dtype=torch.long)[None]
    rp,_=ref(probe,None);model(probe,None)
    delta=float((rp-model.last_laws["calibrated_small"]).abs().max())
    assert delta<5e-5,delta
    checks=verify(model,torch.tensor(dev[:128],dtype=torch.long)[None])
    results={name:evaluate(model,data,a.chunk,a.eval_bits,noisy,external) for name,data,noisy,external in (
        ("dev_clean",dev,False,False),("dev_noise",dev,True,False),("wiki_valid_clean",wiki,False,True),("wiki_valid_noise",wiki,True,True))}
    generation={}
    for mode in ("calibrated_small","calibrated_large","contextual3"):
        model.mode=mode
        generation[mode]=[sample(model,prompt,seed) for prompt,seed in (
          ("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904),
          ("A man walked ",35605),("The world is ",35606),("One day, ",35607),("I would like ",35608))]
        print("GENERATION",mode,json.dumps(generation[mode]),flush=True)
    assert (dict_hash(small),dict_hash(large))==hashes and fingerprint(parent.state_dict())==frozen
    meta=dict(scale=a.scale,lineage=a.lineage,source_sha256=TRAIN,offset=OFFSET,
        small_bits=SMALL,large_bits=LARGE,extension_offset=EXT_OFFSET,calibration_offset=CAL_OFFSET,calibration_bits=CAL_BITS,slots=SLOTS,dictionary_hashes=hashes)
    Path(a.delta).parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(metadata=meta,small=c.state_dict(),large=d.state_dict()),a.delta)
    report=dict(metadata=meta,calibration_bpb=[float(-p.gather(-1,cal[...,None]).mean()*8/LOG2),cb,db],
        trainable_parameters=sum(v.numel() for v in c.parameters()),checks=checks,promoted_path_delta=delta,results=results,generation=generation,
        immutable_evidence=True,parent_unchanged=True,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
