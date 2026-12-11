"""v3.39: continue actual v3.38 weights; verify exact CPU restart.

The parent checkpoint is weights-only; the first continuation update
therefore starts fresh Adam moments and streaming state. Subsequent
checkpoints include both. No external statistical training objective.
"""
import argparse, hashlib, json, os, time, gc, math
from pathlib import Path
import numpy as np
import torch
from episodic337 import EpisodicField
from train337_wide import rawbits, audit, invariants
from train295 import gaps
from model import detach

def fingerprint(obj):
    h=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            x=x.detach().cpu().contiguous()
            h.update(str((tuple(x.shape),str(x.dtype))).encode())
            h.update(memoryview(x.numpy().reshape(-1)).cast("B"))
        elif isinstance(x,dict):
            h.update(b"dict")
            for k in sorted(x,key=str):
                visit(k);visit(x[k])
        elif isinstance(x,(tuple,list)):
            h.update(type(x).__name__.encode())
            h.update(str(len(x)).encode())
            for v in x:visit(v)
        else:
            h.update(repr(x).encode());h.update(b";")
    visit(obj)
    return h.hexdigest()

def snapshot(model,opt,state,step,meta,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    torch.save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),
                    state=detach(state),step=step,metadata=meta,
                    rng=torch.get_rng_state()),tmp)
    os.replace(tmp,path)
    return path.stat().st_size

def restore(path,scale,meta):
    payload=torch.load(path,map_location="cpu",weights_only=True)
    assert payload["metadata"]==meta
    model=EpisodicField(scale,"episodic")
    model.load_state_dict(payload["weights"],strict=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False)
    opt.load_state_dict(payload["optimizer"])
    state,step=payload["state"],payload["step"]
    torch.set_rng_state(payload["rng"])
    del payload
    model.train()
    return model,opt,state,step

def step(model,opt,state,b):
    n,state,e,k,_=model(b,state)
    target=b[...,None]
    nt=n.gather(-1,target).mean()
    aux=e[1].gather(-1,b[:,None,:,None].expand(-1,e[1].shape[1],-1,-1)).mean()
    loss=-2*nt-.25*aux
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return detach(state),float(-nt.detach()/math.log(2))

def digest(model,opt,state):
    return dict(weights=fingerprint(model.state_dict()),
                optimizer=fingerprint(opt.state_dict()),state=fingerprint(state),
                rng=fingerprint(torch.get_rng_state()))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--parent",required=True)
    p.add_argument("--parent-run",type=int,required=True)
    p.add_argument("--train",required=True)
    p.add_argument("--dev",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--resume-out",required=True)
    p.add_argument("--steps",type=int,default=4096)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--eval-bits",type=int,default=16384)
    a=p.parse_args()
    assert a.steps>=4 and a.chunk%8==0 and a.eval_bits%a.chunk==0
    torch.set_num_threads(a.threads)
    torch.manual_seed(33901)
    train,th=rawbits(a.train);dev,dh=rawbits(a.dev)
    assert th!=dh
    parent=torch.load(a.parent,map_location="cpu",weights_only=True)
    pm=parent["metadata"]
    assert pm["scale"]==a.scale and pm["mode"]=="episodic"
    assert pm["train_sha256"]==th and pm["seed"]==33801
    oldL=int(pm["training_bits"])
    rng=np.random.default_rng(pm["seed"])
    oldoff=int(rng.integers(0,len(train)-oldL-1))
    old=gaps(train,oldoff,oldL,rng)
    assert hashlib.sha256(old.astype(np.uint8).tobytes()).hexdigest()==pm["train_stream_sha256"]
    L=a.steps*a.chunk
    # Reserve the entire old source span conservatively: gaps() inserts
    # noise, so it consumes no more than oldL source bits.
    off=0 if oldoff>=L else oldoff+oldL
    assert off+L<=len(train) and (off+L<=oldoff or off>=oldoff+oldL)
    arr=gaps(train,off,L,np.random.default_rng(33901))
    x=torch.tensor(arr,dtype=torch.long)[None]
    meta=dict(parent_run=a.parent_run,parent=pm,scale=a.scale,mode="episodic",
              seed=33901,train_sha256=th,dev_sha256=dh,offset=off,
              previous_offset=oldoff,previous_span=oldL,training_bits=L,
              train_stream_sha256=hashlib.sha256(arr.astype(np.uint8).tobytes()).hexdigest(),
              chunk=a.chunk,steps=a.steps,threads=a.threads,objective="native")
    model=EpisodicField(a.scale,"episodic")
    model.load_state_dict(parent["state_dict"],strict=True)
    del parent,old,arr,train
    gc.collect()
    start=time.monotonic()
    before={c:audit(model,dev,a.chunk,a.eval_bits,c=="noise") for c in ("clean","noise")}
    model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False)
    state=None;hist=[];i=0
    midpoint=a.steps//2
    restart=None
    while i<a.steps:
        b=x[:,i*a.chunk:(i+1)*a.chunk]
        if i==midpoint:
            opt.zero_grad(set_to_none=True)
            size=snapshot(model,opt,state,i,meta,a.resume_out)
            # Reference continuation, then discard live objects to avoid
            # holding two 128M models plus two Adam states simultaneously.
            state,ref_loss=step(model,opt,state,b)
            ref=digest(model,opt,state)
            del model,opt,state
            gc.collect()
            model,opt,state,restored_step=restore(a.resume_out,a.scale,meta)
            assert restored_step==i
            state,loss=step(model,opt,state,b)
            actual=digest(model,opt,state)
            restart=dict(step=i,checkpoint_bytes=size,reference=ref,
                         restored=actual,loss_delta=abs(loss-ref_loss),
                         exact=(ref==actual and loss==ref_loss))
            assert restart["exact"],restart
            print("EXACT_RESTART",json.dumps(restart),flush=True)
        else:
            state,loss=step(model,opt,state,b)
        i+=1;hist.append(loss)
        if i%32==0:print(a.scale,i,float(np.mean(hist[-32:])),flush=True)
    assert restart is not None
    opt.zero_grad(set_to_none=True)
    size=snapshot(model,opt,state,i,meta,a.resume_out)
    final_digest=digest(model,opt,state)
    del opt,state
    gc.collect()
    checks=invariants(model,x[:,:128])
    after={c:audit(model,dev,a.chunk,a.eval_bits,c=="noise") for c in ("clean","noise")}
    report=dict(metadata=meta,parameters=sum(p.numel() for p in model.parameters()),
                training_bits=L,cumulative_training_bits=oldL+L,
                restart=restart,final_checkpoint_bytes=size,
                final_digest=final_digest,checks=checks,before=before,after=after,
                seconds=time.monotonic()-start,history=hist)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)

if __name__=="__main__":main()
