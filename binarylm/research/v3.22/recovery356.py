"""v3.56: native predictive recovery under model-derived perturbations.
Matched two-pass objective; no character constraints or greedy decoding.
Second pass reads a sampled perturbation of the middle 64 bits, learns
only from genuine recovery suffix. Clean-state carry is identical policy
in both arms. Teacher-conditioned proposals are NOT free-running rollouts.
"""
import argparse,hashlib,json,math,time,os,resource
from pathlib import Path
import numpy as np
import torch
from nangenesis341 import NaNGenesis,PARAMETERS
from train341_native import verify,sha
from continue339 import fingerprint
from model import detach
from audit338 import sample,clone_state

PARENT={50:"276b8b1c32f212c4e4f5e841adad50d76801f69fc9e6aeaec9133d9b3d16327f",128:"2b90b0662b6ffd47ea583331ddccee8522e3c94f42f397acb61e5069a50b1a95"}
TRAIN="654bc80019123bc43d7438bf067061cefb6c9f5136d0aa4d74a72dee5198ee41"
VALID="4cd0f6876d07a413aa911261ff6d363c72d757d47f0fdd6015702014c89cb9c7"
LOG2=math.log(2)
CHUNK=256;START=64;END=128

def bits(data,offset,length):
    assert offset%8==0 and length%8==0 and offset+length<=len(data)*8
    return torch.tensor(np.unpackbits(data[offset//8:(offset+length)//8]),dtype=torch.long)[None]

def proposal(x,lp,rng,perturb):
    # Teacher-conditioned stochastic bit samples, not autoregressive rollouts.
    # Same random stream consumed by both arms. Preserve genuine suffix.
    draws=torch.multinomial(lp[:,START:END].detach().exp().reshape(-1,2),1,generator=rng).reshape_as(x[:,START:END])
    y=x.clone()
    if perturb:y[:,START:END]=draws
    return y

def preflight():
    g=torch.Generator().manual_seed(35600)
    b=torch.randint(0,2,(2,CHUNK),generator=g)
    lp=torch.full((2,CHUNK,2),-LOG2)
    q=proposal(b,lp,g,True)
    assert torch.equal(q[:,:START],b[:,:START]) and torch.equal(q[:,END:],b[:,END:])
    assert (q[:,START:END]!=b[:,START:END]).any()
    assert torch.equal(proposal(b,lp,g,False),b)
    print("RECOVERY_PREFLIGHT_PASS",flush=True)

def objective(n,e,b,start=0):
    lp=n[:,start:].gather(-1,b[:,start:,None]).mean()
    law=e[1][:,:,start:]
    aux=law.gather(-1,b[:,None,start:,None].expand(-1,law.shape[1],-1,-1)).mean()
    return -2*lp-.25*aux

@torch.no_grad()
def evaluate(model,data,length,offset,perturb):
    model.eval();s=None;g=torch.Generator().manual_seed(35602)
    arr=bits(data,offset,length);loss=hits=all8=total=changed=0
    for i in range(0,length,CHUNK):
        b=arr[:,i:i+CHUNK]
        n,clean,*_=model(b,clone_state(s))
        if perturb:
            y=proposal(b,n,g,True)
            changed+=int((y!=b).sum())
            n,*_=model(y,clone_state(s))
        # The clean carry isolates recovery under a controlled local branch.
        s=detach(clean)
        target=b[:,END:]
        law=n[:,END:]
        loss+=float(-law.gather(-1,target[...,None]).sum()/LOG2)
        right=law.argmax(-1)==target
        hits+=int(right.sum());all8+=int(right.reshape(-1,8).all(-1).sum());total+=target.numel()
    return dict(bits=total,bits_per_byte=8*loss/total,bit_accuracy=hits/total,all8_correct=8*all8/total,changed_prefix_bits=changed)

@torch.no_grad()
def clean_full(model,data,length,offset):
    model.eval();s=None;loss=hits=all8=0
    x=bits(data,offset,length)
    for i in range(0,length,CHUNK):
        b=x[:,i:i+CHUNK]
        n,s,*_=model(b,s)
        loss+=float(-n.gather(-1,b[...,None]).sum()/LOG2)
        r=n.argmax(-1)==b;hits+=int(r.sum());all8+=int(r.reshape(-1,8).all(-1).sum())
    return dict(bits=length,bits_per_byte=8*loss/length,bit_accuracy=hits/length,all8_correct=8*all8/length)

def generation(model):
    rows=[]
    for p,seed in (("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904),("A man walked ",35605),("The world is ",35606),("One day, ",35607),("I would like ",35608)):
        r=sample(model,p,seed,32,1.)
        raw=bytes.fromhex(r["generated_hex"]);grams=[raw[i:i+4] for i in range(len(raw)-3)]
        r["printable_ascii_fraction"]=sum(32<=v<=126 or v in (9,10,13) for v in raw)/len(raw)
        r["repeated_4gram_fraction"]=1-len(set(grams))/max(1,len(grams))
        rows.append(r)
    return rows

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","train","valid","dev","out","checkpoint"):p.add_argument("--"+k,required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--mode",choices=("control","recovery"),required=True)
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--eval-bits",type=int,default=32768)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(35601)
    assert a.steps>0 and a.eval_bits%CHUNK==0
    start=time.monotonic();preflight()
    assert sha(a.train)==TRAIN and sha(a.valid)==VALID
    train=np.memmap(a.train,mode="r",dtype=np.uint8);valid=np.memmap(a.valid,mode="r",dtype=np.uint8)
    dev=np.memmap(a.dev,mode="r",dtype=np.uint8)
    x=bits(train,8000000,a.steps*CHUNK)
    model=NaNGenesis(a.scale)
    q=torch.load(a.parent,map_location="cpu",weights_only=True)
    pm=q["metadata"];assert pm["scale"]==a.scale and pm["cumulative_training_bits"]==4194304
    model.load_state_dict(q["weights"],strict=True)
    assert fingerprint(model.state_dict())==PARENT[a.scale]
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False)
    opt.load_state_dict(q["optimizer"]);del q
    # Identical inherited Adam moments and LR for both arms; new domain
    # starts a clean recurrent state.
    _,checks=verify(model,x[:,:128])
    def audit():
        off=(len(valid)*8//4)//8*8
        return dict(dev=clean_full(model,dev,a.eval_bits,0),wiki=clean_full(model,valid,a.eval_bits,off),
                    wiki_suffix=evaluate(model,valid,a.eval_bits,off,False),
                    wiki_recovery=evaluate(model,valid,a.eval_bits,off,True))
    before=audit();initial_samples=generation(model)
    model.train();s=None;g=torch.Generator().manual_seed(35603)
    history=[];total_changed=0
    for i in range(a.steps):
        b=x[:,i*CHUNK:(i+1)*CHUNK]
        opt.zero_grad(set_to_none=True)
        n,clean,e,*_=model(b,clone_state(s))
        y=proposal(b,n,g,a.mode=="recovery")
        changed=int((y!=b).sum());total_changed+=changed
        l=objective(n,e,b);(l*.5).backward()
        s0=s
        # Release first forward graph before the second forward.
        clean=detach(clean);first=float(l.detach())
        del n,e,l
        n,branch,e,*_=model(y,clone_state(s0))
        assert torch.equal(y[:,END:],b[:,END:])
        l=objective(n,e,b,END);(l*.5).backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();s=clean
        history.append((first,float(l.detach()),changed))
        if (i+1)%64==0:print("TRAIN",a.scale,a.mode,i+1,np.mean(history[-64:],0).tolist(),float(gn),flush=True)
        del n,branch,e,l
    meta=dict(version="3.56",mode=a.mode,scale=a.scale,parent_weights_sha256=PARENT[a.scale],
        train_sha256=TRAIN,valid_sha256=VALID,training_offset_bits=8000000,training_bits=a.steps*CHUNK,
        cumulative_training_bits=4194304+a.steps*CHUNK,forward_bits=2*a.steps*CHUNK,seed=35601,steps=a.steps,chunk=CHUNK,
        proposal="teacher_conditioned_multinomial",clean_carry=True)
    # Saved checkpoint retains optimizer, genuine carry, cursor, and RNG.
    path=Path(a.checkpoint);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp")
    opt.zero_grad(set_to_none=True)
    torch.save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),state=s,metadata=meta,step=a.steps,
                    rng=torch.get_rng_state(),proposal_rng=g.get_state(),history=history),tmp)
    os.replace(tmp,path)
    _,post=verify(model,x[:,:128])
    after=audit();final_samples=generation(model)
    report=dict(metadata=meta,parameters=PARAMETERS[a.scale],before=before,after=after,initial_samples=initial_samples,
        final_samples=final_samples,checks=checks,post=post,changed_prefix_bits=total_changed,
        final_weights_sha256=fingerprint(model.state_dict()),seconds=time.monotonic()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
