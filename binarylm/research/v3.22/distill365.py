"""v3.65: distill promoted acquired experience into native weights.
Fixed teacher evaluated on disjoint training-only span. Both arms
compute identical teacher targets, one uses them, the other does not.
Student is exactly NaNGenesis v3.41; no added weights at inference.
"""
import argparse,hashlib,json,math,time,resource,gc
from pathlib import Path
import numpy as np
import torch
from nangenesis341 import NaNGenesis,PARAMETERS
from promoted363 import load,DICTIONARY_HASHES
from evaluate361 import EXPECTED
from evaluate362 import span,dict_hash
from evaluate358 import TRAIN
from train343 import WIKI_VALID
from train342_native import sha,verify,cpu
from recovery356 import generation
from continue339 import fingerprint
from model import detach
from gpu364 import atomic_save

CHUNK=256
OFFSET=700000000
LOG2=math.log(2)

@torch.no_grad()
def targets(teacher,x):
    teacher.eval();teacher.generated=False;teacher.mode="contextual3"
    state=None;rows=[];base=0.
    for i in range(0,x.shape[1],CHUNK):
        b=x[:,i:i+CHUNK];lp,state=teacher(b,state)
        rows.append(lp.detach().clone())
        base+=float(-teacher.last_laws["native"].gather(-1,b[...,None]).sum()/LOG2)
    lp=torch.cat(rows,1)
    assert lp.shape==(*x.shape,2) and lp.isfinite().all()
    assert (lp.exp().sum(-1)-1).abs().max()<5e-5
    return lp,8*base/x.numel(),float(-lp.gather(-1,x[...,None]).mean()*8/LOG2)

def objective(n,e,b,t,mode):
    ce=-n.gather(-1,b[...,None]).mean()
    soft=-(t.exp()*n).sum(-1).mean()
    kl=(t.exp()*(t-n)).sum(-1).mean()
    aux=-e[1].gather(-1,b[:,None,:,None].expand(-1,e[1].shape[1],-1,-1)).mean()
    # The same factor of two as the inherited native objective.
    loss=2*(ce if mode=="control" else .5*ce+.5*soft)+.25*aux
    return loss,ce,kl

@torch.no_grad()
def evaluate_native(model,path,length,external,device):
    data=np.memmap(path,dtype=np.uint8,mode="r");total=len(data)*8
    result=[];model.eval()
    for frac in ((1,3) if external else (0,2)):
        off=((total-length)*frac//4)//8*8
        x=torch.tensor(span(path,off,length),dtype=torch.long)[None]
        s=None;loss=hits=all8=0
        for i in range(0,length,CHUNK):
            b=x[:,i:i+CHUNK].to(device);n,s,*_=model(b,s)
            loss+=float(-n.gather(-1,b[...,None]).sum()/LOG2)
            r=n.argmax(-1)==b;hits+=int(r.sum());all8+=int(r.reshape(-1,8).all(-1).sum())
        result.append(dict(offset=off,bits=length,bpb=8*loss/length,bit_accuracy=hits/length,all8_correct=8*all8/length))
    return dict(rows=result,**{k:float(np.mean([v[k] for v in result])) for k in ("bpb","bit_accuracy","all8_correct")})

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","residual","posterior","primes","delta62","delta63","train","valid","dev","out","checkpoint"):p.add_argument("--"+k,required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--mode",choices=("control","distill"),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--eval-bits",type=int,default=65536)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(36501)
    assert a.steps>0 and a.eval_bits%CHUNK==0
    assert a.steps*CHUNK<8000000
    assert sha(a.train)==TRAIN and sha(a.valid)==WIKI_VALID
    inputs={Path(getattr(a,k)).resolve() for k in ("parent","residual","posterior","primes","delta62","delta63","train","valid","dev")}
    outputs={Path(a.out).resolve(),Path(a.checkpoint).resolve()}
    assert len(outputs)==2 and not inputs.intersection(outputs)
    device=torch.device(a.device)
    if a.device=="cuda":
        assert torch.cuda.is_available();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.manual_seed_all(36501)
    start=time.monotonic()
    x=torch.tensor(span(a.train,OFFSET,a.steps*CHUNK),dtype=torch.long)[None]
    teacher=load(a.parent,a.residual,a.posterior,a.primes,a.delta62,a.delta63,a.train,a.scale,"recovery")
    teacher.requires_grad_(False)
    teacher_hash=fingerprint(teacher.state_dict())
    # Probe future/target independence with exact same incoming state.
    b=x[:,:128];teacher(b,None);l=teacher.last_laws["contextual3"].clone()
    changed=b.clone();changed[:,64:]^=1
    teacher(changed,None);q=teacher.last_laws["contextual3"]
    assert (l[:,:65]-q[:,:65]).abs().max()<5e-5
    soft,native,integrated=targets(teacher,x)
    assert fingerprint(teacher.state_dict())==teacher_hash
    assert (dict_hash(teacher.small),dict_hash(teacher.large))==DICTIONARY_HASHES
    target_hash=fingerprint(soft);stream_hash=fingerprint(x)
    print("TEACHER_TARGETS",native,integrated,target_hash,flush=True)
    del teacher;gc.collect()
    model=NaNGenesis(a.scale)
    payload=torch.load(a.parent,map_location="cpu",weights_only=True)
    assert payload["metadata"]["scale"]==a.scale and payload["metadata"]["mode"]=="recovery"
    model.load_state_dict(payload["weights"],strict=True)
    initial=fingerprint(model.state_dict());assert initial==EXPECTED[a.scale]["recovery"]
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False)
    opt.load_state_dict(payload["optimizer"]);del payload
    _,checks=verify(model,b.to(device))
    def audit():
        return dict(dev=evaluate_native(model,a.dev,a.eval_bits,False,device),
                    wiki=evaluate_native(model,a.valid,a.eval_bits,True,device))
    before=audit();model.train();s=None;history=[]
    for i in range(a.steps):
        b=x[:,i*CHUNK:(i+1)*CHUNK].to(device);t=soft[:,i*CHUNK:(i+1)*CHUNK].to(device)
        n,s,e,*_=model(b,s)
        loss,ce,kl=objective(n,e,b,t,a.mode)
        opt.zero_grad(set_to_none=True);loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();s=detach(s)
        history.append([float(ce.detach()/LOG2),float(kl.detach()/LOG2)])
        if (i+1)%64==0:print("TRAIN",i+1,np.mean(history[-64:],0).tolist(),float(gn),flush=True)
    meta=dict(version="3.65",scale=a.scale,mode=a.mode,parent_weights_sha256=initial,
        teacher_hash=teacher_hash,target_hash=target_hash,stream_hash=stream_hash,
        train_sha256=TRAIN,valid_sha256=WIKI_VALID,training_offset_bits=OFFSET,
        training_bits=x.numel(),cumulative_training_bits=4718592+x.numel(),steps=a.steps,
        chunk=CHUNK,distillation_weight=0. if a.mode=="control" else .5,seed=36501)
    atomic_save(dict(weights=cpu(model.state_dict()),optimizer=cpu(opt.state_dict()),state=cpu(s),
        metadata=meta,step=a.steps,history=history,rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if a.device=="cuda" else []),a.checkpoint)
    _,post=verify(model,x[:,:128].to(device));after=audit()
    model.to("cpu");model.eval();samples=generation(model)
    report=dict(metadata=meta,parameters=PARAMETERS[a.scale],teacher_train_bpb=integrated,
        teacher_native_train_bpb=native,before=before,after=after,checks=checks,post=post,
        samples=samples,final_weights_sha256=fingerprint(model.state_dict()),seconds=time.monotonic()-start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
