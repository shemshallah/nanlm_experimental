"""Full-size trained predictive geometry versus matched local control."""
import argparse,json,math,time,resource,hashlib
from pathlib import Path
import numpy as np
import torch
from learned359 import LearnedGeometry,operator_check
from evaluate349 import load_interface
from evaluate353 import MATURE,protected_snapshot,digest
from train343 import PARENT,WIKI_VALID
from train337_wide import rawbits
from train341_native import sha
from train295 import gaps
from continue339 import fingerprint
from model import detach
from audit338 import clone_state

TRAIN="654bc80019123bc43d7438bf067061cefb6c9f5136d0aa4d74a72dee5198ee41"
LOG2=math.log(2)

@torch.no_grad()
def check(model,b):
    model.eval();p,s=model(b,None);base=model.last_base
    y=b.clone();y[:,32:]^=1;q,_=model(y,None)
    a,t=model(b[:,:32],None);c,_=model(b[:,32:],t)
    result=dict(causal=float((p[:,:33]-q[:,:33]).abs().max()),split=float((p-torch.cat((a,c),1)).abs().max()),
        norm=float((p.exp().sum(-1)-1).abs().max()),displacement=float((p-base).abs().max()))
    assert result["causal"]<5e-5 and result["split"]<5e-4 and result["norm"]<5e-5,result
    before=digest(protected_snapshot(s[0]));mem=s[1].clone()
    model.generated=True
    try:
        _,u=model(b,s)
        assert torch.equal(u[1],mem) and digest(protected_snapshot(u[0]))==before
    finally:model.generated=False
    return result

@torch.no_grad()
def evaluate(model,data,chunk,length,noisy=False,external=False,lesion=False):
    model.eval();model.no_association=lesion;rows=[]
    for j,frac in enumerate((1,3) if external else (0,2)):
        off=((len(data)-length)*frac//4)//8*8
        x=gaps(data,off,length,np.random.default_rng(34510+j)) if noisy else data[off:off+length]
        x=torch.tensor(x,dtype=torch.long)[None];s=None
        loss=np.zeros(2);hits=loss.copy();all8=loss.copy()
        support=torch.zeros(4);routes=torch.zeros(4)
        for i in range(0,length,chunk):
            b=x[:,i:i+chunk];lp,s=model(b,s)
            for k,n in enumerate((model.last_base,lp)):
                loss[k]+=float(-n.gather(-1,b[...,None]).sum()/LOG2)
                right=n.argmax(-1)==b;hits[k]+=int(right.sum());all8[k]+=int(right.reshape(-1,8).all(-1).sum())
            support+=model.last_support;routes+=model.last_routes
        rows.append(dict(offset=off,base_bpb=float(8*loss[0]/length),learned_bpb=float(8*loss[1]/length),
            bit_accuracy=(hits/length).tolist(),all8_correct=(8*all8/length).tolist(),
            mean_residual_rms=(support/(length//chunk)).tolist(),mean_routes=(routes/(length//chunk)).tolist()))
    model.no_association=False
    return dict(rows=rows,base_bpb=float(np.mean([r["base_bpb"] for r in rows])),
        learned_bpb=float(np.mean([r["learned_bpb"] for r in rows])))

@torch.no_grad()
def sample(model,prompt,seed,length=32):
    model.eval();model.generated=False
    x=torch.tensor(np.unpackbits(np.frombuffer(prompt.encode(),np.uint8)),dtype=torch.long)[None]
    s=None
    for i in range(0,x.shape[1],256):_,s=model(x[:,i:i+256],s)
    evidence=digest(protected_snapshot(s[0]));mem=s[1].clone()
    rng=torch.Generator().manual_seed(seed);bits=[];model.generated=True
    try:
        for _ in range(length):
            b=torch.zeros(1,8,dtype=torch.long);ls=[]
            for t in range(8):
                lp=model(b,clone_state(s))[0][0,t]
                bit=int(torch.multinomial(lp.softmax(-1),1,generator=rng));ls.append(lp)
                b[0,t]=bit;bits.append(bit)
            lp,s=model(b,s)
            assert float((lp[0]-torch.stack(ls)).abs().max())<5e-4
        assert torch.equal(s[1],mem) and digest(protected_snapshot(s[0]))==evidence
    finally:model.generated=False
    out=np.packbits(np.asarray(bits,np.uint8)).tobytes()
    try:out.decode("utf8");valid=True
    except UnicodeDecodeError:valid=False
    return dict(prompt=prompt,seed=seed,temperature=1.,generated_hex=out.hex(),decoded_utf8=out.decode("utf8",errors="replace"),valid_utf8=valid,
        printable_ascii_fraction=sum(32<=v<=126 or v in (9,10,13) for v in out)/len(out))

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","residual","posterior","train","dev","wiki-valid","out","delta"):p.add_argument("--"+k,required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--mode",choices=("local","associative"),required=True)
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--eval-bits",type=int,default=32768)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(35901)
    assert a.chunk%8==0 and a.eval_bits%(4*a.chunk)==0 and a.steps%2==0
    start=time.monotonic();assert operator_check()
    dev,dh=rawbits(a.dev);wiki,wh=rawbits(a.wiki_valid)
    assert wh==WIKI_VALID and sha(a.train)==TRAIN
    off=24000000;L=a.steps*a.chunk
    train=np.memmap(a.train,mode="r",dtype=np.uint8)
    arr=np.unpackbits(train[off//8:(off+L)//8]);assert len(arr)==L
    arr=np.concatenate((arr[:L//2],gaps(arr,L//2,L//2,np.random.default_rng(35901))))
    x=torch.tensor(arr,dtype=torch.long)[None]
    model=LearnedGeometry(a.scale,a.mode)
    q=torch.load(a.parent,map_location="cpu",weights_only=True);pm=q["metadata"]
    assert pm["scale"]==a.scale and pm["dev_sha256"]==dh
    model.parent.residual.trunk.load_state_dict(q["weights"],strict=True)
    original=fingerprint(model.parent.residual.trunk.state_dict());del q
    assert original==MATURE[a.scale]
    hashes={mode:load_interface(getattr(model.parent,mode),getattr(a,mode),a.scale,mode,PARENT[a.scale],pm["train_sha256"]) for mode in ("residual","posterior")}
    model.parent.sync_interfaces();frozen=fingerprint(model.parent.state_dict())
    pre=check(model,x[:,:128]);assert pre["displacement"]<5e-5
    params=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=.001,foreach=False)
    model.train();s=None;history=[];grad={}
    for i in range(a.steps):
        if i==a.steps//2:s=None
        b=x[:,i*a.chunk:(i+1)*a.chunk]
        lp,s=model(b,s);base=model.last_base
        loss=-lp.gather(-1,b[...,None]).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        if i==0:
            grad["gain"]=float(model.gain.grad.abs());assert grad["gain"]>0
        if i==1:
            for name,q in (("coordinates",model.coordinates[0].weight),("prototype",model.prototype),("router",model.router.weight)):
                grad[name]=float(q.grad.abs().sum());assert math.isfinite(grad[name]) and grad[name]>0,grad
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        # All inherited outer evidence states are non-grad. Learned field
        # state is detached across updates; learned addresses can drift.
        s=(s[0],s[1].detach())
        history.append([float(-base.gather(-1,b[...,None]).mean()/LOG2),float(loss.detach()/LOG2)])
        if (i+1)%64==0:print("TRAIN",a.scale,a.mode,i+1,np.mean(history[-64:],0).tolist(),float(model.gain.detach().tanh()),flush=True)
    assert fingerprint(model.parent.state_dict())==frozen
    post=check(model,x[:,:128])
    results={name:evaluate(model,data,a.chunk,a.eval_bits,noisy,external) for name,data,noisy,external in (
        ("dev_clean",dev,False,False),("dev_noise",dev,True,False),("wiki_valid_clean",wiki,False,True),("wiki_valid_noise",wiki,True,True))}
    lesions={name:evaluate(model,data,a.chunk,a.eval_bits,False,external,True) for name,data,external in (
        ("dev_clean",dev,False),("wiki_valid_clean",wiki,True))}
    generation=[sample(model,prompt,seed) for prompt,seed in (("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904))]
    assert fingerprint(model.parent.state_dict())==frozen
    meta=dict(version="3.59",scale=a.scale,mode=a.mode,parent_sha256=original,interface_hashes=hashes,
        train_sha256=TRAIN,dev_sha256=dh,wiki_valid_sha256=wh,training_offset_bits=off,training_bits=L,
        seed=35901,training_stream_sha256=hashlib.sha256(arr.astype(np.uint8).tobytes()).hexdigest())
    delta={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith("parent.")}
    Path(a.delta).parent.mkdir(parents=True,exist_ok=True);torch.save(dict(metadata=meta,delta=delta),a.delta)
    report=dict(metadata=meta,parameters=sum(v.numel() for v in model.parameters()),trainable_parameters=sum(v.numel() for v in params),
        frozen_parent_unchanged=True,pre=pre,post=post,gradients=grad,results=results,lesions=lesions,
        generation=generation,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
