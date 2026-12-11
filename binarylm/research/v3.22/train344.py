"""v3.44: train cross-context transfer on actual promoted persistent memory."""
import argparse,hashlib,json,math,time,resource
from pathlib import Path
import numpy as np
import torch
from equivalence344 import EquivalenceField,test_exclusion
from continue339 import fingerprint
from model import detach
from train337_wide import rawbits
from train295 import gaps

LOG2=math.log(2)
WIKI_VALID="4cd0f6876d07a413aa911261ff6d363c72d757d47f0fdd6015702014c89cb9c7"
PARENT={50:"c78d23221ce312377bf577b5a45b70de361611f17a145ccb31646d512cf02722",128:"075b0900321fdcb7f11d457d5c749f9b73ad1911c8c0f2ab2d946373c456bdac"}

@torch.no_grad()
def checks(model,b):
    model.eval()
    n,s=model(b,None)
    base=model.last_base
    x=b.clone();x[:,32:]^=1
    altered,_=model(x,None)
    p,st=model(b[:,:32],None);q,_=model(b[:,32:],st)
    r=dict(causal=float((n[:,:33]-altered[:,:33]).abs().max()),
        split=float((n-torch.cat((p,q),1)).abs().max()),
        norm=float((n.exp().sum(-1)-1).abs().max()),
        base_displacement=float((n-base).abs().max()))
    assert r["causal"]<5e-5 and r["split"]<5e-4 and r["norm"]<5e-5,r
    return r

@torch.no_grad()
def evaluate(model,data,chunk,length,noisy=False,raw=False,short=False,external=False):
    model.eval();model.raw_only=raw
    rows=[]
    for j,off in enumerate((len(data)//4+3,3*len(data)//4+3) if external else (3,len(data)//2+3)):
        assert off+length<=len(data)
        arr=gaps(data,off,length,np.random.default_rng(34320+j)) if noisy else data[off:off+length]
        x=torch.tensor(arr,dtype=torch.long)[None]
        s=None;tot=np.zeros((4,2));hits=np.zeros((4,2));support=torch.zeros(2);route=torch.zeros(2);entropy=torch.zeros(2)
        for i in range(0,length,chunk):
            if short and i and i%1024==0:s=(s[0],None)
            b=x[:,i:i+chunk]
            n,s=model(b,s)
            base=model.last_base
            k=min(3,4*i//length)
            for m,law in enumerate((base,n)):
                tot[k,m]+=float(-law.gather(-1,b[...,None]).sum()/LOG2)
                hits[k,m]+=int((law.argmax(-1)==b).sum())
            support+=model.last_support;route+=model.last_routes;entropy+=model.last_entropy
        rows.append(dict(offset=off,base_bpb=float(tot[:,0].sum()/length),
            native_bpb=float(tot[:,1].sum()/length),base_accuracy=float(hits[:,0].sum()/length),
            native_accuracy=float(hits[:,1].sum()/length),quartile_bpb=(tot/(length/4)).tolist(),
            mean_support=(support/(length//chunk)).tolist(),mean_route=(route/(length//chunk)).tolist(),mean_assignment_entropy=(entropy/(length//chunk)).tolist()))
    model.raw_only=False
    return dict(rows=rows,**{k:float(np.mean([r[k] for r in rows])) for k in ("base_bpb","native_bpb","base_accuracy","native_accuracy")})

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","persistent-delta","train","dev","wiki-valid","out","delta"):p.add_argument("--"+k,required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--mode",choices=("all","cross"),required=True)
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--eval-bits",type=int,default=16384)
    a=p.parse_args()
    assert a.steps>=2 and a.chunk%8==0 and a.eval_bits%(4*a.chunk)==0 and 1024%a.chunk==0
    torch.set_num_threads(a.threads);torch.manual_seed(34401)
    train,th=rawbits(a.train);dev,dh=rawbits(a.dev)
    wiki,wh=rawbits(a.wiki_valid)
    assert wh==WIKI_VALID and len({th,dh,wh})==3
    L=a.steps*a.chunk
    # Outside both v3.39 spans and the reserved v3.40 curriculum span.
    off=4900000
    assert off+L<=len(train)
    arr=gaps(train,off,L,np.random.default_rng(34401))
    x=torch.tensor(arr,dtype=torch.long)[None]
    start=time.monotonic()
    model=EquivalenceField(a.scale,a.mode)
    payload=torch.load(a.parent,map_location="cpu",weights_only=True)
    assert payload["metadata"]["scale"]==a.scale and payload["metadata"]["train_sha256"]==th
    model.parent.trunk.load_state_dict(payload["weights"],strict=True)
    del payload
    original=fingerprint(model.parent.trunk.state_dict())
    assert original==PARENT[a.scale],original
    delta_payload=torch.load(a.persistent_delta,map_location="cpu",weights_only=True)
    pm=delta_payload["metadata"]
    assert pm["scale"]==a.scale and pm["mode"]=="residual" and pm["parent_weights_sha256"]==original and pm["train_sha256"]==th
    expected={k for k in model.parent.state_dict() if not k.startswith("trunk.")}
    assert set(delta_payload["delta"])==expected
    missing,unexpected=model.parent.load_state_dict(delta_payload["delta"],strict=False)
    assert not unexpected and all(k.startswith("trunk.") for k in missing)
    parent_hash=fingerprint(model.parent.state_dict())
    del delta_payload
    assert test_exclusion()
    pre=checks(model,x[:,:128]);assert pre["base_displacement"]<5e-5,pre
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.001,foreach=False)
    model.train();s=None;history=[];grad={}
    for i in range(a.steps):
        b=x[:,i*a.chunk:(i+1)*a.chunk]
        n,s=model(b,s);base=model.last_base
        nt=n.gather(-1,b[...,None]).mean()
        bt=base.gather(-1,b[...,None]).mean()
        opt.zero_grad(set_to_none=True)
        (-nt).backward()
        if i==0:
            grad["gain"]=float(model.gain.grad.abs())
            assert grad["gain"]>0,grad
        if i==1:
            for name,p in (("projection",model.project.weight),("router",model.router.weight)):
                grad[name]=float(p.grad.abs().sum())
                assert grad[name]>0 and math.isfinite(grad[name]),grad
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();s=detach(s)
        history.append([float(-bt/LOG2),float(-nt.detach()/LOG2)])
        if (i+1)%64==0:print(a.scale,a.mode,i+1,np.mean(history[-64:],0).tolist(),float(model.gain.detach().tanh()),flush=True)
    assert fingerprint(model.parent.state_dict())==parent_hash
    post=checks(model,x[:,:128]);assert post["base_displacement"]>1e-6,post
    # Also verify a warmed state with enough history to exercise collisions.
    with torch.no_grad():
        s=None
        for i in range(4):_,s=model(x[:,i*a.chunk:(i+1)*a.chunk],s)
        b=x[:,4*a.chunk:5*a.chunk]
        n,_=model(b,s)
        alt=b.clone();alt[:,32:]^=1
        q,_=model(alt,s)
        f,st=model(b[:,:32],s);g,_=model(b[:,32:],st)
        warm=dict(causal=float((n[:,:33]-q[:,:33]).abs().max()),split=float((n-torch.cat((f,g),1)).abs().max()))
        assert warm["causal"]<5e-5 and warm["split"]<5e-4,warm
    results=dict(dev_clean=evaluate(model,dev,a.chunk,a.eval_bits),
                 dev_noise=evaluate(model,dev,a.chunk,a.eval_bits,True),
                 wiki_valid_clean=evaluate(model,wiki,a.chunk,a.eval_bits,external=True),
                 wiki_valid_noise=evaluate(model,wiki,a.chunk,a.eval_bits,True,external=True))
    lesions=dict(uniform_partition=evaluate(model,dev,a.chunk,a.eval_bits,raw=True),
                 reset_1024=evaluate(model,dev,a.chunk,a.eval_bits,short=True))
    delta={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith("parent.")}
    meta=dict(scale=a.scale,mode=a.mode,parent_run=48723070902,persistent_run=48834382920,parent_weights_sha256=original,persistent_parent_sha256=parent_hash,
        train_sha256=th,dev_sha256=dh,wiki_valid_sha256=wh,training_offset=off,
        train_stream_sha256=hashlib.sha256(arr.astype(np.uint8).tobytes()).hexdigest(),
        training_bits=L,steps=a.steps,chunk=a.chunk,seed=34401)
    Path(a.delta).parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(delta=delta,metadata=meta),a.delta)
    report=dict(metadata=meta,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in params),
        parent_unchanged=True,cross_context_exclusion_test=True,pre=pre,post=post,warm=warm,first_gradients=grad,
        final_gain=float(model.gain.detach().tanh()),
        results=results,lesions=lesions,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,history=history)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)
if __name__=="__main__":main()
