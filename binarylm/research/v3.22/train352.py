"""Train only the new memory interface on verified full-sized trunks."""
import argparse,hashlib,json,math,time,resource
from pathlib import Path
import numpy as np
import torch
from hierarchy352 import TemporalField,operator_check
from continue339 import fingerprint
from model import detach
from train337_wide import rawbits
from train295 import gaps

LOG2=math.log(2)
WIKI_VALID="4cd0f6876d07a413aa911261ff6d363c72d757d47f0fdd6015702014c89cb9c7"
PARENT={50:"276b8b1c32f212c4e4f5e841adad50d76801f69fc9e6aeaec9133d9b3d16327f",128:"2b90b0662b6ffd47ea583331ddccee8522e3c94f42f397acb61e5069a50b1a95"}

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
def evaluate(model,data,chunk,length,noisy=False,slow=False,fast=False,external=False):
    model.eval();model.slow_disabled=slow;model.fast_disabled=fast
    rows=[]
    for j,off in enumerate((len(data)//8+3,5*len(data)//8+3) if external else (3,len(data)//2+3)):
        assert off+length<=len(data)
        arr=gaps(data,off,length,np.random.default_rng(34320+j)) if noisy else data[off:off+length]
        x=torch.tensor(arr,dtype=torch.long)[None]
        s=None;tot=np.zeros((4,2));hits=np.zeros((4,2));support=torch.zeros(2);route=torch.zeros(2)
        for i in range(0,length,chunk):
            b=x[:,i:i+chunk]
            n,s=model(b,s)
            base=model.last_base
            k=min(3,4*i//length)
            for m,law in enumerate((base,n)):
                tot[k,m]+=float(-law.gather(-1,b[...,None]).sum()/LOG2)
                hits[k,m]+=int((law.argmax(-1)==b).sum())
            support+=model.last_support;route+=model.last_routes
        rows.append(dict(offset=off,base_bpb=float(tot[:,0].sum()/length),
            native_bpb=float(tot[:,1].sum()/length),base_accuracy=float(hits[:,0].sum()/length),
            native_accuracy=float(hits[:,1].sum()/length),quartile_bpb=(tot/(length/4)).tolist(),
            mean_support=(support/(length//chunk)).tolist(),mean_route=(route/(length//chunk)).tolist()))
    model.slow_disabled=False;model.fast_disabled=False
    return dict(rows=rows,**{k:float(np.mean([r[k] for r in rows])) for k in ("base_bpb","native_bpb","base_accuracy","native_accuracy")})

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","train","dev","wiki-valid","out","delta"):p.add_argument("--"+k,required=True)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--mode",choices=("local","hierarchical"),required=True)
    p.add_argument("--steps",type=int,default=4096)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--eval-bits",type=int,default=16384)
    a=p.parse_args()
    assert a.steps>=2 and a.chunk%8==0 and a.eval_bits%(4*a.chunk)==0 and 1024%a.chunk==0
    torch.set_num_threads(a.threads);torch.manual_seed(35201)
    train,th=rawbits(a.train);dev,dh=rawbits(a.dev)
    wiki,wh=rawbits(a.wiki_valid)
    assert wh==WIKI_VALID and len({th,dh,wh})==3
    L=a.steps*a.chunk
    # Outside both v3.39 spans and the reserved v3.40 curriculum span.
    off=5500000
    assert off+L<=len(train)
    assert L%2==0
    arr=np.concatenate((train[off:off+L//2],gaps(train,off+L//2,L//2,np.random.default_rng(35201))))
    x=torch.tensor(arr,dtype=torch.long)[None]
    start=time.monotonic()
    model=TemporalField(a.scale,a.mode)
    payload=torch.load(a.parent,map_location="cpu",weights_only=True)
    assert payload["metadata"]["scale"]==a.scale and payload["metadata"]["train_sha256"]==th
    model.trunk.load_state_dict(payload["weights"],strict=True)
    del payload
    original=fingerprint(model.trunk.state_dict())
    assert original==PARENT[a.scale],original
    assert operator_check()
    pre=checks(model,x[:,:128]);assert pre["base_displacement"]<5e-5,pre
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.001,foreach=False)
    model.train();s=None;history=[];grad={}
    for i in range(a.steps):
        if i==a.steps//2:s=None
        b=x[:,i*a.chunk:(i+1)*a.chunk]
        n,s=model(b,s);base=model.last_base
        nt=n.gather(-1,b[...,None]).mean()
        bt=base.gather(-1,b[...,None]).mean()
        opt.zero_grad(set_to_none=True)
        (-nt).backward()
        if i==0:
            grad["readout"]=float(model.decoder[-1].weight.grad.abs().sum())
            assert grad["readout"]>0,grad
        if i==1:
            for name,p in (("fast",model.fast.weight),("slow",model.slow.weight),("fast_clock",model.fast_clock),("slow_clock",model.slow_clock)):
                grad[name]=float(p.grad.abs().sum())
                assert grad[name]>0 and math.isfinite(grad[name]),grad
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();s=detach(s)
        history.append([float(-bt/LOG2),float(-nt.detach()/LOG2)])
        if (i+1)%64==0:print(a.scale,a.mode,i+1,np.mean(history[-64:],0).tolist(),model.last_clocks,flush=True)
    assert fingerprint(model.trunk.state_dict())==original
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
    lesions=dict(slow_disabled=evaluate(model,dev,a.chunk,a.eval_bits,slow=True),
                 fast_disabled=evaluate(model,dev,a.chunk,a.eval_bits,fast=True),
                 both_disabled=evaluate(model,dev,a.chunk,a.eval_bits,slow=True,fast=True))
    delta={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith("trunk.")}
    meta=dict(scale=a.scale,mode=a.mode,parent_run=48824363073,parent_weights_sha256=original,
        train_sha256=th,dev_sha256=dh,wiki_valid_sha256=wh,training_offset=off,
        train_stream_sha256=hashlib.sha256(arr.astype(np.uint8).tobytes()).hexdigest(),
        training_bits=L,steps=a.steps,chunk=a.chunk,seed=35201,stage_reset=True,parent_training_bits=4194304)
    Path(a.delta).parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(delta=delta,metadata=meta),a.delta)
    report=dict(metadata=meta,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in params),
        trunk_unchanged=True,affine_scan_test=True,pre=pre,post=post,warm=warm,first_gradients=grad,
        final_clock_range=model.last_clocks,
        results=results,lesions=lesions,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,history=history)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)
if __name__=="__main__":main()
