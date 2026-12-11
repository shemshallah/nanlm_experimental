"""Full-size trained-checkpoint equivalence and backend timing."""
import argparse, gc, hashlib, json, math, resource, time
from pathlib import Path
import torch
from nangenesis341 import NaNGenesis
from train341_native import Stream,verify,sync
from backend342 import configure
from model import detach

def load(path,scale,device,backend,recompute):
    p=torch.load(path,map_location="cpu",weights_only=True)
    model=NaNGenesis(scale)
    model.load_state_dict(p["weights"],strict=True)
    model.to(device)
    configure(model,backend,recompute)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False)
    opt.load_state_dict(p["optimizer"])
    del p
    return model,opt

def flatten_grad(model):
    # Copy one parameter at a time to avoid storing a second full GPU model.
    return {name:p.grad.detach().cpu().clone() for name,p in model.named_parameters() if p.grad is not None}

def compare(a,b):
    assert a.keys()==b.keys()
    ss=diff=0.;mx=0.
    for k in a:
        d=(a[k]-b[k]).float()
        diff+=float(d.square().sum());ss+=float(a[k].float().square().sum())
        mx=max(mx,float(d.abs().max()))
    return dict(relative_l2=math.sqrt(diff/max(ss,1e-30)),max_abs=mx)

def backward(model,b,state):
    n,state,e,k,_=model(b,state)
    nt=n.gather(-1,b[...,None]).mean()
    aux=e[1].gather(-1,b[:,None,:,None].expand(-1,e[1].shape[1],-1,-1)).mean()
    loss=-2*nt-.25*aux
    loss.backward()
    return n.detach().cpu(),detach(state),float(-nt.detach()/math.log(2))

def state_error(a,b):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.shape==b.shape
        return float((a.detach().cpu().double()-b.detach().cpu().double()).abs().max()) if a.numel() else 0.
    if isinstance(a,(tuple,list)):
        assert type(a)==type(b) and len(a)==len(b)
        return max((state_error(x,y) for x,y in zip(a,b)),default=0.)
    assert a==b
    return 0.

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--parent",required=True);p.add_argument("--train",required=True)
    p.add_argument("--out",required=True);p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--batch",type=int,default=2);p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--steps",type=int,default=24);p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    assert a.steps>=8 and a.chunk>=64 and a.chunk%8==0
    torch.set_num_threads(a.threads);torch.manual_seed(34201)
    dev=torch.device(a.device)
    if dev.type=="cuda":
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32=False
    stream=Stream(a.train,a.batch,a.chunk,a.steps+5,600000)
    # Warm-state comparison, not just zero-initialized memory.
    b=stream.block(4,dev)
    report={};ref_grad=ref_state=ref_law=None
    for label,backend,recompute in (("reference","reference",False),("cached","cached",False),("recompute","cached",True)):
        model,opt=load(a.parent,a.scale,dev,backend,recompute)
        _,checks=verify(model,stream.block(0,dev))
        model.train();state=None
        with torch.no_grad():
            for i in range(4):_,state,*_=model(stream.block(i,dev),state);state=detach(state)
        opt.zero_grad(set_to_none=True)
        law,state,loss=backward(model,b,state)
        grad=flatten_grad(model)
        if label=="reference":
            ref_law,ref_grad,ref_state=law,grad,state
            parity=dict(logp=0.,state=0.,gradient=dict(relative_l2=0.,max_abs=0.))
        else:
            parity=dict(logp=float((law-ref_law).abs().max()),state=state_error(state,ref_state),gradient=compare(ref_grad,grad))
            assert parity["logp"]<5e-4 and parity["state"]<5e-4 and parity["gradient"]["relative_l2"]<1e-3,parity
            del grad
        opt.zero_grad(set_to_none=True)
        # Same initialized model, optimizer and stream in every timing arm.
        # Warm-state forward/backward above did not update parameters.
        state=None;losses=[]
        sync(dev)
        if dev.type=="cuda":torch.cuda.reset_peak_memory_stats(dev)
        start=time.monotonic()
        for i in range(a.steps):
            opt.zero_grad(set_to_none=True)
            _,state,loss=backward(model,stream.block(i+5,dev),state)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();losses.append(loss)
        sync(dev);elapsed=time.monotonic()-start
        peak=torch.cuda.max_memory_allocated(dev) if dev.type=="cuda" else None
        _,post=verify(model,stream.block(0,dev))
        report[label]=dict(parity=parity,checks=checks,post=post,
            mean_loss=sum(losses)/len(losses),first_loss=losses[0],last_loss=losses[-1],
            seconds=elapsed,bits_per_second=a.steps*a.batch*a.chunk/elapsed,
            peak_cuda_bytes=peak,process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        print("ARM",label,json.dumps(report[label]),flush=True)
        del model,opt,state,law
        gc.collect()
        if dev.type=="cuda":torch.cuda.empty_cache()
    for label in ("cached","recompute"):
        report[label]["speedup"]=report["reference"]["seconds"]/report[label]["seconds"]
        report[label]["mean_loss_delta"]=report[label]["mean_loss"]-report["reference"]["mean_loss"]
        assert abs(report[label]["mean_loss_delta"])<.002,report[label]
    out=dict(scale=a.scale,device=a.device,batch=a.batch,chunk=a.chunk,steps=a.steps,arms=report)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False))
    print("DONE",json.dumps(out),flush=True)
if __name__=="__main__":main()
