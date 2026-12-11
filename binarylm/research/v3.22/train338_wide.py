"""v3.38: independent cross-corpus audit and stochastic generation."""
import argparse, hashlib, json, math, os, resource, time
from pathlib import Path
import numpy as np
import torch
from episodic337 import EpisodicField as FactorField
from model import detach
from complement305 import Adaptive
from relative_context298 import context_stats
from train295 import gaps
from audit338 import wiki_bits,cross_audit,sample,checkpoint_replay,WIKI_SHA

LOG2 = math.log(2)

def rawbits(path):
    raw = Path(path).read_bytes()
    return np.unpackbits(np.frombuffer(raw, np.uint8)), hashlib.sha256(raw).hexdigest()

@torch.no_grad()
def invariants(model,bits):
    mode=model.depth_mode
    model.eval()
    model.depth_mode="parent"
    ref=model(bits,None)[0]
    model.depth_mode=mode
    f,_,_,key,_=model(bits,None)
    displacement=float((f-ref).abs().max())
    # The active mixture is deliberately nonzero at initialization.
    x=bits.clone();x[:,32:]^=1
    changed,_,_,changed_key,_=model(x,None)
    key_causal=float((key[:,:33]-changed_key[:,:33]).abs().max())
    assert key_causal<5e-5,key_causal
    causal=float((f[:,:33]-changed[:,:33]).abs().max())
    a,s,*_=model(bits[:,:32],None)
    b,*_=model(bits[:,32:],s)
    split=float((f-torch.cat((a,b),1)).abs().max())
    normalized=float((f.exp().sum(-1)-1).abs().max())
    assert causal<5e-5 and split<5e-4 and normalized<5e-5,(causal,split,normalized)
    model.train()
    return dict(key_causal=key_causal,initial_displacement=displacement,causal=causal,split=split,normalized=normalized)

@torch.no_grad()
def audit(model, data, chunk, length, noisy):
    model.eval()
    rows = []
    for j, off in enumerate((3, len(data)//2+3)):
        assert off+length <= len(data)
        stream = gaps(data, off, length, np.random.default_rng(92300+j)) if noisy else data[off:off+length]
        x = torch.tensor(stream, dtype=torch.long)[None]
        c = context_stats(x.numpy())
        s, f = None, Adaptive("base",128,.5)
        context_only=Adaptive("base",128,.5)
        total = neural = correct = 0.
        ctx_loss=ctx_correct=neural_correct=0.
        for i in range(0,length,chunk):
            b = x[:,i:i+chunk]
            n,s,e,k,_ = model(b,s)
            lp = f.forward(n,b,c[:,i:i+chunk],k)
            total += float(-lp.gather(-1,b[...,None]).sum()/LOG2)
            neural += float(-n.gather(-1,b[...,None]).sum()/LOG2)
            correct += int((lp.argmax(-1)==b).sum())
            neutral=torch.full_like(n,-LOG2)
            ctx=context_only.forward(neutral,b,c[:,i:i+chunk],k)
            ctx_loss+=float(-ctx.gather(-1,b[...,None]).sum()/LOG2)
            ctx_correct+=int((ctx.argmax(-1)==b).sum())
            neural_correct+=int((n.argmax(-1)==b).sum())
        rows.append(dict(offset=off,bits=length,integrated_bpb=total/length,neural_bpb=neural/length,accuracy=correct/length,context_only_bpb=ctx_loss/length,context_only_accuracy=ctx_correct/length,neural_accuracy=neural_correct/length))
    return dict(rows=rows,**{k:sum(r[k] for r in rows)/len(rows) for k in ("integrated_bpb","neural_bpb","accuracy","context_only_bpb","context_only_accuracy","neural_accuracy")})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--mode",choices=("control","episodic"),required=True)
    p.add_argument("--objective",choices=("native",),required=True)
    p.add_argument("--seed",type=int,default=32301)
    p.add_argument("--steps",type=int,default=256)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--eval-bits",type=int,default=4096)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--train",required=True)
    p.add_argument("--dev",required=True)
    p.add_argument("--audit",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--wiki",required=True)
    p.add_argument("--wiki-eval-bits",type=int,default=32768)
    p.add_argument("--checkpoint",required=True)
    a=p.parse_args()
    assert a.chunk%8==0 and a.eval_bits%a.chunk==0
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    start=time.monotonic()
    train,th=rawbits(a.train)
    dev,dh=rawbits(a.dev)
    test,ah=rawbits(a.audit)
    assert len({th,dh,ah})==3
    assert WIKI_SHA not in (th,dh,ah)
    L=a.steps*a.chunk
    off=int(rng.integers(0,len(train)-L-1))
    arr=gaps(train,off,L,rng)
    x=torch.tensor(arr,dtype=torch.long)[None]
    c=context_stats(x.numpy()) if a.objective=='mixed' else None
    model=FactorField(a.scale,a.mode)
    params=sum(p.numel() for p in model.parameters())
    expected={50:50209389,128:128008605}[a.scale]+6318+96*(12*model.rank+2)+12+7*(12*model.rank+8)+7
    assert params==expected,(params,expected)
    checks=invariants(model,x[:,:64])
    print("full-scale invariants",params,checks,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False)
    f=Adaptive("base",128,.5) if a.objective=='mixed' else None
    s=None
    hist=[]
    route_sum=torch.zeros(6)
    route_count=0
    feedback_sum=torch.zeros(5)
    feedback_count=0
    temp_sum=0.
    negative_sum=torch.zeros(5)
    signed_count=0
    surprise_sum=torch.zeros(5)
    surprise_count=0
    residual_sum=0.
    residual_count=0
    episode_mass=torch.zeros(6)
    episode_route=torch.zeros(7)
    episode_shift=0.
    episode_count=0
    for i in range(a.steps):
        b=x[:,i*a.chunk:(i+1)*a.chunk]
        n,s,e,k,_=model(b,s)
        lp=f.forward(n,b,c[:,i*a.chunk:(i+1)*a.chunk],k) if f is not None else n
        if model.last_episode_mass is not None:
            episode_mass+=model.last_episode_mass.cpu()
            episode_route+=model.last_episode_route.cpu()
            episode_shift+=float(model.last_episode_shift)
            episode_count+=1
        if model.last_routing is not None:
            route_sum+=model.last_routing.cpu()
            route_count+=1
        if model.last_feedback_rms is not None:
            feedback_sum+=model.last_feedback_rms.cpu()
            feedback_count+=1
        if model.last_temperature is not None:
            temp_sum+=float(model.last_temperature)
            negative_sum+=model.last_negative.cpu()
            signed_count+=1
        if model.last_feedback_surprise is not None:
            surprise_sum+=model.last_feedback_surprise.cpu()
            surprise_count+=1
        if model.last_residual_rms is not None:
            residual_sum+=float(model.last_residual_rms)
            residual_count+=1
        target=b[...,None]
        nt=n.gather(-1,target).mean()
        it=lp.gather(-1,target).mean()
        aux=e[1].gather(-1,b[:,None,:,None].expand(-1,e[1].shape[1],-1,-1)).mean()
        loss=-it-nt-.25*aux if a.objective=='mixed' else -2*nt-.25*aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i==0 and a.mode!="parent":
            g=float(model.router.weight.grad.abs().sum())
            assert g>0,g
            checks["first_router_gradient_l1"]=g
            if True:
                gg=model.feedback_gate.grad.detach().abs()
                assert bool((gg>0).all()),gg
                checks["first_feedback_grad_abs"]=gg.tolist()
            mg=float(model.residual_gain.grad.abs())
            assert mg>0 and math.isfinite(mg),mg
            checks["first_categorical_gain_gradient"]=mg
            if a.mode=="episodic":
                for name,param in (("address",model.address.weight),("episode_router",model.episode_router.weight),("raw_penalty",model.raw_penalty)):
                    mg=float(param.grad.abs().sum())
                    assert mg>0 and math.isfinite(mg),(name,mg)
                    checks["first_"+name+"_gradient"]=mg
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        s=detach(s)
        hist.append(dict(step=i+1,integrated_bpb=float(-it.detach()/LOG2),neural_bpb=float(-nt.detach()/LOG2),gradient_norm=float(gn)))
        del n,e,k,lp,loss,nt,it,aux
        if (i+1)%8==0:
            print(a.scale,a.mode,i+1,np.mean([h["integrated_bpb"] for h in hist[-8:]]),flush=True)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    checks['post_training']=invariants(model,x[:,:128])
    if a.mode=='episodic':
        with torch.no_grad():
            enabled=model(x[:,:128],None)[0]
            model.episode_disabled=True
            disabled=model(x[:,:128],None)[0]
            model.episode_disabled=False
        checks['active_lesion_max_displacement']=float((enabled-disabled).abs().max())
        assert checks['active_lesion_max_displacement']>1e-5
    opt.zero_grad(set_to_none=True)
    opt.state.clear()
    del opt,s
    results={name: {cond:audit(model,data,a.chunk,a.eval_bits,cond=="noise") for cond in ("clean","noise")} for name,data in (("dev",dev),("audit",test))}
    clean=lambda:{name:audit(model,data,a.chunk,a.eval_bits,False) for name,data in (("dev",dev),("audit",test))}
    model.episode_disabled=True
    episode_lesion=clean() if a.mode=="episodic" else None
    model.episode_disabled=False
    model.episode_raw_only=True
    raw_lesion=clean() if a.mode=="episodic" else None
    model.episode_raw_only=False
    model.episode_disabled=True
    model.memory_disabled=True
    categorical_lesion=clean()
    model.memory_disabled=False
    model.episode_disabled=False
    report_mode=model.depth_mode
    model.depth_mode='parent'
    lesion=clean()
    model.depth_mode=report_mode
    # No WikiText bytes are loaded until all training and original evaluations finish.
    wiki=wiki_bits(a.wiki)
    external={cond:cross_audit(model,wiki,a.chunk,a.wiki_eval_bits,cond=='noise') for cond in ('clean','noise')}
    generation=[sample(model,prompt,seed,16,1.) for prompt,seed in (("The meaning of ",33801),("In the beginning, ",33802))]
    checkpoint=checkpoint_replay(model,FactorField,a.scale,a.mode,a.checkpoint,x[:,:128],dict(scale=a.scale,mode=a.mode,seed=a.seed,training_bits=L,train_sha256=th,train_stream_sha256=hashlib.sha256(arr.astype(np.uint8).tobytes()).hexdigest()))
    report=dict(wikitext103_sha256=WIKI_SHA,wikitext103=external,generation=generation,checkpoint=checkpoint,episode_lesion_clean=episode_lesion,raw_only_lesion_clean=raw_lesion,categorical_lesion_clean=categorical_lesion,mean_episode_mass=(episode_mass/max(1,episode_count)).tolist(),mean_episode_route=(episode_route/max(1,episode_count)).tolist(),mean_episode_shift=episode_shift/max(1,episode_count),mean_categorical_correction_rms=residual_sum/max(1,residual_count),forecast_delay=model.delay,phase_lanes=model.g,mean_feedback_surprise=(surprise_sum/max(1,surprise_count)).tolist(),mean_inverse_temperature=temp_sum/max(1,signed_count),mean_negative_fraction=(negative_sum/max(1,signed_count)).tolist(),coefficient_semantics='five signed innovations and inverse temperature',mean_feedback_rms=(feedback_sum/max(1,feedback_count)).tolist(),final_feedback_gain=(.5*model.feedback_gate.detach().sigmoid()).tolist(),lesion_clean=lesion,mean_training_routing=(route_sum/max(1,route_count)).tolist(),args=vars(a),parameters=params,training_bits=L,optimizer_updates=a.steps,training_offset=off,
        corpus_sha256=dict(train=th,dev=dh,audit=ah),train_stream_sha256=hashlib.sha256(arr.astype(np.uint8).tobytes()).hexdigest(),
        checks=checks,results=results,history=hist,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,seconds=time.monotonic()-start)
    out=Path(a.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)

if __name__=="__main__":
    main()
