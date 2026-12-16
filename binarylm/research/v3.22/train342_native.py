"""Portable native training and full-size CPU/CUDA acceptance gate."""
import argparse,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from nangenesis341 import NaNGenesis,PARAMETERS,VERSION
from model import detach
from backend342 import configure

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()

def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu()
    if isinstance(x,np.ndarray):return torch.from_numpy(x.copy())
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,tuple):return tuple(cpu(v) for v in x)
    if isinstance(x,list):return [cpu(v) for v in x]
    return x

def numpy_state(x):
    if torch.is_tensor(x):return x.detach().cpu().numpy().copy()
    if isinstance(x,dict):return {k:numpy_state(v) for k,v in x.items()}
    if isinstance(x,tuple):return tuple(numpy_state(v) for v in x)
    if isinstance(x,list):return [numpy_state(v) for v in x]
    return x


def dense_bf16(model):
    # Precision islands: only nn.Linear operations use autocast. All
    # recurrent states, triangular solves, kernels and log laws stay FP32.
    for m in model.modules():
        if isinstance(m,nn.Linear):
            original=m.forward
            def forward(x,fn=original):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    y=fn(x)
                return y.to(x.dtype)
            m.forward=forward

class Stream:
    def __init__(self,path,batch,chunk,steps,start):
        self.data=np.memmap(path,dtype=np.uint8,mode="r")
        self.batch=batch;self.chunk=chunk;self.steps=steps
        self.span=chunk//8*steps
        self.offsets=[start+i*self.span for i in range(batch)]
        assert self.offsets[-1]+self.span<=len(self.data),(self.offsets,self.span,len(self.data))
    def block(self,i,device):
        n=self.chunk//8
        raw=np.stack([self.data[o+i*n:o+(i+1)*n] for o in self.offsets])
        return torch.from_numpy(np.unpackbits(raw,axis=1)).long().to(device)

@torch.no_grad()
def verify(model,b):
    model.eval()
    n,s,e,k,_=model(b,None)
    changed=b.clone();changed[:,32:]^=1
    q,_,_,kk,_=model(changed,None)
    x,st,*_=model(b[:,:32],None)
    y,*_=model(b[:,32:],st)
    result=dict(causal=float((n[:,:33]-q[:,:33]).abs().max()),
                key_causal=float((k[:,:33]-kk[:,:33]).abs().max()),
                split=float((n-torch.cat((x,y),1)).abs().max()),
                norm=float((n.exp().sum(-1)-1).abs().max()))
    assert all(math.isfinite(v) for v in result.values()),result
    assert result["causal"]<5e-5 and result["key_causal"]<5e-5 and result["split"]<5e-4 and result["norm"]<5e-5,result
    return n.cpu(),result

@torch.no_grad()
def evaluate(model,stream,device,transport=None,transport_fusion=None):
    model.eval();s=None;transport_state=None;loss=hits=bits=0
    for i in range(stream.steps):
        b=stream.block(i,device)
        n,s,*_=model(b,s)
        if transport is not None and transport_fusion is not None:
            features,transport_state=transport.read(b,transport_state)
            n,_=transport_fusion(n,features.to(device))
        loss+=float(-n.gather(-1,b[...,None]).sum()/math.log(2))
        hits+=int((n.argmax(-1)==b).sum());bits+=b.numel()
    return dict(bits=bits,bits_per_bit=loss/bits,bits_per_byte=8*loss/bits,accuracy=hits/bits)

def sync(device):
    if device.type=="cuda":torch.cuda.synchronize(device)


def episodic_curriculum_mode(step,total_steps,draw):
    if total_steps<=0 or not 0<=step<total_steps or not 0.0<=draw<1.0:
        raise ValueError("invalid curriculum coordinate")
    progress=step/max(1,total_steps-1)
    suppressed=.20+.10*progress
    semantic=.10+.05*progress
    if draw<suppressed:return "retrieval_suppressed"
    if draw<suppressed+semantic:return "semantic_ablation"
    return "full"


def curriculum_self_test():
    assert episodic_curriculum_mode(0,100,.05)=="retrieval_suppressed"
    assert episodic_curriculum_mode(0,100,.25)=="semantic_ablation"
    assert episodic_curriculum_mode(0,100,.90)=="full"
    assert episodic_curriculum_mode(99,100,.25)=="retrieval_suppressed"
    assert episodic_curriculum_mode(99,100,.35)=="semantic_ablation"
    assert episodic_curriculum_mode(99,100,.90)=="full"
    print("EPISODIC_CURRICULUM_SELF_TEST_PASS")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scale",type=int,choices=(50,128),default=50)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--precision",choices=("fp32","bf16-linear"),default="fp32")
    p.add_argument("--parent");p.add_argument("--resume")
    p.add_argument("--backend",choices=("reference","cached"),default="reference")
    p.add_argument("--recompute-ff",action="store_true")
    p.add_argument("--train",required=True);p.add_argument("--valid",required=True)
    p.add_argument("--out",required=True);p.add_argument("--checkpoint",required=True)
    p.add_argument("--steps",type=int,default=4096)
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--start-byte",type=int,default=0)
    p.add_argument("--eval-steps",type=int,default=64)
    p.add_argument("--save-every",type=int,default=1024)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--episodic-curriculum",action="store_true")
    p.add_argument("--transport-original",action="store_true",
                   help="Train legacy full-index transport retrieval (noncausal reference)")
    p.add_argument("--transport-repair",action="store_true",
                   help="Train repaired strict-past disjoint 8-12-16 byte transport")
    p.add_argument("--transport-cache",help="Optional persistent transport index cache directory")
    p.add_argument("--seed",type=int,default=34101)
    a=p.parse_args()
    assert not(a.transport_original and a.transport_repair), "choose one transport law per run"
    assert not(a.parent and a.resume)
    assert a.steps>0 and a.batch>0 and a.chunk>=64 and a.chunk%8==0 and a.save_every>0 and a.eval_steps>0 and a.start_byte>=0
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    device=torch.device(a.device)
    if device.type=="cuda":
        assert torch.cuda.is_available(),"CUDA unavailable"
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    if a.precision=="bf16-linear":assert device.type=="cuda" and torch.cuda.is_bf16_supported(),"BF16 unsupported; use fp32"
    th,dh=sha(a.train),sha(a.valid);assert th!=dh
    stream=Stream(a.train,a.batch,a.chunk,a.steps,a.start_byte)
    valid=Stream(a.valid,1,a.chunk,a.eval_steps,0)
    meta=dict(version=VERSION,scale=a.scale,mode="episodic",train_sha256=th,valid_sha256=dh,
              steps=a.steps,batch=a.batch,chunk=a.chunk,offsets=stream.offsets,
              precision=a.precision,device=a.device,seed=a.seed,backend=a.backend,recompute_ff=a.recompute_ff)
    if a.episodic_curriculum:meta["episodic_curriculum"]=True
    if a.transport_original:meta["transport_law"]="legacy-full-index-v1"
    if a.transport_repair:meta["transport_law"]="disjoint-8-12-16-past-only-v2"
    if a.transport_original or a.transport_repair:meta["transport_raw_sha256"]=th
    model=NaNGenesis(a.scale);payload=None
    if a.parent or a.resume:
        payload=torch.load(a.resume or a.parent,map_location="cpu",weights_only=True)
        model.load_state_dict(payload.get("weights",payload.get("state_dict")),strict=True)
        assert payload["metadata"]["scale"]==a.scale
    transport=None;transport_view=None;transport_fusion=None;transport_state=None
    if a.transport_original or a.transport_repair:
        from transport365 import Transport,DisjointTransportView
        from transport_fusion import TransportByteFusion
        transport=Transport(stream.data,cache_dir=a.transport_cache,cache_key=th)
        transport_view=DisjointTransportView(transport) if a.transport_repair else transport
        saved_rng=torch.get_rng_state()
        transport_fusion=TransportByteFusion().to(device)
        torch.set_rng_state(saved_rng)
        if payload is not None and "transport_byte_fusion" in payload:
            transport_fusion.load_state_dict(payload["transport_byte_fusion"],strict=True)
        elif a.resume:
            raise ValueError("resume checkpoint lacks transport fusion state")
    # Actual full-scale CPU FP32 reference, not a reduced surrogate.
    probe=stream.block(0,torch.device("cpu"))[:1,:64]
    ref,reference=verify(model,probe)
    model.to(device)
    configure(model,a.backend,a.recompute_ff)
    fp,fp_checks=verify(model,probe.to(device))
    fp_delta=float((fp-ref).abs().max())
    assert fp_delta<.005,("device FP32 parity",fp_delta)
    if a.precision=="bf16-linear":dense_bf16(model)
    active,active_checks=verify(model,probe.to(device))
    delta=float((active-ref).abs().max())
    assert delta<(.25 if a.precision=="bf16-linear" else .005),("precision parity",delta)
    # Test actual requested batch size and chunk length after transfer.
    _,batch_checks=verify(model,stream.block(0,device))
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False)
    if transport_fusion is not None and a.resume:
        opt.add_param_group(dict(params=list(transport_fusion.parameters()),lr=.0003))
    if payload is not None and "optimizer" in payload:
        opt.load_state_dict(payload["optimizer"])
        if a.parent and transport_fusion is not None:
            opt.add_param_group(dict(params=list(transport_fusion.parameters()),lr=.0003))
    elif transport_fusion is not None:
        opt.add_param_group(dict(params=list(transport_fusion.parameters()),lr=.0003))
    state=None;cursor=0;history=[];parent_bits=0;curriculum_counts={"full":0,"retrieval_suppressed":0,"semantic_ablation":0}
    if payload is not None:
        pm=payload["metadata"]
        parent_bits=int(pm.get("cumulative_training_bits",pm.get("training_bits",0)+pm.get("parent",{}).get("training_bits",0)))
        if a.resume:
            assert pm==meta
            state=payload["state"];cursor=payload["step"];history=payload["history"]
            if transport_fusion is not None:
                transport_state=payload.get("transport_state")
                if transport_state is None:raise ValueError("resume checkpoint lacks transport state")
                transport_state=numpy_state(transport_state)
            parent_bits=payload["parent_bits"]
            def move(v):
                if torch.is_tensor(v):return v.to(device)
                if isinstance(v,tuple):return tuple(move(z) for z in v)
                if isinstance(v,list):return [move(z) for z in v]
                if isinstance(v,dict):return {k:move(z) for k,z in v.items()}
                return v
            state=move(state);torch.set_rng_state(payload["rng"])
            if device.type=="cuda":torch.cuda.set_rng_state_all(payload["cuda_rng"])
        del payload
    before=evaluate(model,valid,device,transport_view,transport_fusion)
    model.train();sync(device);start=time.monotonic();start_cursor=cursor
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    def checkpoint():
        path=Path(a.checkpoint);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp")
        torch.save(dict(weights=cpu(model.state_dict()),optimizer=cpu(opt.state_dict()),state=cpu(state),
                        transport_state=cpu(transport_state),
                        transport_byte_fusion=cpu(transport_fusion.state_dict()) if transport_fusion is not None else None,
                        metadata=meta,step=cursor,history=history,parent_bits=parent_bits,
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else []),tmp)
        os.replace(tmp,path)
    while cursor<a.steps:
        if a.episodic_curriculum:
            draw=float(torch.rand(()))
            curriculum_mode=episodic_curriculum_mode(cursor,a.steps,draw)
            model.episode_disabled=(curriculum_mode=="retrieval_suppressed")
            model.episode_raw_only=(curriculum_mode=="semantic_ablation")
            curriculum_counts[curriculum_mode]+=1
        else:
            curriculum_mode="full"
        b=stream.block(cursor,device)
        n,state,e,k,_=model(b,state)
        if transport_view is not None and transport_fusion is not None:
            if a.transport_repair:
                byte_offsets=np.asarray(stream.offsets,dtype=np.int64)+cursor*(a.chunk//8)
                features,transport_state=transport_view.read(
                    b,transport_state,before=byte_offsets,seed_history=True
                )
            else:
                features,transport_state=transport_view.read(b,transport_state)
            n,_=transport_fusion(n,features.to(device))
        nt=n.gather(-1,b[...,None]).mean()
        aux=e[1].gather(-1,b[:,None,:,None].expand(-1,e[1].shape[1],-1,-1)).mean()
        opt.zero_grad(set_to_none=True)
        (-2*nt-.25*aux).backward()
        trainable=list(model.parameters())+(list(transport_fusion.parameters()) if transport_fusion is not None else [])
        gn=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        opt.step();state=detach(state);cursor+=1
        history.append(float(-nt.detach()/math.log(2)))
        if cursor%16==0:
            line=dict(step=cursor,bpb=history[-1],grad_norm=float(gn))
            if transport_fusion is not None:
                line["transport_gain"]=float((transport_fusion.max_gain*transport_fusion.gain_logit.tanh()).detach())
                line["transport_shell_weights"]=transport_fusion.shell_logits.softmax(-1).detach().cpu().tolist()
            print("TRAIN",json.dumps(line),flush=True)
        if cursor%a.save_every==0 or cursor==a.steps:checkpoint()
    sync(device);elapsed=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
    model.episode_disabled=False
    model.episode_raw_only=False
    after=evaluate(model,valid,device,transport_view,transport_fusion)
    _,post=verify(model,probe.to(device))
    report=dict(args=vars(a),metadata=meta,parameters=PARAMETERS[a.scale],parent_bits=parent_bits,
        transport=(dict(gain=float((transport_fusion.max_gain*transport_fusion.gain_logit.tanh()).detach()),
            shell_weights=transport_fusion.shell_logits.softmax(-1).detach().cpu().tolist(),
            cache_hit=bool(transport.cache_hit)) if transport_fusion is not None else None),
        lifetime_bits=parent_bits+cursor*a.batch*a.chunk,steps=cursor,
        cpu_reference=reference,fp32_device_checks=fp_checks,fp32_max_logp_delta=fp_delta,
        active_checks=active_checks,active_max_logp_delta=delta,batch_checks=batch_checks,
        post_training=post,before=before,after=after,
        loss_curve_bpb=[float(v*8.0) for v in history],
        seconds=elapsed,
        bits_per_second=(cursor-start_cursor)*a.batch*a.chunk/max(elapsed,1e-9),
        cuda_peak_allocated_bytes=peak,episodic_curriculum_counts=curriculum_counts,
        torch_version=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        checkpoint_bytes=Path(a.checkpoint).stat().st_size,history=history)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)
if __name__=="__main__":main()
