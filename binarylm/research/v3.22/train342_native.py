"""Portable native training and full-size CPU/CUDA acceptance gate."""
import argparse,hashlib,json,math,os,time,io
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


def checkpoint_codec_self_test():
    source=(np.arange(12,dtype=np.float64).reshape(3,4),{"offsets":np.asarray([7,19],dtype=np.int64)})
    buffer=io.BytesIO()
    torch.save(cpu(source),buffer)
    buffer.seek(0)
    restored=numpy_state(torch.load(buffer,map_location="cpu",weights_only=True))
    assert np.array_equal(source[0],restored[0])
    assert np.array_equal(source[1]["offsets"],restored[1]["offsets"])
    print("SIDECAR_WEIGHTS_ONLY_CHECKPOINT_CODEC_PASS")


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
                   help="Use the legacy Transport.read retrieval law (noncausal full-index reference)")
    p.add_argument("--transport-repair",action="store_true")
    p.add_argument("--transport-jepa-memory")
    p.add_argument("--transport-jepa-disable-adapter",action="store_true",
                   help="Load/audit JEPA memory but do not install or train its native-bank adapter")
    p.add_argument("--transport-jepa-source-checkpoint")
    p.add_argument("--transport-jepa-cache")
    p.add_argument("--transport-jepa-bank-index",type=int,default=1)
    p.add_argument("--transport-jepa-max-candidates",type=int,default=1024)
    p.add_argument("--seed",type=int,default=34101)
    a=p.parse_args()
    assert not(a.transport_original and a.transport_repair), "choose exactly one transport law"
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
    model=NaNGenesis(a.scale);payload=None
    if a.parent or a.resume:
        payload=torch.load(a.resume or a.parent,map_location="cpu",weights_only=True)
        model.load_state_dict(payload.get("weights",payload.get("state_dict")),strict=True)
        assert payload["metadata"]["scale"]==a.scale
    # Optional associative transport-JEPA sidecar. Memory is frozen and
    # built from the exact parent checkpoint; only its bounded adapter trains.
    tj_adapter=None;tj_provider=None;tj_handles=[];tj_meta=None
    transport=None;transport_view=None;transport_fusion=None;transport_state=None
    if a.transport_original or a.transport_repair or a.transport_jepa_memory:
        from transport365 import Transport,DisjointTransportView
        transport=Transport(stream.data,cache_dir=a.transport_jepa_cache,cache_key=th)
    if a.transport_original or a.transport_repair:
        from transport_jepa import TransportByteFusion
        transport_view=transport if a.transport_original else DisjointTransportView(transport)
        transport_fusion=TransportByteFusion().to(device)
        if payload is not None and "transport_byte_fusion" in payload:
            transport_fusion.load_state_dict(payload["transport_byte_fusion"],strict=True)
        elif a.resume:
            raise ValueError("resume checkpoint lacks transport fusion state")
        meta["transport_law"]="legacy-full-index-v1" if a.transport_original else "disjoint-8-12-16-past-only-v2"
        meta["transport_original"]=bool(a.transport_original)
        meta["transport_repair"]=bool(a.transport_repair)
        meta["transport_raw_sha256"]=th
    if a.transport_jepa_disable_adapter and not a.transport_jepa_memory:
        raise ValueError("--transport-jepa-disable-adapter requires --transport-jepa-memory")
    if a.transport_jepa_memory:
        if not a.transport_repair:
            raise ValueError("Transport-JEPA memory requires --transport-repair")
        if not a.transport_jepa_source_checkpoint:
            raise ValueError("--transport-jepa-source-checkpoint is required with --transport-jepa-memory")
        from transport_jepa import (TransportJEPAAdapter,TransportJEPAIndex,
                                    TransportJEPAEvidenceProvider,install_bank_transition_hooks)
        memory_path=Path(a.transport_jepa_memory)
        memory_meta_path=memory_path.with_suffix(memory_path.suffix+".json")
        codec_path=memory_path.with_suffix(memory_path.suffix+".codec.pt")
        memory_meta=json.loads(memory_meta_path.read_text())
        source_sha=sha(a.transport_jepa_source_checkpoint)
        if memory_meta.get("raw_sha256")!=th or memory_meta.get("checkpoint_sha256")!=source_sha:
            raise ValueError("Transport-JEPA memory must match this exact training corpus and source checkpoint")
        if memory_meta.get("scale")!=a.scale or memory_meta.get("bank_index")!=a.transport_jepa_bank_index:
            raise ValueError("Transport-JEPA memory scale/bank index mismatch")
        latent_table=np.load(memory_path,mmap_mode="r")
        if latent_table.shape!=(len(stream.data)+1,memory_meta["signature_dim"]):
            raise ValueError("Transport-JEPA latent table shape does not match training corpus")
        bank=model.core.banks[a.transport_jepa_bank_index]
        bank_dim=int(bank.qkv.weight.shape[-1])
        # The disabled-adapter arm must be a true zero-effect control:
        # constructing an unused Linear adapter must not consume the global
        # RNG and perturb the otherwise matched repaired-transport training.
        saved_rng = torch.get_rng_state() if a.transport_jepa_disable_adapter else None
        tj_adapter=TransportJEPAAdapter(
            int(latent_table.shape[1]),bank_dim=bank_dim,
            signature_seed=int(memory_meta["signature_seed"])
        ).to(device)
        if saved_rng is not None:
            torch.set_rng_state(saved_rng)
        codec=torch.load(codec_path,map_location="cpu",weights_only=True)
        if codec["bank_dim"]!=bank_dim or codec["signature_dim"]!=latent_table.shape[1]:
            raise ValueError("Transport-JEPA frozen signature codec dimension mismatch")
        tj_adapter.signature_weight.copy_(codec["signature_weight"].to(device))
        if payload is not None and "transport_jepa_adapter" in payload:
            tj_adapter.load_state_dict(payload["transport_jepa_adapter"],strict=True)
        elif a.resume:
            raise ValueError("resume checkpoint lacks Transport-JEPA adapter state")
        tj_index=TransportJEPAIndex(
            transport,latent_table,latent_scale=float(memory_meta["latent_scale"]),
            max_candidates=a.transport_jepa_max_candidates
        )
        tj_provider=TransportJEPAEvidenceProvider(tj_index,tj_adapter)
        if a.resume:
            provider_state=payload.get("transport_jepa_provider")
            if provider_state is None:
                raise ValueError("resume checkpoint lacks causal Transport-JEPA provider state")
            tj_provider.load_state_dict(provider_state)
        tj_meta=dict(memory_sha256=sha(a.transport_jepa_memory),
            source_checkpoint_sha256=source_sha,raw_sha256=th,
            bank_index=a.transport_jepa_bank_index,latent_dim=int(latent_table.shape[1]),
            bank_dim=bank_dim,max_candidates=a.transport_jepa_max_candidates,
            provider_state="phase-lane-relative1-causal-v2")
        tj_meta["adapter_enabled"]=not a.transport_jepa_disable_adapter
        meta["transport_jepa"]=tj_meta
    elif a.transport_jepa_source_checkpoint:
        raise ValueError("source checkpoint supplied without a Transport-JEPA memory")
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
    if tj_provider is not None and not a.transport_jepa_disable_adapter:
        tj_handles=install_bank_transition_hooks(
            model.core,tj_adapter,tj_provider,bank_indices=(a.transport_jepa_bank_index,)
        )
    base_parameters=list(model.parameters())
    sidecar_parameters=[]
    if transport_fusion is not None:sidecar_parameters+=list(transport_fusion.parameters())
    if tj_adapter is not None and not a.transport_jepa_disable_adapter:
        sidecar_parameters+=list(tj_adapter.parameters())
    trainable=base_parameters+sidecar_parameters
    opt=torch.optim.AdamW(base_parameters,lr=.0003,foreach=False)
    if payload is not None and a.parent and sidecar_parameters and "optimizer" in payload:
        # Preserve the native optimizer history from the parent, then add
        # a fresh, separate parameter group for the new sidecars.
        opt.load_state_dict(payload["optimizer"])
        opt.add_param_group(dict(params=sidecar_parameters,lr=.0003))
    else:
        if sidecar_parameters:
            opt.add_param_group(dict(params=sidecar_parameters,lr=.0003))
        if payload is not None and "optimizer" in payload:
            # Resume checkpoints were saved with the same stable two-group
            # layout, so both native and sidecar optimizer states are restored.
            opt.load_state_dict(payload["optimizer"])
    state=None;cursor=0;history=[];parent_bits=0;curriculum_counts={"full":0,"retrieval_suppressed":0,"semantic_ablation":0}
    if payload is not None:
        pm=payload["metadata"]
        parent_bits=int(pm.get("cumulative_training_bits",pm.get("training_bits",0)+pm.get("parent",{}).get("training_bits",0)))
        if a.resume:
            assert pm==meta
            state=payload["state"];cursor=payload["step"];history=payload["history"]
            if transport_fusion is not None:
                saved_transport_state=payload.get("transport_state")
                if saved_transport_state is None:raise ValueError("resume checkpoint lacks repaired transport state")
                transport_state=numpy_state(saved_transport_state)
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
    if tj_provider is not None and not a.transport_jepa_disable_adapter:
        tj_provider.begin_external(1)
    before=evaluate(model,valid,device,transport_view,transport_fusion)
    model.train();sync(device);start=time.monotonic();start_cursor=cursor
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    def checkpoint():
        path=Path(a.checkpoint);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp")
        torch.save(dict(weights=cpu(model.state_dict()),optimizer=cpu(opt.state_dict()),state=cpu(state),
                        transport_state=cpu(transport_state),
                        transport_byte_fusion=cpu(transport_fusion.state_dict()) if transport_fusion is not None else None,
                        transport_jepa_adapter=cpu(tj_adapter.state_dict()) if tj_adapter is not None else None,
                        transport_jepa_provider=(cpu(tj_provider.state_dict()) if tj_provider is not None else None),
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
        if tj_provider is not None:
            byte_offsets=np.asarray(stream.offsets,dtype=np.int64)+cursor*(a.chunk//8)
            tj_provider.begin_training_chunk(byte_offsets)
        n,state,e,k,_=model(b,state)
        if transport_view is not None and transport_fusion is not None:
            if a.transport_original:
                # Preserve the legacy full-index law as a diagnostic reference;
                # it can see later positions in the training corpus.
                features,transport_state=transport_view.read(b,transport_state)
            else:
                features,transport_state=transport_view.read(
                    b,transport_state,before=np.asarray(stream.offsets,dtype=np.int64),
                    seed_history=True
                )
            n,_=transport_fusion(n,features.to(device))
        nt=n.gather(-1,b[...,None]).mean()
        aux=e[1].gather(-1,b[:,None,:,None].expand(-1,e[1].shape[1],-1,-1)).mean()
        opt.zero_grad(set_to_none=True)
        (-2*nt-.25*aux).backward()
        gn=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        opt.step();state=detach(state);cursor+=1
        history.append(float(-nt.detach()/math.log(2)))
        if cursor%16==0:
            line=dict(step=cursor,bpb=history[-1],grad_norm=float(gn))
            if transport_fusion is not None:
                line["transport_repair_gain"]=float((transport_fusion.max_gain*transport_fusion.gain_logit.tanh()).detach())
                line["transport_shell_weights"]=transport_fusion.shell_logits.softmax(-1).detach().cpu().tolist()
            if tj_adapter is not None:
                line["transport_jepa_gain"]=float((tj_adapter.max_gain*tj_adapter.gain_logit.tanh()).detach())
                line["transport_jepa_horizon_weights"]=tj_adapter.horizon_logits.softmax(-1).detach().cpu().tolist()
            print("TRAIN",json.dumps(line),flush=True)
        if cursor%a.save_every==0 or cursor==a.steps:checkpoint()
    sync(device);elapsed=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
    model.episode_disabled=False
    model.episode_raw_only=False
    if tj_provider is not None and not a.transport_jepa_disable_adapter:
        tj_provider.begin_external(1)
    after=evaluate(model,valid,device,transport_view,transport_fusion)
    # The generic parity verifier assumes a pure model call. Remove the
    # stateful sidecar hooks before checking the native checkpoint itself.
    for handle in tj_handles:handle.remove()
    _,post=verify(model,probe.to(device))
    report=dict(args=vars(a),metadata=meta,parameters=PARAMETERS[a.scale],parent_bits=parent_bits,
        transport_repair=(dict(gain=float((transport_fusion.max_gain*transport_fusion.gain_logit.tanh()).detach()),
            shell_weights=transport_fusion.shell_logits.softmax(-1).detach().cpu().tolist())
            if transport_fusion is not None else None),
        transport_jepa=(dict(gain=float((tj_adapter.max_gain*tj_adapter.gain_logit.tanh()).detach()),
            horizon_weights=tj_adapter.horizon_logits.softmax(-1).detach().cpu().tolist())
            if tj_adapter is not None else None),
        lifetime_bits=parent_bits+cursor*a.batch*a.chunk,steps=cursor,
        cpu_reference=reference,fp32_device_checks=fp_checks,fp32_max_logp_delta=fp_delta,
        active_checks=active_checks,active_max_logp_delta=delta,batch_checks=batch_checks,
        post_training=post,before=before,after=after,seconds=elapsed,
        bits_per_second=(cursor-start_cursor)*a.batch*a.chunk/max(elapsed,1e-9),
        cuda_peak_allocated_bytes=peak,episodic_curriculum_counts=curriculum_counts,
        torch_version=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        checkpoint_bytes=Path(a.checkpoint).stat().st_size,history=history)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)
if __name__=="__main__":main()
