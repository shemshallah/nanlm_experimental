"""v3.65 experimental long-range transport GPU runner, retaining v3.64 acceptance.

GPU: exactly one native trunk execution per block. CPU: protected
associative states, trajectory/Newton kernels, arbitration, dictionary
reads and calibrators. Never moves the outer model to CUDA, never
modifies the input checkpoint or its optimizer. User-supplied weights
must reacquire and recalibrate; no promise of inherited sub-2 BPB.
"""
import argparse,json,time,math,resource,os
from pathlib import Path
import numpy as np
import torch
from consolidated353 import ConsolidatedField
from selective360 import SelectiveTransfer
from multi361 import MultiTransfer,contextual,operator_check as router_check
from specialize355 import switch
from transfer358 import detach_query
from promoted361 import load as load_known,unpack
from promoted362 import load_calibrator
from promoted363 import dictionaries,load_extended,DICTIONARY_HASHES
from extended363 import ExtendedEvidence
from large362 import Calibration,operator_check
from evaluate349 import load_interface
from evaluate358 import TRAIN,LENGTH,evidence_hash,load_span
from evaluate361 import LEGACY_TRAIN
from evaluate362 import calibration_data,fit,span,dict_hash,CAL_OFFSET,CAL_BITS
from evaluate363 import verify,evaluate,sample
from train343 import PARENT,WIKI_VALID
from train337_wide import rawbits
from train342_native import verify as native_verify,sha
from continue339 import fingerprint
from transport365 import Transport,Integrated,Fusion,collect,fit
from consolidate365 import consolidate

def neural(parent,x,base):
    trunk=parent.residual.trunk
    device=next(trunk.parameters()).device
    n,base,e,k,ob=trunk(x.to(device),base)
    # Only the causal law and key are transferred. Native recurrent
    # state stays on the neural device; all outer states stay on CPU.
    return n.cpu(),base,k.cpu()

class HybridMulti(MultiTransfer):
    @torch.no_grad()
    def forward(self,x,s=None):
        assert x.device.type=="cpu"
        base,states,w2,w5,ctx=(None,(None,*(detach_query(q) for q in self.primes)),None,None,None) if s is None else s
        n,base,k=neural(self.parent,x,base);trusted=not self.generated
        laws=[n];new=[];sources=[]
        for st in states:
            lp,st,src=self.branch(x,n,k,base,st,trusted)
            laws.append(lp);new.append(st);sources.append(src)
        a,w2,_=switch(torch.stack(laws[1:3],-2),x,w2,trusted)
        p=torch.stack(laws,-2)
        g,w5,_=switch(p,x,w5,trusted)
        c,ctx,mean=contextual(p,x,ctx,trusted)
        self.last_laws=dict(zip(self.names,(*laws,a,g,c)))
        self.last_weights=mean;self.last_sources=tuple(sources[1:])
        return self.last_laws[self.mode],(base,tuple(new),w2,w5,ctx)

@torch.no_grad()
def acquire_prime(parent,x,chunk):
    operator=SelectiveTransfer(parent,None)
    base=state=None
    for i in range(0,x.shape[1],chunk):
        b=x[:,i:i+chunk];n,base,k=neural(parent,b,base)
        _,state,_=operator.branch(b,n,k,base,state,True)
    return detach_query(state)

def pack(v):
    if isinstance(v,np.ndarray):return {"array":torch.from_numpy(v.copy())}
    if isinstance(v,tuple):return tuple(pack(q) for q in v)
    return v

def adapted_parent(a):
    parent=ConsolidatedField(a.scale)
    q=torch.load(a.parent,map_location="cpu",weights_only=True)
    assert q["metadata"]["scale"]==a.scale
    weights=q.get("weights",q.get("state_dict"));assert weights is not None
    parent.residual.trunk.load_state_dict(weights,strict=True)
    del q,weights
    hashes={mode:load_interface(getattr(parent,mode),path,a.scale,mode,PARENT[a.scale],LEGACY_TRAIN)
            for mode,path in (("residual",a.residual),("posterior",a.posterior))}
    parent.sync_interfaces();parent.eval()
    return parent,hashes

def atomic_save(payload,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,tmp);os.replace(tmp,path)

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","residual","posterior","train","valid","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--legacy-train",default="../../legacy/v0.27/data/train.txt")
    p.add_argument("--dev",default="../../legacy/v0.27/data/dev.txt")
    p.add_argument("--scale",type=int,choices=(50,128),default=50)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--lineage",choices=("control","recovery"),default="recovery")
    p.add_argument("--primes");p.add_argument("--delta62");p.add_argument("--delta63")
    p.add_argument("--adapted-in");p.add_argument("--adapted-out")
    p.add_argument("--chunk",type=int,default=256);p.add_argument("--eval-bits",type=int,default=65536)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--samples",type=int,default=4,choices=(0,4,8))
    p.add_argument("--all-panels",action="store_true")
    p.add_argument("--retrieval-mib",type=int,choices=(32,64,128,256),default=128)
    p.add_argument("--fusion-bits",type=int,default=32768)
    p.add_argument("--fusion-in");p.add_argument("--fusion-out")
    p.add_argument("--probe-seeds",type=int,default=0)
    p.add_argument("--probe-bytes",type=int,default=64)
    p.add_argument("--distill-bits",type=int,default=0,help="bits per each of four training spans")
    p.add_argument("--distill-out")
    p.add_argument("--distill-lr",type=float,default=1e-4)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(36401)
    assert a.fusion_bits>0 and a.fusion_bits%a.chunk==0 and a.fusion_bits<=8000000
    assert a.probe_seeds>=0 and a.probe_bytes>0
    assert 0<=a.distill_bits<=8000000 and a.distill_bits%a.chunk==0
    assert bool(a.distill_bits)==bool(a.distill_out) and 0<a.distill_lr<=.0003
    assert a.chunk>=64 and a.chunk%8==0 and LENGTH%a.chunk==0 and CAL_BITS%a.chunk==0 and a.eval_bits%a.chunk==0
    paths=[a.primes,a.delta62,a.delta63]
    assert not any(paths) or all(paths),"supply all three verified promotion artifacts or none"
    known=all(paths)
    assert not(known and (a.adapted_in or a.adapted_out))
    protected_paths={Path(x).resolve() for x in [a.parent,a.residual,a.posterior,a.train,a.valid,a.legacy_train,a.dev,*paths,a.adapted_in,a.fusion_in] if x}
    outputs=[Path(x).resolve() for x in (a.out,a.adapted_out,a.fusion_out,a.distill_out) if x]
    assert len(outputs)==len(set(outputs)) and not protected_paths.intersection(outputs),"refuse to overwrite input"
    if a.device=="cuda":
        assert torch.cuda.is_available(),"CUDA unavailable"
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.manual_seed_all(36401);torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();assert operator_check() and router_check()
    assert sha(a.train)==TRAIN and sha(a.valid)==WIKI_VALID and sha(a.legacy_train)==LEGACY_TRAIN
    dev,dh=rawbits(a.dev);wiki,wh=rawbits(a.valid);assert wh==WIKI_VALID
    probe=torch.tensor(dev[:128],dtype=torch.long)[None]
    if known:
        ref_parent=load_known(a.parent,a.residual,a.posterior,a.primes,a.scale,a.lineage)
        parent=ref_parent.parent;primes=ref_parent.primes;interfaces=None
    else:
        parent,interfaces=adapted_parent(a);ref_parent=None
    trunk=parent.residual.trunk
    original=fingerprint(trunk.state_dict())
    cpu_ref,cpu_checks=native_verify(trunk,probe)
    trunk.to(a.device)
    device_ref,device_checks=native_verify(trunk,probe.to(a.device))
    native_delta=float((cpu_ref-device_ref).abs().max())
    assert native_delta<.005,("native CPU/device parity",native_delta)
    print("NATIVE_DEVICE_PASS",original,native_delta,device_checks,flush=True)
    if not known:
        if a.adapted_in:
            q=torch.load(a.adapted_in,map_location="cpu",weights_only=True)
            assert q["version"]=="3.64" and q["scale"]==a.scale and q["weights_hash"]==original
            assert q["interface_hashes"]==interfaces and q["dictionary_hashes"]==DICTIONARY_HASHES
            assert q["source_sha256"]==(TRAIN,TRAIN,LEGACY_TRAIN) and q["offsets"]==(16000000,32000000,6800000)
            primes=unpack(q["primes"])
            assert tuple(evidence_hash(v) for v in primes)==tuple(q["prime_hashes"])
            c=Calibration();d=Calibration();c.load_state_dict(q["small"],strict=True);d.load_state_dict(q["large"],strict=True)
            calibration=q["calibration_bpb"];del q
        else:
            primes=[]
            for path,off in ((a.train,16000000),(a.train,32000000),(a.legacy_train,6800000)):
                v=acquire_prime(parent,load_span(path,off,LENGTH),a.chunk)
                primes.append(v);print("ACQUIRED_PRIME",off,evidence_hash(v),flush=True)
            primes=tuple(primes)
    prime_hashes=tuple(evidence_hash(v) for v in primes)
    hybrid=HybridMulti(parent,primes);hybrid.eval()
    small,large=dictionaries(a.train)
    if known:
        c=load_calibrator(a.delta62,a.scale,a.lineage);d=load_extended(a.delta63,a.scale,a.lineage)
        calibration=None
    elif not a.adapted_in:
        cal=torch.tensor(span(a.train,CAL_OFFSET,CAL_BITS),dtype=torch.long)[None]
        p,f,g=calibration_data(hybrid,small,large,cal,a.chunk)
        c,cb=fit(f,p,cal);d,db=fit(g,p,cal)
        calibration=[float(-p.gather(-1,cal[...,None]).mean()*8/math.log(2)),cb,db]
        print("TRAIN_ONLY_CALIBRATION",calibration,flush=True)
    c.eval();d.eval();c.requires_grad_(False);d.requires_grad_(False)
    model=ExtendedEvidence(hybrid,small,large,(c,d));model.eval()
    # Compare a CPU reference against the hybrid implementation on the
    # exact same weights, dictionary, calibration and incoming primes.
    trunk.to("cpu")
    cpu_parent=MultiTransfer(parent,primes);cpu_parent.eval()
    cpu_model=ExtendedEvidence(cpu_parent,small,large,(c,d));cpu_model.eval()
    cpu_model(probe,None);laws={k:v.clone() for k,v in cpu_model.last_laws.items()}
    trunk.to(a.device);model(probe,None)
    parity={k:float((v-model.last_laws[k]).abs().max()) for k,v in laws.items()}
    assert max(parity.values())<(.02 if a.device=="cuda" else 5e-5),parity
    checks=verify(model,probe)
    print("HYBRID_ACCEPTANCE_PASS",json.dumps(dict(parity=parity,checks=checks)),flush=True)
    if a.adapted_out:
        atomic_save(dict(version="3.64",scale=a.scale,weights_hash=original,interface_hashes=interfaces,
            dictionary_hashes=DICTIONARY_HASHES,source_sha256=(TRAIN,TRAIN,LEGACY_TRAIN),offsets=(16000000,32000000,6800000),
            prime_hashes=prime_hashes,primes=pack(primes),small=c.state_dict(),large=d.state_dict(),
            calibration_bpb=calibration),a.adapted_out)
    # Static acquisition span and four separate training-only calibration spans.
    # No evaluation or generated bits enter the index or fusion optimizer.
    source=np.memmap(a.train,mode="r",dtype=np.uint8)
    offset=100_000_000;size=a.retrieval_mib*(1<<20)
    cal_offsets=(380_000_000,410_000_000,440_000_000,470_000_000)
    assert offset+size<=min(cal_offsets) and max(cal_offsets)+a.fusion_bits//8<=len(source)
    signature=dict(version="3.65",scale=a.scale,weights_hash=original,
        source_sha256=TRAIN,offset=offset,size=size,cal_offsets=cal_offsets,
        cal_bits=a.fusion_bits,prime_hashes=prime_hashes,interface_hashes=interfaces,
        dictionary_hashes=DICTIONARY_HASHES,
        base_calibrators=(fingerprint(c.state_dict()),fingerprint(d.state_dict())))
    print("TRANSPORT_INDEX_BEGIN",size,flush=True)
    transport=Transport(source[offset:offset+size])
    print("TRANSPORT_INDEX_READY",size,flush=True)
    if a.fusion_in:
        saved=torch.load(a.fusion_in,map_location="cpu",weights_only=True)
        assert saved["metadata"]==signature,"fusion provenance mismatch"
        fusion=Fusion();fusion.load_state_dict(saved["weights"],strict=True)
        fusion.to(a.device).eval().requires_grad_(False)
    else:
        rows=[]
        for off in cal_offsets:
            raw=source[off:off+a.fusion_bits//8]
            x=torch.tensor(np.unpackbits(raw),dtype=torch.long)[None]
            rows.append(collect(model,transport,x,a.chunk))
            print("FUSION_CALIBRATION_SPAN",off,a.fusion_bits,flush=True)
        fusion=fit(rows,a.device);del rows
    if a.fusion_out:
        atomic_save(dict(metadata=signature,weights={k:v.cpu() for k,v in fusion.state_dict().items()}),a.fusion_out)
    model=Integrated(model,transport,fusion).eval()
    model(probe,None);active_laws={k:v.clone() for k,v in model.last_laws.items()}
    trunk.to("cpu");fusion.to("cpu");model(probe,None)
    transport_parity={k:float((v-model.last_laws[k]).abs().max()) for k,v in active_laws.items()}
    assert max(transport_parity.values())<(.02 if a.device=="cuda" else 5e-5),transport_parity
    trunk.to(a.device);fusion.to(a.device)
    checks=verify(model,probe)
    print("TRANSPORT_ACCEPTANCE_PASS",json.dumps(dict(parity=transport_parity,checks=checks)),flush=True)
    panels=[("wiki_valid_clean",wiki,False,True)]
    if a.all_panels:panels += [("wiki_valid_noise",wiki,True,True),("dev_clean",dev,False,False),("dev_noise",dev,True,False)]
    results={k:evaluate(model,data,a.chunk,a.eval_bits,noisy,external) for k,data,noisy,external in panels}
    deltas={k:v["metrics"]["transport365"]["bits_per_8bits"]-v["metrics"]["contextual3"]["bits_per_8bits"] for k,v in results.items()}
    clean=results["wiki_valid_clean"]["metrics"]["transport365"]["bits_per_8bits"]
    target=dict(clean_bpb=clean,target_bpb=1.5,target_met=clean<=1.5,
                all_panels_run=a.all_panels,delta_vs_contextual3=deltas,
                no_regression=all(v<=.03 for v in deltas.values()))
    print("TARGET_GATE",json.dumps(target),flush=True)
    # Persist the measured panels before the slower optional training/sampling.
    def stage_report(stage,distillation=None):
        path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+".tmp")
        tmp.write_text(json.dumps(dict(version="3.65",status=stage,transport_metadata=signature,
            target=target,results=results,transport_parity=transport_parity,checks=checks,
            distillation=distillation),indent=2,allow_nan=False))
        os.replace(tmp,path)
    stage_report("evaluation_complete")
    distillation=consolidate(a,model,source,original,atomic_save) if a.distill_bits else None
    if distillation:stage_report("consolidation_complete",distillation)
    generation={}
    prompts=(("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904),
             ("A man walked ",35605),("The world is ",35606),("One day, ",35607),("I would like ",35608))
    if a.samples:
        for mode in ("native","calibrated_small","calibrated_large","contextual3","transport365"):
            model.mode=mode;generation[mode]=[sample(model,prompt,seed) for prompt,seed in prompts[:a.samples]]
            print("GENERATION",mode,json.dumps(generation[mode]),flush=True)
    focus={}
    if a.probe_seeds:
        for mode in ("native","contextual3","transport365"):
            model.mode=mode
            focus[mode]=[sample(model,prompt,365100+i,length=a.probe_bytes)
                         for prompt in ("I would like ","I want ","I wish ","I hope ")
                         for i in range(a.probe_seeds)]
            print("FOCUS_PROBE",mode,json.dumps(focus[mode]),flush=True)
    assert fingerprint(trunk.state_dict())==original
    assert tuple(evidence_hash(v) for v in primes)==prime_hashes
    assert (dict_hash(small),dict_hash(large))==DICTIONARY_HASHES
    report=dict(version="3.65",status="complete",distillation=distillation,transport_metadata=signature,transport_parity=transport_parity,target=target,focus_probe=focus,device=a.device,scale=a.scale,known_checkpoint=known,weights_hash=original,
        native_cpu_device_delta=native_delta,native_checks=device_checks,hybrid_parity=parity,checks=checks,
        calibration_bpb=calibration,prime_hashes=prime_hashes,results=results,generation=generation,
        checkpoint_unchanged=True,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if a.device=="cuda" else None)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
