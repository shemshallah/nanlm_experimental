"""v3.70 transport-primary CPU/CUDA hybrid and symbiotic-only quick runner.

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
from robust367 import RobustEvidence,operator_check as robust_check
from symbiotic371 import RobustSymbioticPredictor,operator_check as symbiotic371_check
from symbiotic372 import BidirectionalObserverPredictor,operator_check as symbiotic372_check
from symbiotic370 import SymbioticPredictor,collect_calibration,fit_symbiotic,fusion_features,operator_check as symbiotic_check
from transport365 import Transport,Integrated,collect,fit as fit_transport,BASE,self_test as transport_check
from large362 import Calibration,operator_check
from evaluate349 import load_interface
from evaluate358 import TRAIN,LENGTH,evidence_hash,load_span
from evaluate361 import LEGACY_TRAIN
from evaluate362 import calibration_data,fit,span,dict_hash,CAL_OFFSET,CAL_BITS
from evaluate363 import verify,evaluate,sample
from train343 import PARENT,WIKI_VALID
from train337_wide import rawbits
from train342_native import verify as native_verify,sha
from train295 import gaps
from continue339 import fingerprint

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
    metadata=q.get("metadata",{}) if isinstance(q,dict) else {}
    saved_scale=metadata.get("scale",q.get("scale") if isinstance(q,dict) else None)
    assert saved_scale==a.scale,("checkpoint scale mismatch",saved_scale,a.scale)
    weights=None
    for key in ("weights","state_dict","model_state_dict","trunk_state_dict","model","trunk"):
        value=q.get(key) if isinstance(q,dict) else None
        if isinstance(value,dict) and value:
            weights=value
            break
    if weights is None and isinstance(q,dict) and q and all(torch.is_tensor(v) for v in q.values()):
        weights=q
    assert weights is not None,"checkpoint does not expose a recognizable native state dict"
    if any(k.startswith("module.") for k in weights):
        weights={k.removeprefix("module."):v for k,v in weights.items()}
    if any(k.startswith("residual.trunk.") for k in weights):
        weights={k.removeprefix("residual.trunk."):v for k,v in weights.items() if k.startswith("residual.trunk.")}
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
    p.add_argument("--adapted-in");p.add_argument("--adapted-out");p.add_argument("--expected-weights-hash")
    p.add_argument("--transport-cache",default="/content/drive/MyDrive/NaNLM_colab/transport365_index")
    p.add_argument("--chunk",type=int,default=256);p.add_argument("--eval-bits",type=int,default=65536)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--samples",type=int,default=1,choices=(0,1,2,4,8))
    p.add_argument("--symbiotic-only",action="store_true")
    p.add_argument("--correction-ablation",action="store_true",help="evaluate matched v3.75 with its residual correction head disabled")
    p.add_argument("--retrieval-ablation",action="store_true",help="evaluate matched v3.76 with direct associative expert arbitration disabled")
    p.add_argument("--integrity-ablation",action="store_true",help="paired v3.72-integrity ablation; disables only the learned transport trust prior")
    p.add_argument("--observer372",action="store_true")
    p.add_argument("--all-panels",action="store_true")
    a=p.parse_args()
    assert not a.correction_ablation or (a.symbiotic_only and not a.observer372), "--correction-ablation requires --symbiotic-only and the default v3.71 outer router"
    assert not a.retrieval_ablation or (a.symbiotic_only and not a.observer372 and not a.correction_ablation), "--retrieval-ablation requires --symbiotic-only, v3.71 outer router, and no simultaneous correction ablation"
    assert not a.integrity_ablation or (a.symbiotic_only and not a.observer372 and not a.correction_ablation and not a.retrieval_ablation), "--integrity-ablation requires --symbiotic-only, v3.71 outer router, and no other ablation"
    torch.set_num_threads(a.threads);torch.manual_seed(36701)
    assert a.chunk>=64 and a.chunk%8==0 and LENGTH%a.chunk==0 and CAL_BITS%a.chunk==0 and a.eval_bits%a.chunk==0
    paths=[a.primes,a.delta62,a.delta63]
    assert not any(paths) or all(paths),"supply all three verified promotion artifacts or none"
    known=all(paths)
    assert not(known and (a.adapted_in or a.adapted_out))
    protected_paths={Path(x).resolve() for x in [a.parent,a.residual,a.posterior,a.train,a.valid,a.legacy_train,a.dev,*paths,a.adapted_in] if x}
    outputs=[Path(x).resolve() for x in (a.out,a.adapted_out) if x]
    assert len(outputs)==len(set(outputs)) and not protected_paths.intersection(outputs),"refuse to overwrite input"
    if a.device=="cuda":
        assert torch.cuda.is_available(),"CUDA unavailable"
        gpu_name=torch.cuda.get_device_name(0)
        assert "T4" in gpu_name,("Expected Tesla T4 for this handoff",gpu_name)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.manual_seed_all(36701);torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();assert operator_check() and router_check() and robust_check();transport_check();symbiotic_check();symbiotic371_check();symbiotic372_check()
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
    if a.expected_weights_hash:
        assert original.startswith(a.expected_weights_hash),("native checkpoint hash mismatch",original,a.expected_weights_hash)
    cpu_ref,cpu_checks=native_verify(trunk,probe)
    trunk.to(a.device)
    device_ref,device_checks=native_verify(trunk,probe.to(a.device))
    native_delta=float((cpu_ref-device_ref).abs().max())
    assert native_delta<.005,("native CPU/device parity",native_delta)
    print("NATIVE_DEVICE_PASS",original,native_delta,device_checks,flush=True)
    if not known:
        if a.adapted_in:
            q=torch.load(a.adapted_in,map_location="cpu",weights_only=True)
            assert q["version"]=="3.67" and q["scale"]==a.scale and q["weights_hash"]==original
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
        cal=torch.tensor(span(a.train,CAL_OFFSET,CAL_BITS//4),dtype=torch.long)[None]
        p,f,g=calibration_data(hybrid,small,large,cal,a.chunk)
        c,cb=fit(f,p,cal);d,db=fit(g,p,cal)
        calibration=[float(-p.gather(-1,cal[...,None]).mean()*8/math.log(2)),cb,db]
        print("TRAIN_ONLY_CALIBRATION",calibration,flush=True)
    c.eval();d.eval();c.requires_grad_(False);d.requires_grad_(False)
    base_model=ExtendedEvidence(hybrid,small,large,(c,d));base_model.eval()
    # Exclude fusion-calibration bytes from the transport index.
    raw=np.memmap(a.train,mode="r",dtype=np.uint8)
    lo=CAL_OFFSET//8;hi=(CAL_OFFSET+CAL_BITS)//8
    transport_raw=np.concatenate((raw[:lo],raw[hi:]))
    del raw
    transport=Transport(transport_raw,cache_dir=a.transport_cache,cache_key=f"{TRAIN}:{CAL_OFFSET}:{CAL_BITS}")
    del transport_raw
    # Three disjoint training-only calibration regions: base calibrators,
    # transport Fusion, then final symbiotic gate. All are excluded from index.
    fusion_bits=torch.tensor(span(a.train,CAL_OFFSET+CAL_BITS//4,CAL_BITS//4),dtype=torch.long)[None]
    fusion_rows=collect(base_model,transport,fusion_bits,a.chunk)
    fusion=fit_transport([fusion_rows],"cpu")
    integrated=Integrated(base_model,transport,fusion);integrated.eval()
    robust_model=RobustEvidence(integrated);robust_model.eval()
    symbiotic_bits=torch.tensor(span(a.train,CAL_OFFSET+CAL_BITS//2,CAL_BITS//2),dtype=torch.long)[None]
    symbiotic_rows=collect_calibration(robust_model,symbiotic_bits,a.chunk)
    fusion3=fit_symbiotic(symbiotic_rows,steps=400)
    symbiotic_model=SymbioticPredictor(robust_model,fusion3);symbiotic_model.eval()
    model=(BidirectionalObserverPredictor(symbiotic_model) if a.observer372 else RobustSymbioticPredictor(symbiotic_model));model.eval()
    output_mode="symbiotic372" if a.observer372 else "symbiotic371"
    calibration_weights=fusion3.weights(fusion_features(symbiotic_rows[0],symbiotic_rows[1])).mean(dim=(0,1))
    assert calibration_weights[2] > calibration_weights[0] and calibration_weights[2] > calibration_weights[1], calibration_weights.tolist()
    print("SYMBIOTIC370_TRAIN_ONLY_FIT",json.dumps({"positions":int(symbiotic_bits.numel()),"experts":["native","contextual3","transport365"],"fusion":"transport-primary-log-opinion-pool-plus-prequential-outer-router","mean_weights":calibration_weights.tolist()}),flush=True)
    # Compare a CPU reference against the hybrid implementation on the
    # exact same weights, dictionary, calibration and incoming primes.
    trunk.to("cpu")
    cpu_parent=MultiTransfer(parent,primes);cpu_parent.eval()
    cpu_base=ExtendedEvidence(cpu_parent,small,large,(c,d));cpu_base.eval()
    cpu_model=RobustEvidence(cpu_base);cpu_model.eval()
    cpu_model(probe,None);laws={k:v.clone() for k,v in cpu_model.last_laws.items() if k!="robust367"}
    trunk.to(a.device);model(probe,None)
    parity={k:float((v-model.last_laws[k]).abs().max()) for k,v in laws.items()}
    assert max(parity.values())<(.02 if a.device=="cuda" else 5e-5),parity
    checks=verify(model,probe)
    print("HYBRID_ACCEPTANCE_PASS",json.dumps(dict(parity=parity,checks=checks)),flush=True)
    if a.adapted_out:
        atomic_save(dict(version="3.67",scale=a.scale,weights_hash=original,interface_hashes=interfaces,
            dictionary_hashes=DICTIONARY_HASHES,source_sha256=(TRAIN,TRAIN,LEGACY_TRAIN),offsets=(16000000,32000000,6800000),
            prime_hashes=prime_hashes,primes=pack(primes),small=c.state_dict(),large=d.state_dict(),
            calibration_bpb=calibration),a.adapted_out)
    def evaluate_symbiotic(data, noisy, label):
        model.mode=output_mode;model.generated=False;s=None
        off=((len(data)-a.eval_bits)//4)//8*8
        segment=gaps(data,off,a.eval_bits,np.random.default_rng(37071)) if noisy else data[off:off+a.eval_bits]
        x=torch.tensor(segment,dtype=torch.long)[None]
        total=correct=all8=0.0
        weight_trace=[]
        for i in range(0,a.eval_bits,a.chunk):
            block=x[:,i:i+a.chunk];lp,s=model(block,s)
            total += float(-lp.gather(-1,block[...,None]).sum()/math.log(2))
            right=lp.argmax(-1)==block
            correct += int(right.sum());all8 += int(right.reshape(-1,8).all(-1).sum())
            rd=model.last_router
            weight_trace.append({"start":i,"end":i+block.shape[1],
                                 "mean_weights":rd["mean_weights"],
                                 "mean_corruption_probability":rd.get("mean_corruption_probability"),
                                 "final_corruption_probability":rd.get("final_corruption_probability"),
                                 "entry_trace":rd.get("entry_trace"),
                                 "recovery_trace":rd.get("recovery_trace"),
                                 "pooling_alpha_mean":float(model.last_pooling.mean()) if getattr(model,"last_pooling",None) is not None else None,
                                 "associative_memory_confidence":float(model.base.last_associative_confidence) if getattr(getattr(model,"base",None),"last_associative_confidence",None) is not None else None,
                                 "correction_abs_mean":float(model.base.fusion.last_correction.abs().mean()) if getattr(getattr(model,"base",None),"fusion",None) is not None and getattr(model.base.fusion,"last_correction",None) is not None else None,
                                 "correction_abs_max":float(model.base.fusion.last_correction.abs().max()) if getattr(getattr(model,"base",None),"fusion",None) is not None and getattr(model.base.fusion,"last_correction",None) is not None else None,
                                 "retrieval_bias_abs_mean":float(model.base.fusion.last_retrieval_bias.abs().mean()) if getattr(getattr(model,"base",None),"fusion",None) is not None and getattr(model.base.fusion,"last_retrieval_bias",None) is not None else None,
                                 "retrieval_bias_abs_max":float(model.base.fusion.last_retrieval_bias.abs().max()) if getattr(getattr(model,"base",None),"fusion",None) is not None and getattr(model.base.fusion,"last_retrieval_bias",None) is not None else None,
                                 "integrity_bad_probability_mean":float(model.base.base.last_integrity_bad_probability.mean()) if getattr(getattr(model.base,"base",None),"last_integrity_bad_probability",None) is not None else None,
                                 "integrity_bad_probability_max":float(model.base.base.last_integrity_bad_probability.max()) if getattr(getattr(model.base,"base",None),"last_integrity_bad_probability",None) is not None else None})
        outer_mean=np.asarray([v["mean_weights"] for v in weight_trace],dtype=np.float64).mean(0).tolist()
        result={"label":label,"offset":off,"bits":a.eval_bits,
                "bits_per_8bits":8*total/a.eval_bits,
                "bit_accuracy":correct/a.eval_bits,
                "all8_correct":8*all8/a.eval_bits,
                "outer_router_mean_weights":outer_mean,
                "outer_router_weights_by_chunk":weight_trace}
        print("SYMBIOTIC_ONLY_EVAL",json.dumps(result),flush=True)
        return result
    if a.symbiotic_only:
        results={"wiki_valid_clean":evaluate_symbiotic(wiki,False,"wiki_valid_clean"),
                 "wiki_valid_noise":evaluate_symbiotic(wiki,True,"wiki_valid_noise")}
        if a.correction_ablation:
            # Paired ablation: same fitted gate, memory, native checkpoint,
            # transport cache, offsets, and corruption seed. Only the final
            # bounded log-odds correction is disabled for the control pass.
            head=model.base.fusion.innovation_corrector[-1]
            saved_weight=head.weight.detach().clone()
            saved_bias=head.bias.detach().clone()
            try:
                with torch.no_grad():
                    head.weight.zero_();head.bias.zero_()
                ablated={"wiki_valid_clean":evaluate_symbiotic(wiki,False,"wiki_valid_clean_correction_disabled"),
                         "wiki_valid_noise":evaluate_symbiotic(wiki,True,"wiki_valid_noise_correction_disabled")}
            finally:
                with torch.no_grad():
                    head.weight.copy_(saved_weight);head.bias.copy_(saved_bias)
            results["innovation_corrector_disabled"]=ablated
            print("V375_PAIRED_CORRECTION_ABLATION",json.dumps({
                "enabled":{k:v["bits_per_8bits"] for k,v in results.items() if k.startswith("wiki_valid_")},
                "disabled":{k:v["bits_per_8bits"] for k,v in ablated.items()},
                "same_fitted_fusion_and_streams":True}),flush=True)
        if a.retrieval_ablation:
            # Isolate direct v3.76 retrieval-to-expert-logit arbitration.
            # Keep the associative memory itself and every other parameter fixed.
            head=model.base.fusion.retrieval_arbitrator[-1]
            saved_weight=head.weight.detach().clone()
            saved_bias=head.bias.detach().clone()
            try:
                with torch.no_grad():
                    head.weight.zero_();head.bias.zero_()
                ablated={"wiki_valid_clean":evaluate_symbiotic(wiki,False,"wiki_valid_clean"),
                         "wiki_valid_noise":evaluate_symbiotic(wiki,True,"wiki_valid_noise")}
            finally:
                with torch.no_grad():
                    head.weight.copy_(saved_weight);head.bias.copy_(saved_bias)
            results["retrieval_arbitrator_disabled"]=ablated
            print("V376_PAIRED_RETRIEVAL_ABLATION",json.dumps({
                "enabled":{k:v["bits_per_8bits"] for k,v in results.items() if k.startswith("wiki_valid_")},
                "disabled":{k:v["bits_per_8bits"] for k,v in ablated.items()},
                "same_fitted_fusion_memory_and_streams":True}),flush=True)
        if a.integrity_ablation:
            # Isolate the learned v3.72-integrity prior. Preserve the fixed
            # support/agreement baseline, all fusion heads, state, cache,
            # checkpoint, offsets, and corruption RNG seed.
            router=model.base.base
            saved_enabled=router.integrity_enabled
            try:
                router.integrity_enabled=False
                ablated={"wiki_valid_clean":evaluate_symbiotic(wiki,False,"wiki_valid_clean_integrity_disabled"),
                         "wiki_valid_noise":evaluate_symbiotic(wiki,True,"wiki_valid_noise_integrity_disabled")}
            finally:
                router.integrity_enabled=saved_enabled
            results["learned_integrity_disabled"]=ablated
            print("V372_PAIRED_INTEGRITY_ABLATION",json.dumps({
                "enabled":{k:v["bits_per_8bits"] for k,v in results.items() if k.startswith("wiki_valid_")},
                "disabled":{k:v["bits_per_8bits"] for k,v in ablated.items()},
                "same_checkpoint_fusion_and_streams":True,
                "fixed_support_agreement_heuristic_retained":True}),flush=True)
    else:
        panels=[("wiki_valid_clean",wiki,False,True)]
        if a.all_panels:panels += [("wiki_valid_noise",wiki,True,True),("dev_clean",dev,False,False),("dev_noise",dev,True,False)]
        results={k:evaluate(model,data,a.chunk,a.eval_bits,noisy,external) for k,data,noisy,external in panels}
    generation={}
    prompts=(("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904),
             ("A man walked ",35605),("The world is ",35606),("One day, ",35607),("I would like ",35608))
    if a.samples:
        modes=(output_mode,) if a.symbiotic_only else ("native","calibrated_small","calibrated_large","contextual3","transport365","robust367","symbiotic370",output_mode)
        for mode in modes:
            model.mode=mode;generation[mode]=[sample(model,prompt,seed) for prompt,seed in prompts[:a.samples]]
            print("GENERATION",mode,json.dumps(generation[mode]),flush=True)
    assert fingerprint(trunk.state_dict())==original
    assert tuple(evidence_hash(v) for v in primes)==prime_hashes
    assert (dict_hash(small),dict_hash(large))==DICTIONARY_HASHES
    report=dict(version=("3.72" if a.observer372 else "3.71"),device=a.device,scale=a.scale,known_checkpoint=known,weights_hash=original,expected_weights_hash=a.expected_weights_hash,three_way_fusion=("symbiotic370_transport_primary_log_opinion_pool_with_bidirectional_observer" if a.observer372 else "symbiotic370_transport_primary_log_opinion_pool_with_prequential_outer_router"),symbiotic_calibration_bits=int(symbiotic_bits.numel()),
        native_cpu_device_delta=native_delta,native_checks=device_checks,hybrid_parity=parity,checks=checks,
        calibration_bpb=calibration,prime_hashes=prime_hashes,results=results,generation=generation,
        inner_fusion_version="3.76",integrity_prior_version="3.72-integrity",pooling_alpha_mean=float(model.last_pooling.mean()) if getattr(model,"last_pooling",None) is not None else None,
        associative_memory_confidence=float(model.base.last_associative_confidence) if getattr(getattr(model,"base",None),"last_associative_confidence",None) is not None else None,
        router_diagnostics=model.last_router,inner_router_diagnostics=model.last_inner_router,symbiotic_mean_weights=model.last_weights.mean(dim=(0,1)).tolist(),symbiotic_calibration_mean_weights=calibration_weights.tolist(),transport_experts=list(BASE),transport_cache_hit=transport.cache_hit,transport_cache=a.transport_cache,gpu=torch.cuda.get_device_name(0) if a.device=="cuda" else None,
        checkpoint_unchanged=True,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if a.device=="cuda" else None)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
