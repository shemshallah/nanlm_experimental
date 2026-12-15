"""v3.77 read-only CPU/CUDA acceptance runner for multi-timescale symbiotic state.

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
from robust367 import RobustEvidence,operator_check as robust_check
from symbiotic370 import SymbioticPredictor,collect_calibration as collect_symbiotic370,fit_symbiotic,operator_check as symbiotic370_check
from symbiotic371 import RobustSymbioticPredictor,operator_check as symbiotic371_check
from symbiotic377 import StatefulSymbioticPredictor,collect_calibration as collect_stateful,fit_stateful,operator_check as symbiotic_check
from symbiotic378 import ResidualTransportPredictor,collect_residual_calibration,fit_residual,operator_check as residual_check
from transport365 import Transport,DisjointTransportView,Integrated,collect,fit as fit_transport,BASE,self_test as transport_check
from large362 import Calibration,operator_check
from evaluate349 import load_interface
from evaluate358 import TRAIN,LENGTH,evidence_hash,load_span
from evaluate361 import LEGACY_TRAIN,EXPECTED
from evaluate362 import calibration_data,fit,span,dict_hash,CAL_OFFSET,CAL_BITS
from evaluate363 import evaluate
from train343 import PARENT,WIKI_VALID
from train337_wide import rawbits
from train342_native import verify as native_verify,sha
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
    assert metadata.get("version")=="3.56" and metadata.get("mode")==a.lineage,("checkpoint lineage mismatch",metadata.get("version"),metadata.get("mode"),a.lineage)
    assert metadata.get("train_sha256")==TRAIN,("checkpoint training corpus mismatch",metadata.get("train_sha256"))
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
    from continue339 import fingerprint
    native_hash=fingerprint(parent.residual.trunk.state_dict())
    assert native_hash==EXPECTED[a.scale][a.lineage],("native checkpoint fingerprint mismatch",native_hash,EXPECTED[a.scale][a.lineage])
    del q,weights
    hashes={mode:load_interface(getattr(parent,mode),path,a.scale,mode,PARENT[a.scale],LEGACY_TRAIN)
            for mode,path in (("residual",a.residual),("posterior",a.posterior))}
    parent.sync_interfaces();parent.eval()
    return parent,hashes

def atomic_save(payload,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,tmp);os.replace(tmp,path)

def state_equal(a,b):
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,np.ndarray) and isinstance(b,np.ndarray):
        return a.shape==b.shape and np.array_equal(a,b)
    if isinstance(a,(tuple,list)) and isinstance(b,type(a)):
        return len(a)==len(b) and all(state_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(state_equal(a[k],b[k]) for k in a)
    return a==b

@torch.no_grad()
def verify(model,x):
    model.generated=False;model.mode="calibrated_large"
    p,state=model(x,None);laws={k:v.clone() for k,v in model.last_laws.items()}
    alt=x.clone();alt[:,64:]^=1;model(alt,None);other=dict(model.last_laws)
    _,left_state=model(x[:,:64],None);first=dict(model.last_laws)
    model(x[:,64:],left_state);second=dict(model.last_laws)
    checks={k:dict(causal=float((v[:,:64]-other[k][:,:64]).abs().max()),
        split=float((v-torch.cat((first[k],second[k]),1)).abs().max()),
        norm=float((v.exp().sum(-1)-1).abs().max())) for k,v in laws.items()}
    assert all(v["causal"]<5e-5 and v["split"]<5e-4 and v["norm"]<5e-5 for v in checks.values()),checks
    protected=clone_state(state[0][-1])
    model.generated=True
    try:
        _,generated_state=model(x,state)
        assert state_equal(protected,generated_state[0][-1]),"prequential router state changed during generation"
    finally:
        model.generated=False
    return checks

@torch.no_grad()
def sample(model,prompt,seed,length=32):
    model.generated=False;state=None
    x=torch.tensor(np.unpackbits(np.frombuffer(prompt.encode(),np.uint8)),dtype=torch.long)[None]
    for i in range(0,x.shape[1],256):_,state=model(x[:,i:i+256],state)
    protected=clone_state(state[0][-1])
    rng=torch.Generator().manual_seed(seed);bits=[];model.generated=True
    try:
        for _ in range(length):
            block=torch.zeros(1,8,dtype=torch.long);laws=[]
            for t in range(8):
                lp=model(block,clone_state(state))[0][0,t]
                bit=int(torch.multinomial(lp.softmax(-1),1,generator=rng))
                block[0,t]=bit;bits.append(bit);laws.append(lp)
            lp,state=model(block,state)
            assert float((lp[0]-torch.stack(laws)).abs().max())<5e-4
        assert state_equal(protected,state[0][-1]),"prequential router state changed during generation"
    finally:
        model.generated=False
    raw=np.packbits(np.asarray(bits,np.uint8)).tobytes()
    try:raw.decode("utf8");valid=True
    except UnicodeDecodeError:valid=False
    return dict(prompt=prompt,seed=seed,temperature=1.,generated_hex=raw.hex(),
        decoded_utf8=raw.decode("utf8",errors="replace"),valid_utf8=valid,
        printable_ascii_fraction=sum(32<=v<=126 or v in (9,10,13) for v in raw)/len(raw))

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","residual","posterior","train","valid","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--legacy-train",default="../../legacy/v0.27/data/train.txt")
    p.add_argument("--dev",default="../../legacy/v0.27/data/dev.txt")
    p.add_argument("--scale",type=int,choices=(50,128),default=50)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--lineage",choices=("control","recovery"),default="control")
    p.add_argument("--primes");p.add_argument("--delta62");p.add_argument("--delta63")
    p.add_argument("--adapted-in");p.add_argument("--adapted-out");p.add_argument("--expected-weights-hash")
    p.add_argument("--transport-cache",default="/content/drive/MyDrive/NaNLM_colab/transport365_index")
    p.add_argument("--transport-parity",action="store_true",help="Evaluate repaired disjoint retrieval inside the exact legacy gpu377 hybrid, reusing every legacy-fitted Fusion/router weight")
    p.add_argument("--chunk",type=int,default=256);p.add_argument("--eval-bits",type=int,default=65536)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--stateful-steps",type=int,default=1200)
    p.add_argument("--residual-steps",type=int,default=900)
    p.add_argument("--samples",type=int,default=4,choices=(0,4,8))
    p.add_argument("--all-panels",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--transport-swap-parity",action="store_true",
                   help="Evaluate legacy and repaired transport in the same frozen hybrid; no refit between arms")
    a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(37701)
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
    start=time.monotonic();assert operator_check() and router_check() and robust_check();transport_check();symbiotic370_check();symbiotic371_check();symbiotic_check();residual_check()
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
    # Reserve four disjoint quarters of the excluded training calibration span:
    # base calibrators, transport fusion, preserved v3.74 fusion, and new v3.77
    # controller. None of these bytes enter the transport retrieval index.
    fusion_bits=torch.tensor(span(a.train,CAL_OFFSET+CAL_BITS//4,CAL_BITS//4),dtype=torch.long)[None]
    fusion_rows=collect(base_model,transport,fusion_bits,a.chunk)
    fusion=fit_transport([fusion_rows],"cpu")
    integrated=Integrated(base_model,transport,fusion);integrated.eval()
    robust_model=RobustEvidence(integrated);robust_model.eval()
    # Preserve the existing v3.74 learned fusion and v3.75 prequential
    # controller. Their calibration span is disjoint from both earlier fits.
    symbiotic_bits=torch.tensor(span(a.train,CAL_OFFSET+CAL_BITS//2,CAL_BITS//4),dtype=torch.long)[None]
    symbiotic_rows=collect_symbiotic370(robust_model,symbiotic_bits,a.chunk)
    fusion370=fit_symbiotic(symbiotic_rows,steps=400)
    symbiotic370_model=SymbioticPredictor(robust_model,fusion370);symbiotic370_model.eval()
    symbiotic371_model=RobustSymbioticPredictor(symbiotic370_model);symbiotic371_model.eval()
    stateful_bits=torch.tensor(span(a.train,CAL_OFFSET+3*CAL_BITS//4,CAL_BITS//4),dtype=torch.long)[None]
    stateful_rows=collect_stateful(symbiotic371_model,stateful_bits,a.chunk)
    fusion3=fit_stateful(stateful_rows,steps=a.stateful_steps)
    model=StatefulSymbioticPredictor(symbiotic371_model,fusion3);model.eval()
    # v3.78 is trained in parallel on the same disjoint training-only quarter:
    # paired clean/corruption-augmented residual calibration, anchored exactly
    # to symbiotic371 rather than another six-way full-law arbitration.
    residual_rows=collect_residual_calibration(symbiotic371_model,stateful_bits,a.chunk)
    fusion378=fit_residual(residual_rows,steps=a.residual_steps)
    model378=ResidualTransportPredictor(symbiotic371_model,fusion378);model378.eval()
    # Paired transport parity: build a second view over the SAME immutable index.
    # Every trunk, dictionary, calibrator, prime, legacy-fitted Fusion and outer
    # router weight is shared unchanged. Only the Integrated retrieval reader
    # differs. This isolates the retrieval-law substitution from all retraining.
    repaired_model=None;repaired_model378=None
    if a.transport_parity:
        repaired_transport=DisjointTransportView(transport)
        repaired_integrated=Integrated(base_model,repaired_transport,fusion);repaired_integrated.eval()
        repaired_robust=RobustEvidence(repaired_integrated);repaired_robust.eval()
        repaired_symbiotic370=SymbioticPredictor(repaired_robust,fusion370);repaired_symbiotic370.eval()
        repaired_symbiotic371=RobustSymbioticPredictor(repaired_symbiotic370);repaired_symbiotic371.eval()
        repaired_model=StatefulSymbioticPredictor(repaired_symbiotic371,fusion3);repaired_model.eval()
        repaired_model378=ResidualTransportPredictor(repaired_symbiotic371,fusion378);repaired_model378.eval()
        # Probe both paths before panel evaluation; no candidate weights are fit.
        model.mode="transport365";model(probe,None)
        legacy_probe=model.last_laws["transport365"].clone()
        repaired_model.mode="transport365";repaired_model(probe,None)
        repaired_probe=repaired_model.last_laws["transport365"].clone()
        assert torch.isfinite(legacy_probe).all() and torch.isfinite(repaired_probe).all()
        assert torch.allclose(legacy_probe.exp().sum(-1),torch.ones_like(legacy_probe[...,0]),atol=5e-5,rtol=0)
        assert torch.allclose(repaired_probe.exp().sum(-1),torch.ones_like(repaired_probe[...,0]),atol=5e-5,rtol=0)
        print("TRANSPORT_PARITY_PAIR_READY",json.dumps({"shared":"trunk+dictionaries+calibrators+primes+legacy-trained transport Fusion+symbiotic370/371/377/378 weights","only_change":"Transport.read -> DisjointTransportView.read","legacy_probe_sha256":__import__("hashlib").sha256(legacy_probe.cpu().numpy().tobytes()).hexdigest(),"repaired_probe_sha256":__import__("hashlib").sha256(repaired_probe.cpu().numpy().tobytes()).hexdigest()}),flush=True)
    print("SYMBIOTIC378_TRAIN_ONLY_FIT",json.dumps({"positions":int(stateful_bits.numel()),"anchor":"symbiotic371","corruption_augmentation":["stale-match","conflicting-continuation","long-horizon-support-loss"],"transport":"bounded residual correction with fast/slow prequential recovery","steps":a.residual_steps}),flush=True)
    print("SYMBIOTIC377_TRAIN_ONLY_FIT",json.dumps({"positions":int(stateful_bits.numel()),"experts":["native","contextual3","transport365","robust367","symbiotic370","symbiotic371"],"preserved_layers":["v3.74 associative-memory/dual-geometry fusion","v3.75 prequential outer reliability router"],"fusion":"fast-medium-slow recurrent state + bounded residual specialists","steps":a.stateful_steps}),flush=True)
    # Compare a CPU reference against the hybrid implementation on the
    # exact same weights, dictionary, calibration and incoming primes.
    trunk.to("cpu")
    cpu_parent=MultiTransfer(parent,primes);cpu_parent.eval()
    cpu_base=ExtendedEvidence(cpu_parent,small,large,(c,d));cpu_base.eval()
    cpu_robust=RobustEvidence(cpu_base);cpu_robust.eval()
    cpu_symbiotic370=SymbioticPredictor(cpu_robust,fusion370);cpu_symbiotic370.eval()
    cpu_symbiotic371=RobustSymbioticPredictor(cpu_symbiotic370);cpu_symbiotic371.eval()
    cpu_model=StatefulSymbioticPredictor(cpu_symbiotic371,fusion3);cpu_model.eval()
    cpu_model(probe,None)
    laws={k:v.clone() for k,v in cpu_model.last_laws.items() if k in ("native","contextual3","transport365","robust367","symbiotic370","symbiotic371","symbiotic377")}
    trunk.to(a.device);model(probe,None)
    parity={k:float((v-model.last_laws[k]).abs().max()) for k,v in laws.items()}
    assert max(parity.values())<(.02 if a.device=="cuda" else 5e-5),parity
    checks=verify(model,probe)
    cpu_model378=ResidualTransportPredictor(cpu_symbiotic371,fusion378);cpu_model378.eval()
    cpu_model378.mode="symbiotic378";cpu_model378(probe,None)
    model378.mode="symbiotic378";model378(probe,None)
    parity378={k:float((cpu_model378.last_laws[k]-model378.last_laws[k]).abs().max()) for k in ("symbiotic371","symbiotic378","transport365")}
    assert max(parity378.values())<(.02 if a.device=="cuda" else 5e-5),parity378
    checks378=verify(model378,probe)
    print("HYBRID_ACCEPTANCE_PASS",json.dumps(dict(stateful377=dict(parity=parity,checks=checks),residual378=dict(parity=parity378,checks=checks378))),flush=True)
    if a.adapted_out:
        atomic_save(dict(version="3.67",scale=a.scale,weights_hash=original,interface_hashes=interfaces,
            dictionary_hashes=DICTIONARY_HASHES,source_sha256=(TRAIN,TRAIN,LEGACY_TRAIN),offsets=(16000000,32000000,6800000),
            prime_hashes=prime_hashes,primes=pack(primes),small=c.state_dict(),large=d.state_dict(),
            calibration_bpb=calibration),a.adapted_out)
    panels=[("wiki_valid_clean",wiki,False,True)]
    if a.all_panels:panels += [("wiki_valid_noise",wiki,True,True),("dev_clean",dev,False,False),("dev_noise",dev,True,False)]
    transport_swap_parity=None
    if a.transport_swap_parity:
        # Freeze every learned component first: trunk, dictionaries, both
        # calibrators, original Transport365 Fusion, robust/contextual
        # controllers, and both outer symbiotic fusions. Measure the incumbent
        # with the original read path, then replace ONLY the retrieval view.
        # No calibration, optimizer step, checkpoint mutation, or refit occurs
        # between the two panel evaluations.
        legacy_results={k:evaluate(model,data,a.chunk,a.eval_bits,noisy,external)
                        for k,data,noisy,external in panels}
        legacy_results378={k:evaluate(model378,data,a.chunk,a.eval_bits,noisy,external)
                           for k,data,noisy,external in panels}
        integrated.transport=DisjointTransportView(transport)
        repaired_results={k:evaluate(model,data,a.chunk,a.eval_bits,noisy,external)
                          for k,data,noisy,external in panels}
        repaired_results378={k:evaluate(model378,data,a.chunk,a.eval_bits,noisy,external)
                             for k,data,noisy,external in panels}
        integrated.transport=transport
        def panel_delta(before,after):
            out={}
            for panel in before:
                names=before[panel]["metrics"]
                out[panel]={name:float(after[panel]["metrics"][name]["bits_per_8bits"]-
                                       names[name]["bits_per_8bits"])
                            for name in names}
            return out
        transport_swap_parity=dict(
            invariant="same hybrid weights/calibrators/dictionaries; only Integrated.transport.read changes",
            refit_between_arms=False,
            legacy_stateful377=legacy_results,
            repaired_stateful377=repaired_results,
            delta_bpb_stateful377=panel_delta(legacy_results,repaired_results),
            legacy_residual378=legacy_results378,
            repaired_residual378=repaired_results378,
            delta_bpb_residual378=panel_delta(legacy_results378,repaired_results378))
        results,results378=legacy_results,legacy_results378
        print("TRANSPORT_SWAP_PARITY",json.dumps(transport_swap_parity),flush=True)
    else:
        results={k:evaluate(model,data,a.chunk,a.eval_bits,noisy,external) for k,data,noisy,external in panels}
        results378={k:evaluate(model378,data,a.chunk,a.eval_bits,noisy,external) for k,data,noisy,external in panels}
    repaired_results={};repaired_results378={};transport_pair_metrics={}
    if a.transport_parity:
        repaired_results={k:evaluate(repaired_model,data,a.chunk,a.eval_bits,noisy,external) for k,data,noisy,external in panels}
        repaired_results378={k:evaluate(repaired_model378,data,a.chunk,a.eval_bits,noisy,external) for k,data,noisy,external in panels}
        for panel_name in results:
            legacy_metrics=results[panel_name]["metrics"]
            candidate_metrics=repaired_results[panel_name]["metrics"]
            legacy_residual=results378[panel_name]["metrics"]
            candidate_residual=repaired_results378[panel_name]["metrics"]
            transport_pair_metrics[panel_name]={}
            for law in ("transport365","robust367","symbiotic370","symbiotic371","symbiotic377"):
                if law in legacy_metrics and law in candidate_metrics:
                    old=float(legacy_metrics[law]["bits_per_8bits"]);new=float(candidate_metrics[law]["bits_per_8bits"])
                    transport_pair_metrics[panel_name][law]={"legacy_bpb":old,"repaired_bpb":new,"delta_bpb":new-old}
            for law in ("symbiotic371","symbiotic378","transport365"):
                if law in legacy_residual and law in candidate_residual:
                    old=float(legacy_residual[law]["bits_per_8bits"]);new=float(candidate_residual[law]["bits_per_8bits"])
                    transport_pair_metrics[panel_name]["residual_"+law]={"legacy_bpb":old,"repaired_bpb":new,"delta_bpb":new-old}
        print("TRANSPORT_PARITY_METRICS",json.dumps(transport_pair_metrics),flush=True)
    generation={}
    prompts=(("The meaning of ",34501),("There was a time when ",34502),("The history of ",34903),("In the beginning, ",34904),
             ("A man walked ",35605),("The world is ",35606),("One day, ",35607),("I would like ",35608))
    generation378={}
    if a.samples:
        for mode in ("native","calibrated_small","calibrated_large","contextual3","transport365","robust367","symbiotic370","symbiotic371","symbiotic377"):
            model.mode=mode;generation[mode]=[sample(model,prompt,seed) for prompt,seed in prompts[:a.samples]]
            print("GENERATION",mode,json.dumps(generation[mode]),flush=True)
        model378.mode="symbiotic378"
        generation378["symbiotic378"]=[sample(model378,prompt,seed) for prompt,seed in prompts[:a.samples]]
        print("GENERATION","symbiotic378",json.dumps(generation378["symbiotic378"]),flush=True)
    assert fingerprint(trunk.state_dict())==original
    assert tuple(evidence_hash(v) for v in primes)==prime_hashes
    assert (dict_hash(small),dict_hash(large))==DICTIONARY_HASHES
    report=dict(version="3.78-transport-parity" if a.transport_parity else "3.78",transport_parity_enabled=bool(a.transport_parity),transport_parity_metrics=transport_pair_metrics if a.transport_parity else None,repaired_results={"stateful377":repaired_results,"residual378":repaired_results378} if a.transport_parity else None,device=a.device,scale=a.scale,known_checkpoint=known,weights_hash=original,expected_weights_hash=a.expected_weights_hash,fusion_stack="v3.74_symbiotic370 + v3.75_symbiotic371 + v3.77 comparator + v3.78 sym371-anchored residual transport",symbiotic370_calibration_bits=int(symbiotic_bits.numel()),stateful_calibration_bits=int(stateful_bits.numel()),
        native_cpu_device_delta=native_delta,native_checks=device_checks,hybrid_parity={"stateful377":parity,"residual378":parity378},checks={"stateful377":checks,"residual378":checks378},
        calibration_bpb=calibration,prime_hashes=prime_hashes,transport_swap_parity=transport_swap_parity,results={"stateful377":results,"residual378":results378},generation={"stateful377":generation,"residual378":generation378},
        residual_mean_alpha=float(model378.last_alpha.mean()) if model378.last_alpha is not None else None,residual_reliability={k:v.tolist() for k,v in model378.last_reliability.items()} if model378.last_reliability is not None else None,
        router_diagnostics=model.last_router,symbiotic_mean_weights=model.last_weights.mean(dim=(0,1)).tolist(),transport_experts=list(BASE),transport_cache_hit=transport.cache_hit,transport_cache=a.transport_cache,gpu=torch.cuda.get_device_name(0) if a.device=="cuda" else None,
        checkpoint_unchanged=True,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if a.device=="cuda" else None)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
