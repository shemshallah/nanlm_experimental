"""v3.40: continued native development from verified v3.39 full checkpoints."""
import argparse,hashlib,json,math,time,gc,os
from pathlib import Path
import numpy as np
import torch
from continue339 import restore,digest,step
from episodic337 import EpisodicField
from train337_wide import rawbits,audit,invariants
from audit338 import sample
from train295 import gaps
from model import detach

PARENT={
50:dict(weights="c78d23221ce312377bf577b5a45b70de361611f17a145ccb31646d512cf02722",
optimizer="30e52def436625cc7c2681e8a4cdb4614432a521232c9b1273d988fc9a14b165",
state="816c6e929c10980b48eba3ad6287c42d10e44158568eb64b0c02df34224ca694",
rng="641b3bdc66a1723337c1271208952a769a9b3ba31ea4ac743cdd6ebbc8841766"),
128:dict(weights="075b0900321fdcb7f11d457d5c749f9b73ad1911c8c0f2ab2d946373c456bdac",
optimizer="216b5713b9ba44d4a6d8febb4bf835fc6b5d7040d6ae87b4829f769b82ef2b6b",
state="f304a07cfa9d4b3dca0296925154b2cfeaba5ffb7e2d1fa179b0a2c401184c66",
rng="4a7f93014a6702823f6dd7efb750550af4ff93700b752afed96ed20260cae979")}
def save(path,model,opt,state,cursor,meta,hist,before,initial_samples):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    torch.save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),
                    state=detach(state),step=cursor,metadata=meta,
                    rng=torch.get_rng_state(),history=hist,before=before,
                    initial_samples=initial_samples),temp)
    os.replace(temp,path)
    return path.stat().st_size

def main():
    p=argparse.ArgumentParser()
    for k in ("parent","train","dev","out","checkpoint"):p.add_argument("--"+k,required=True)
    p.add_argument("--resume",default=None)
    p.add_argument("--scale",type=int,choices=(50,128),required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--eval-bits",type=int,default=16384)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    chunk=256;stage=524288;L=4*stage;steps=L//chunk
    train,th=rawbits(a.train);dev,dh=rawbits(a.dev)
    assert th!=dh and a.eval_bits%chunk==0
    # v3.39 trained on [0,1048576); v3.38 started at 1058940.
    # Use a disjoint conservative span; gaps consumes <= its block length.
    off=1058940+1048576
    assert off+L<=len(train)
    parts=[];schedule=[]
    for j in range(4):
        start=off+j*stage
        clean=j%2==0
        v=train[start:start+stage].copy() if clean else gaps(train,start,stage,np.random.default_rng(34001+j))
        assert len(v)==stage
        parts.append(v);schedule.append(dict(offset=start,bits=stage,condition="clean" if clean else "noise"))
    arr=np.concatenate(parts);x=torch.tensor(arr,dtype=torch.long)[None]
    meta=dict(parent_run=48723070902,scale=a.scale,mode="episodic",
              train_sha256=th,dev_sha256=dh,training_bits=L,
              cumulative_training_bits=2097152+L,chunk=chunk,steps=steps,
              threads=a.threads,schedule=schedule,train_stream_sha256=hashlib.sha256(arr.astype(np.uint8).tobytes()).hexdigest(),
              parent_digest=PARENT[a.scale],objective="native",
              reset_state_at_new_source=True)
    del parts,arr,train
    def dev_audit(model):
        return {c:audit(model,dev,chunk,a.eval_bits,c=="noise") for c in ("clean","noise")}
    def samples(model):
        return [sample(model,prompt,seed,32,1.) for prompt,seed in
                (("The meaning of ",34001),("In the beginning, ",34002),
                 ("The history of ",34003),("There was a time when ",34004))]
    start=time.monotonic()
    if a.resume:
        # Read metadata/history separately; release before reconstructing.
        q=torch.load(a.resume,map_location="cpu",weights_only=True)
        assert q["metadata"]==meta
        hist=q["history"];before=q["before"];initial_samples=q["initial_samples"]
        del q;gc.collect()
        model,opt,state,i=restore(a.resume,a.scale,meta)
        assert len(hist)==i
    else:
        q=torch.load(a.parent,map_location="cpu",weights_only=True)
        pm=q["metadata"];assert q["step"]==4096
        assert pm["scale"]==a.scale and pm["mode"]=="episodic"
        assert pm["train_sha256"]==th and pm["dev_sha256"]==dh
        assert (pm["offset"],pm["previous_offset"],pm["previous_span"],pm["training_bits"])==(0,1058940,1048576,1048576)
        del q;gc.collect()
        model,opt,state,i=restore(a.parent,a.scale,pm)
        actual=digest(model,opt,state)
        assert actual==PARENT[a.scale],actual
        # Noncontiguous new source: retain weights and Adam moments,
        # explicitly reset all transient state rather than invent continuity.
        state=None;i=0;hist=[]
        before=dev_audit(model);initial_samples=samples(model)
    model.train()
    while i<steps:
        b=x[:,i*chunk:(i+1)*chunk]
        state,loss=step(model,opt,state,b)
        i+=1;hist.append(loss)
        if i%64==0:print(a.scale,i,float(np.mean(hist[-64:])),flush=True)
        if i%(stage//chunk)==0:
            opt.zero_grad(set_to_none=True)
            size=save(a.checkpoint,model,opt,state,i,meta,hist,before,initial_samples)
            print("CHECKPOINT",i,size,flush=True)
    final=digest(model,opt,state)
    del opt,state;gc.collect()
    checks=invariants(model,x[:,:128])
    after=dev_audit(model);final_samples=samples(model)
    report=dict(metadata=meta,parameters=sum(p.numel() for p in model.parameters()),
                training_bits=L,cumulative_training_bits=meta["cumulative_training_bits"],
                before=before,after=after,initial_samples=initial_samples,
                final_samples=final_samples,checks=checks,final_digest=final,
                checkpoint_bytes=Path(a.checkpoint).stat().st_size,
                stage_mean_loss=[float(np.mean(hist[j*stage//chunk:(j+1)*stage//chunk])) for j in range(4)],
                seconds=time.monotonic()-start,history=hist)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)
if __name__=="__main__":main()
