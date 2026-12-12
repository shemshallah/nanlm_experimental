"""Separate native consolidation candidate. Never updates the teacher or parent."""
import math
import time
import numpy as np
import torch
from nangenesis341 import NaNGenesis
from model import detach
from train342_native import cpu,verify,evaluate,Stream
from continue339 import fingerprint

def consolidate(a,teacher,source,original,atomic_save):
    assert a.distill_bits>0 and a.distill_bits%a.chunk==0
    # Four independent train-only spans, outside all v3.65 index/calibration spans.
    offsets=(485_000_000,495_000_000,505_000_000,515_000_000)
    assert max(offsets)+a.distill_bits//8<=len(source)
    rows=[];teacher.mode="transport365";teacher.generated=False
    started=time.monotonic()
    with torch.no_grad():
        for off in offsets:
            x=torch.tensor(np.unpackbits(source[off:off+a.distill_bits//8]),dtype=torch.long)[None]
            state=None;parts=[]
            for b in x.split(a.chunk,dim=1):
                lp,state=teacher(b,state);parts.append(lp.detach().cpu())
            rows.append((x,torch.cat(parts,1)))
            print("DISTILL_TEACHER_SPAN",off,a.distill_bits,flush=True)
    def train_arm(distilled):
        torch.manual_seed(36503)
        if a.device=="cuda":torch.cuda.manual_seed_all(36503)
        parent=torch.load(a.parent,map_location="cpu",weights_only=True)
        student=NaNGenesis(a.scale);student.load_state_dict(parent.get("weights",parent.get("state_dict")),strict=True)
        assert fingerprint(student.state_dict())==original
        meta=parent["metadata"]
        inherited=int(meta.get("cumulative_training_bits",parent.get("parent_bits",0)+parent.get("step",0)*meta.get("batch",0)*meta.get("chunk",0)))
        if not inherited:inherited=int(meta.get("training_bits",0)+(meta.get("parent") or {}).get("training_bits",0))
        student.to(a.device);opt=torch.optim.AdamW(student.parameters(),lr=a.distill_lr,foreach=False)
        restored="optimizer" in parent
        if restored:opt.load_state_dict(parent["optimizer"])
        for group in opt.param_groups:group["lr"]=a.distill_lr
        del parent
        valid=Stream(a.valid,1,a.chunk,128,0)
        before=evaluate(student,valid,torch.device(a.device))
        student.train();step=0;total=0
        for x,soft in rows:
            state=None
            for b,t in zip(x.split(a.chunk,1),soft.split(a.chunk,1)):
                b=b.to(a.device);t=t.to(a.device)
                n,state,e,k,_=student(b,state)
                hard=-n.gather(-1,b[...,None]).mean()
                soft_ce=-(t.exp()*n).sum(-1).mean()
                aux=-e[1].gather(-1,b[:,None,:,None].expand(-1,e[1].shape[1],-1,-1)).mean()
                loss=((.55*hard+.45*soft_ce) if distilled else hard)+.125*aux
                opt.zero_grad(set_to_none=True);loss.backward()
                gn=torch.nn.utils.clip_grad_norm_(student.parameters(),1.,error_if_nonfinite=True)
                opt.step();state=detach(state);step+=1;total+=b.numel()
                if step%64==0:print("DISTILL_TRAIN" if distilled else "CONTROL_TRAIN",step,float(hard.detach()*8/math.log(2)),float(gn),flush=True)
        after=evaluate(student,valid,torch.device(a.device))
        return student,opt,meta,inherited,restored,before,after,step,total
    control,control_opt,_,_,_,control_before,control_after,control_steps,control_bits=train_arm(False)
    del control,control_opt
    if a.device=="cuda":torch.cuda.empty_cache()
    student,opt,meta,inherited,restored,before,after,step,total=train_arm(True)
    assert before==control_before and step==control_steps and total==control_bits
    probe=rows[0][0][:,:128]
    active,checks=verify(student,probe.to(a.device))
    student.to("cpu");ref,_=verify(student,probe)
    delta=float((active-ref).abs().max());assert delta<(.005 if a.device=="cuda" else 5e-5)
    final_hash=fingerprint(student.state_dict())
    report=dict(before=before,after=after,control_after=control_after,
        teacher_transfer_gain_bpb=control_after["bits_per_byte"]-after["bits_per_byte"],
        beats_matched_control=after["bits_per_byte"]<control_after["bits_per_byte"],
        bits=total,steps=step,parent_hash=original,
        weights_hash=final_hash,optimizer_restored=restored,parity=delta,checks=checks,
        native_validation_improved=after["bits_per_byte"]<before["bits_per_byte"],
        seconds=time.monotonic()-started)
    metadata=dict(version="3.65-distill",scale=a.scale,mode="consolidation",
        parent_hash=original,train_sha256=meta.get("train_sha256"),valid_sha256=meta.get("valid_sha256"),
        cumulative_training_bits=inherited+total,training_bits=total,offsets=offsets,
        batch=1,chunk=a.chunk,steps=step)
    # This is a candidate parent, not a mid-chunk --resume file.
    atomic_save(dict(weights=cpu(student.state_dict()),optimizer=cpu(opt.state_dict()),
        metadata=metadata,step=step,parent_bits=inherited,distillation=report),a.distill_out)
    print("DISTILL_CANDIDATE",report,flush=True)
    return report
