"""Matched six-bank fresh-weight operator experiments; CPU reference."""
import argparse,hashlib,json,math,time,os
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from train_morph import gaps,depthmix,combine
from morphology import Context,Suffix
from multiscale_bits import MultiLattice
from model import detach
from symbiotic293 import SymbioticLattice,Fusion
from predictive_operators import Operators,Sparse,NeuralOperator

def stats(arr,mode):
    rows=[]
    for b in arr:
        if mode=='suffix':r=Suffix().run(b)
        elif mode.startswith('mix_'):r=Operators(mode[4:]).run(b)
        else:
            r=Context(32).run(b)
            if mode=='joint_sparse':r=np.concatenate((r,Sparse().run(b),Sparse(True).run(b)),1)
        rows.append(r)
    return torch.tensor(np.stack(rows))

def predict(n,b,c,mode,state):
    if mode=='depth32':return depthmix(n,c,b,state)
    if mode in ('suffix','mix_literal','mix_sparse'):return combine(n,c,b,state)
    if state is None:state=[NeuralOperator(c.shape[-2]) for _ in range(b.shape[0])]
    l=(n[...,1]-n[...,0]).clamp(-8,8)
    a=np.stack([op.run(bb,cc,ll) for op,bb,cc,ll in zip(state,b.detach().cpu().numpy(),c.detach().cpu().numpy(),l.detach().cpu().numpy())]);a=torch.as_tensor(a,device=n.device)
    z=(a[...,0]+a[...,1]*l).clamp(-16,16);return torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1),state

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['base','directional','episodic','full','shuffled','hybrid','raw'],default='base');p.add_argument('--seed',type=int,default=29301);p.add_argument('--width',type=int,default=48);p.add_argument('--steps',type=int,default=60);p.add_argument('--batch',type=int,default=4);p.add_argument('--chunk',type=int,default=128);p.add_argument('--eval-bits',type=int,default=2048);p.add_argument('--capacity',type=int,default=256);p.add_argument('--rank',type=int,default=4);p.add_argument('--dev',default='corpus/fresh291.bin');p.add_argument('--train',default='corpus/train.bin');p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);B,T=a.batch,a.chunk
    raw=[Path(f).read_bytes() for f in (a.train,a.dev)];tr,dv=[np.unpackbits(np.frombuffer(r,np.uint8)) for r in raw];starts=np.arange(B)*(len(tr)//B)+rng.integers(0,8,B);assert starts[-1]+a.steps*T<=len(tr);arr=np.stack([gaps(tr,i,a.steps*T,rng) for i in starts]);x=torch.tensor(arr).long();t0=time.monotonic();c=stats(arr,'joint_literal');model=SymbioticLattice(a.width,a.rank);opt=torch.optim.AdamW(model.parameters(),lr=.001);s=None;fusion=Fusion(a.mode,a.capacity);hist=[]
    for i in range(a.steps):
        b=x[:,i*T:(i+1)*T];cc=c[:,i*T:(i+1)*T];n,s,e,k=model(b,s);lp=fusion.forward(n,b,cc,k);loss=-lp.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean()-.25*e[1].gather(-1,b[:,None,:,None].expand(-1,8,-1,-1)).mean();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);hist.append(float(-lp.detach().gather(-1,b[...,None]).mean()/math.log(2)))
        if (i+1)%20==0:print(a.mode,i+1,np.mean(hist[-20:]),flush=True)
    results={};model.eval()
    with torch.no_grad():
        for noise in (False,True):
            rows=[]
            for j,off in enumerate([3,32773,65537,98311]):
                L=a.eval_bits;b0=gaps(dv,off,L,np.random.default_rng(99100+j)) if noise else dv[off:off+L];b=torch.tensor(b0)[None].long();c=stats(b0[None],'joint_literal');s=None;f=Fusion(a.mode,a.capacity);parent=Fusion('base');ll=nl=acc=ab=0.
                for i in range(0,L,T):
                    v=b[:,i:i+T];cc=c[:,i:i+T];n,s,e,k=model(v,s);lp=f.forward(n,v,cc,k);q=parent.forward(n,v,cc,k);ll+=float(-lp.gather(-1,v[...,None]).sum()/math.log(2));nl+=float(-n.gather(-1,v[...,None]).sum()/math.log(2));ab+=float(-q.gather(-1,v[...,None]).sum()/math.log(2));acc+=int((lp.argmax(-1)==v).sum())
                rows.append(dict(offset=off,bits=L,bpb=ll/L,neural_bpb=nl/L,ablation_bpb=ab/L,accuracy=acc/L))
            results['noise' if noise else 'clean']=dict(rows=rows,**{k:float(np.mean([r[k] for r in rows])) for k in ('bpb','neural_bpb','ablation_bpb','accuracy')})
    res=dict(args=vars(a),parameters=sum(p.numel() for p in model.parameters()),bits=B*T*a.steps,starts=starts.tolist(),train_sha256=hashlib.sha256(raw[0]).hexdigest(),dev_sha256=hashlib.sha256(raw[1]).hexdigest(),seconds=time.monotonic()-t0,results=results,history=hist);Path(a.out).write_text(json.dumps(res,indent=2));print('DONE',[(k,v['bpb'],v['neural_bpb'],v['accuracy']) for k,v in results.items()],res['seconds'],flush=True)
if __name__=='__main__':main()
