import argparse,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
from bit_lattice import BitLattice,detach
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['rolling','uniform','oracle','lattice','lattice_aux'],required=True);p.add_argument('--seed',type=int,default=28901);p.add_argument('--width',type=int,default=32);p.add_argument('--steps',type=int,default=160);p.add_argument('--chunk',type=int,default=128);p.add_argument('--batch',type=int,default=4);p.add_argument('--window',type=int,default=128);p.add_argument('--out',required=True);p.add_argument('--noise',action='store_true');p.add_argument('--train',default='corpus/train.bin');p.add_argument('--dev',default='corpus/dev.bin');p.add_argument('--eval-bits',type=int,default=4096);p.add_argument('--device',default='cpu');a=p.parse_args();torch.set_num_threads(int(os.environ.get('TRAIN_THREADS','1')));torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
model=BitLattice(a.width,a.mode,a.window).to(a.device);opt=torch.optim.AdamW(model.parameters(),lr=.001);B,T=a.batch,a.chunk
raw=[Path(f).read_bytes() for f in (a.train,a.dev)];tr,dv=[np.unpackbits(np.frombuffer(r,dtype=np.uint8)) for r in raw]
starts=np.arange(B)*(len(tr)//B)+rng.integers(0,8,B);oracle=torch.tensor((7-starts)%8,device=a.device);assert starts[-1]+a.steps*T<=len(tr)
x=torch.tensor(np.stack([tr[i:i+a.steps*T] for i in starts]),device=a.device).long()
s=None;hist=[];ts=time.monotonic()
for i in range(a.steps):
    b=x[:,i*T:(i+1)*T];opt.zero_grad(set_to_none=True);lp,s,extra=model(b,s,oracle);loss=-lp.gather(-1,b[...,None]).mean()
    if a.mode=='lattice_aux':loss=loss-.25*extra[1].gather(-1,b[:,None,:,None].expand(-1,8,-1,-1)).mean()
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);hist.append(float(-lp.detach().gather(-1,b[...,None]).mean()/math.log(2)))
    if (i+1)%40==0:print(a.mode,i+1,sum(hist[-40:])/40,flush=True)
model.eval();rows=[]
with torch.no_grad():
 for j,off in enumerate([3,8192+5,32768+1,65536+7]):
    L=a.eval_bits; arr=dv[off:off+L].copy();truth=np.full(L,(7-off)%8)
    if a.noise:
        # Insert independently sampled noise gaps; only evaluation, phase labels for diagnosis.
        pieces=[];phases=[];cursor=0;rr=np.random.default_rng(a.seed+j+901);start=off
        while cursor<L:
            n=min(512,L-cursor);pieces.extend(dv[start:start+n]);phases.extend([(7-start+cursor)%8]*n);cursor+=n;start+=n
            gap=min(int(rr.integers(1,18)),L-cursor);pieces.extend(rr.integers(0,2,gap));phases.extend([-1]*gap);cursor+=gap
        arr=np.asarray(pieces);truth=np.asarray(phases)
    s=None;ll=acc=correct=total=0; mass=0.
    for k in range(0,L,T):
        b=torch.tensor(arr[k:k+T],device=a.device)[None].long();target=torch.tensor(truth[k:k+T],device=a.device);o=torch.tensor([(7-off)%8],device=a.device)
        if a.mode=='oracle' and a.noise:raise ValueError('oracle noise control undefined')
        lp,s,extra=model(b,s,o);ll-=float(lp.gather(-1,b[...,None]).sum())/math.log(2);acc+=int((lp.argmax(-1)==b).sum())
        if extra is not None:
            post=extra[0][0].T;mask=target>=0;correct+=int((post.argmax(-1)[mask]==target[mask]).sum());mass+=float(post.exp()[mask].gather(-1,target[mask,None]).sum());total+=int(mask.sum())
    rows.append(dict(offset=off,bits=L,bpb=ll/L,accuracy=acc/L,phase_accuracy=correct/total if total else None,phase_mass=mass/total if total else None))
r=dict(args=vars(a),parameters=sum(p.numel() for p in model.parameters()),bits=a.steps*B*T,panels=rows,bits_per_bit=sum(x['bpb'] for x in rows)/len(rows),accuracy=sum(x['accuracy'] for x in rows)/len(rows),phase_mass=None if rows[0]['phase_mass'] is None else sum(x['phase_mass'] for x in rows)/len(rows),history=hist,seconds=time.monotonic()-ts,train_sha256=hashlib.sha256(raw[0]).hexdigest(),dev_sha256=hashlib.sha256(raw[1]).hexdigest(),starts=starts.tolist());Path(a.out).write_text(json.dumps(r,indent=2));print('DONE',r['bits_per_bit'],r['accuracy'],r['phase_mass'],r['seconds'],flush=True)
