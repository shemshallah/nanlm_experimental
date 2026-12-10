import argparse,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
from bit_lattice import BitLattice,detach
from multiscale_bits import MultiLattice
from event_bits import EventBits
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['rolling','uniform','oracle','lattice','lattice_aux','nibble','multiscale','multiscale_uniform','hmm','hmm_aux','hmm_slow','hmm_multi','events_raw','events_multirate','events_fixed','events_learned'],required=True);p.add_argument('--seed',type=int,default=28902);p.add_argument('--width',type=int,default=48);p.add_argument('--steps',type=int,default=400);p.add_argument('--chunk',type=int,default=128);p.add_argument('--batch',type=int,default=4);p.add_argument('--window',type=int,default=128);p.add_argument('--out',required=True);p.add_argument('--train-noise',action='store_true');p.add_argument('--train',default='corpus/train.bin');p.add_argument('--dev',default='corpus/dev.bin');p.add_argument('--eval-bits',type=int,default=4096);p.add_argument('--device',default='cpu');a=p.parse_args();torch.set_num_threads(int(os.environ.get('TRAIN_THREADS','1')));torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
model=(BitLattice if a.mode=='rolling' else EventBits if a.mode.startswith('events_') else MultiLattice)(a.width,a.mode,a.window).to(a.device);opt=torch.optim.AdamW(model.parameters(),lr=.001);B,T=a.batch,a.chunk
raw=[Path(f).read_bytes() for f in (a.train,a.dev)];tr,dv=[np.unpackbits(np.frombuffer(r,dtype=np.uint8)) for r in raw]
def gaps(data,start,L,rr):
    pieces=[];labels=[];cursor=0;src=start
    while cursor<L:
        n=min(int(rr.integers(128,769)),L-cursor);pieces.extend(data[src:src+n]);labels.extend([(7-src+cursor)%8]*n);cursor+=n;src+=n
        gap=min(int(rr.integers(1,34)),L-cursor);pieces.extend(rr.integers(0,2,gap));labels.extend([-1]*gap);cursor+=gap
    return np.asarray(pieces),np.asarray(labels)
starts=np.arange(B)*(len(tr)//B)+rng.integers(0,8,B);oracle=torch.tensor((7-starts)%8,device=a.device);assert starts[-1]+a.steps*T<=len(tr)
if a.train_noise and a.mode=='oracle':raise ValueError('oracle training on noise not implemented')
x=torch.tensor(np.stack([gaps(tr,i,a.steps*T,rng)[0] if a.train_noise else tr[i:i+a.steps*T] for i in starts]),device=a.device).long()
s=None;hist=[];ts=time.monotonic()
for i in range(a.steps):
    b=x[:,i*T:(i+1)*T];opt.zero_grad(set_to_none=True);lp,s,extra=model(b,s,oracle);loss=-lp.gather(-1,b[...,None]).mean()
    if a.mode.endswith('_aux'):loss=loss-.25*extra[1].gather(-1,b[:,None,:,None].expand(-1,extra[1].shape[1],-1,-1)).mean()
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);hist.append(float(-lp.detach().gather(-1,b[...,None]).mean()/math.log(2)))
    if (i+1)%80==0:print(a.mode,i+1,sum(hist[-80:])/80,flush=True)
model.eval();evaluations={}
with torch.no_grad():
 for noise in [False,True]:
    if noise and a.mode=='oracle':continue
    rows=[]
    for j,off in enumerate([12288+3,24576+5,73728+1,90112+7]):
        L=a.eval_bits;arr=dv[off:off+L].copy();truth=np.full(L,(7-off)%8)
        if noise:arr,truth=gaps(dv,off,L,np.random.default_rng(96000+j))
        s=None;ll=acc=total=0;scale_mass=np.zeros(len(getattr(model,'scales',())));rel=np.zeros(8);clean_ll=clean_n=noise_ll=noise_n=0
        for k in range(0,L,T):
            b=torch.tensor(arr[k:k+T],device=a.device)[None].long();target=torch.tensor(truth[k:k+T],device=a.device);o=torch.tensor([(7-off)%8],device=a.device)
            lp,s,extra=model(b,s,o);per=-lp.gather(-1,b[...,None])[0,:,0]/math.log(2);ll+=float(per.sum());acc+=int((lp.argmax(-1)==b).sum());mask=target>=0;clean_ll+=float(per[mask].sum());clean_n+=int(mask.sum());noise_ll+=float(per[~mask].sum());noise_n+=int((~mask).sum())
            if extra is not None:
                post=extra[0][0].T.exp();ix=0
                for u,scale in enumerate(model.scales):
                    scale_mass[u]+=float(post[:,ix:ix+scale].sum());ix+=scale
                if 8 in model.scales:
                    for shift in range(8):rel[shift]+=float(post[mask,-8:].gather(-1,((target[mask,None]+shift)%8)).sum())
                total+=int(mask.sum())
        rows.append(dict(offset=off,bits=L,bits_per_bit=ll/L,accuracy=acc/L,clean_bpb=clean_ll/clean_n,noise_bpb=noise_ll/noise_n if noise_n else None,scale_mass=(scale_mass/L).tolist(),relative_phase_mass=(rel/max(1,total)).tolist()))
    evaluations['noise' if noise else 'clean']=dict(panels=rows,bits_per_bit=sum(x['bits_per_bit'] for x in rows)/len(rows),accuracy=sum(x['accuracy'] for x in rows)/len(rows),scale_mass=np.mean([x['scale_mass'] for x in rows],axis=0).tolist(),relative_phase_mass=np.mean([x['relative_phase_mass'] for x in rows],axis=0).tolist())
r=dict(args=vars(a),parameters=sum(p.numel() for p in model.parameters()),bits=a.steps*B*T,evaluations=evaluations,history=hist,seconds=time.monotonic()-ts,train_sha256=hashlib.sha256(raw[0]).hexdigest(),dev_sha256=hashlib.sha256(raw[1]).hexdigest(),starts=starts.tolist());Path(a.out).write_text(json.dumps(r,indent=2));print('DONE',[(k,v['bits_per_bit'],v['accuracy'],v['scale_mass']) for k,v in evaluations.items()],r['seconds'],flush=True)
