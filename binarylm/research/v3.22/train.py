import argparse,hashlib,json,math,time,torch,numpy as np
from pathlib import Path
from model import Model,detach
p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['dense','linear','transition','delta','corrective','corrective_delta','corrective_local','hybrid','adaptive','recursive','adaptive_recursive','nonlinear','joint','joint_nonlinear','innovation','attentive','attentive_innovation','tree_final','tree_banks','tree_reverse','tree_mix','tree_lsb','tied','tied_permuted','tied_cosine','dense_tied','tied_local']);p.add_argument('--seed',type=int,default=28701);p.add_argument('--steps',type=int,default=120);p.add_argument('--width',type=int,default=64);p.add_argument('--train',required=True);p.add_argument('--dev',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');p.add_argument('--offsets',default='0,8192,32768,65536');p.add_argument('--prose',nargs='*',default=[]);a=p.parse_args();torch.set_num_threads(int(__import__("os").environ.get("TRAIN_THREADS","1")));torch.manual_seed(a.seed);m=Model(a.width,a.mode).to(a.device);opt=torch.optim.AdamW(m.parameters(),lr=.001);tr,dv=[torch.from_numpy(np.frombuffer(Path(f).read_bytes(),dtype=np.uint8).copy()).long() for f in (a.train,a.dev)];B,T=4,128;assert a.steps*T+1<=len(tr)//B;idx=torch.arange(B)[:,None]*(len(tr)//B)+torch.arange(T+1)[None,:];s=None;hist=[];ts=time.monotonic()
for i in range(a.steps):
 x=tr[idx+i*T].to(a.device);opt.zero_grad(set_to_none=True);z,s=m(x[:,:-1],s);loss=torch.nn.functional.cross_entropy(z.flatten(0,1),x[:,1:].flatten());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);hist.append(float(loss.detach()/math.log(2)))
 if (i+1)%40==0:print(a.mode,i+1,sum(hist[-40:])/40,flush=True)
m.eval();rows=[]
with torch.no_grad():
 for off in map(int,a.offsets.split(',')):
  s=None;loss=acc=0
  for j in range(off,off+4096,T):
   x=dv[j:j+T+1][None].to(a.device);z,s=m(x[:,:-1],s);y=x[:,1:];loss+=float(torch.nn.functional.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));acc+=int((z.argmax(-1)==y).sum())
  rows.append(dict(offset=off,bpb=loss/4096/math.log(2),accuracy=acc/4096))
prose=[]
with torch.no_grad():
 for path in a.prose:
  raw=Path(path).read_bytes()[:4097];d=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy()).long();s=None;loss=acc=0
  for j in range(0,len(d)-1,T):
   x=d[j:j+T+1][None].to(a.device);z,s=m(x[:,:-1],s);y=x[:,1:];loss+=float(torch.nn.functional.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));acc+=int((z.argmax(-1)==y).sum())
  prose.append(dict(path=path,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(d)-1,bpb=loss/(len(d)-1)/math.log(2),accuracy=acc/(len(d)-1)))
r=dict(prose=prose,args=vars(a),parameters=sum(p.numel() for p in m.parameters()),bits=a.steps*B*T*8,panels=rows,bpb=sum(x['bpb'] for x in rows)/4,accuracy=sum(x['accuracy'] for x in rows)/4,history=hist,seconds=time.monotonic()-ts,train_sha256=hashlib.sha256(Path(a.train).read_bytes()).hexdigest(),dev_sha256=hashlib.sha256(Path(a.dev).read_bytes()).hexdigest());Path(a.out).write_text(json.dumps(r,indent=2));print('DONE',r['bpb'],r['accuracy'],r['seconds'],flush=True)
