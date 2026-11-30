import json,math
from pathlib import Path
import torch,numpy as np
from foundation import load as load_model
from slow_field import SlowField
from probe import score
from curriculum import bits,evalsets
from probabilistic import evaluate

torch.set_num_threads(1)
def load(arm,stage):
 return load_model(arm,torch.load(f'{arm}/{stage}.pt',weights_only=True)).eval()
letters=np.unpackbits(np.frombuffer(b'etaoinshrdlucmfw',dtype=np.uint8)[:,None],axis=1)
gaps=[0,8,32,64,128,256,512]
def data(path,seed,n=48):
 rng=np.random.default_rng(seed);b=bits(Path(path));x=[];noise=[]
 for _ in range(n):
  pos=int(rng.integers(16,len(b)//8-1))*8;ctx=b[pos-128:pos];x.append(np.c_[np.repeat(ctx[None,:],16,0),letters]);noise.append(np.repeat(rng.integers(0,2,(1,max(gaps)),dtype=np.uint8),16,0))
 return torch.tensor(np.concatenate(x)).float()*2-1,torch.tensor(np.concatenate(noise)).float()*2-1,np.tile(np.arange(16),n)
@torch.no_grad()
def states(f,data):
 x,noise,y=data;_,h=f(x);out={0:h[0].numpy()};p=0
 for g in gaps[1:]:
  _,h=f(noise[:,p:g],h);out[g]=h[0].numpy();p=g
 return out,y
def rank(x):
 e=np.linalg.eigvalsh(np.cov(x,rowvar=False)).clip(0);e=e/e.sum();return float(np.exp(-(e[e>0]*np.log(e[e>0])).sum()))
def acc(x,y,z,t):
 mu=x.mean(0);sd=x.std(0).clip(1e-5);a=np.c_[(x-mu)/sd,np.ones(len(x))];b=np.c_[(z-mu)/sd,np.ones(len(z))];w=np.linalg.solve(a.T@a+.1*np.eye(a.shape[1]),a.T@np.eye(16)[y]);return float((np.argmax(b@w,1)==t).mean())
@torch.no_grad()
def probe(f):
 a,y=states(f,data('dev.txt',2221));b,t=states(f,data('new_test.txt',2222));slices={'fast':slice(0,48),'registers':slice(48,64),'all':slice(None)}
 slices.update({f'bank{(i-48)//16+1}':slice(i,i+16) for i in range(48,a[0].shape[1],16)})
 return {str(g):{k:acc(a[g][:,s],y,b[g][:,s],t) for k,s in slices.items()} for g in gaps}
@torch.no_grad()
def density(f):
 d=bits(Path('dev.txt'))[:65536];x=torch.tensor(d.reshape(32,-1)).float()*2-1;h=None;out=[]
 for i in range(0,x.shape[1],16):
  _,h=f(x[:,i:i+16],h);out.append(h[0].numpy())
 z=np.concatenate(out);return {str(i):rank(z[:,i:i+16]) for i in range(48,z.shape[1],16)}
@torch.no_grad()
def causal(f):
 d=bits(Path('new_test.txt'));rng=np.random.default_rng(2230);pos=rng.integers(32,len(d)//8-16,256)*8;ctx=torch.tensor(np.stack([d[p-256:p] for p in pos])).float()*2-1;target=torch.tensor(np.stack([d[p:p+64] for p in pos])).float();_,h=f(ctx)
 def loss(h):
  z,_=f(target[:,:-1]*2-1,h);z=torch.cat([f.state_logits(h),z],1);return torch.nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none').mean(1)/math.log(2)
 out={};v=loss(h)
 for i in range(48,h.shape[-1],16):
  s=h.clone();s[:,:,i:i+16]=s[:,:,i:i+16].roll(1,1);delta=loss(s)-v;out[str(i)]={'swap_delta_bits_per_bit':float(delta.mean()),'se':float(delta.std()/math.sqrt(len(delta)))}
 return out
import sys
stage=sys.argv[1] if len(sys.argv)>1 else 'latest';r={}
for arm in ['control','serial','branching']:
 f=load(arm,stage);v={'bits':f.bits,'rank':density(f),'letter_probe':probe(f),'causal':causal(f)};r[arm]=v;Path(f'diagnostics_{stage}.json').write_text(json.dumps(r,indent=2));print(arm,stage,v,flush=True)
