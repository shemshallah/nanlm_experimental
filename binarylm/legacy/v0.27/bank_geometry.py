"""Offline diagnostics. No learning, labels, or interventions in the training path."""
import argparse,json,math
from pathlib import Path
import numpy as np,torch
from foundation import load
from curriculum import bits,evalsets
from probe import score

def spectrum(x):
 x=x-x.mean(0);cov=x.T@x/len(x);e=np.linalg.eigvalsh(cov).clip(0);trace=float(e.sum());p=e/max(trace,1e-30);return {'variance_trace':trace,'effective_rank':float(np.exp(-np.sum(p[p>0]*np.log(p[p>0])))),'purity':float((p*p).sum()),'eigenvalues':p[::-1].tolist()}
def cka(x,y):
 x=x-x.mean(0);y=y-y.mean(0);return float(np.linalg.norm(x.T@y,'fro')**2/max(1e-30,np.linalg.norm(x.T@x,'fro')*np.linalg.norm(y.T@y,'fro')))
@torch.no_grad()
def measure(f):
 raw=bits(Path('dev.txt'))[:65536];x=torch.tensor(raw.reshape(32,-1)).float()*2-1;h=None;states=[];gate_logs={};hooks=[]
 modules=[f.gate,*f.gates]+(list(f.new_gates) if hasattr(f,'new_gates') else [])
 for i,g in enumerate(modules):
  gate_logs[i]=[]
  def collect(mod,ins,out,i=i):
   a=(.001+.249*torch.sigmoid(out)) if i==0 else (.0001+.2499*torch.sigmoid(out));gate_logs[i].append(torch.log1p(-a).reshape(-1,16).mean(0).numpy())
  hooks.append(g.register_forward_hook(collect))
 try:
  for i in range(0,x.shape[1],16):
   _,h=f(x[:,i:i+16],h);states.append(h[0].numpy())
 finally:
  for h in hooks:h.remove()
 z=np.concatenate(states);banks=[z[:,i:i+16] for i in range(48,z.shape[1],16)];out={'bits':f.bits,'bank_spectrum':[spectrum(b) for b in banks],'linear_cka':[[cka(a,b) for b in banks] for a in banks],'gate_half_life':[]}
 for i in range(len(banks)):
  half=math.log(.5)/np.mean(gate_logs[i],axis=0);out['gate_half_life'].append({'median':float(np.median(half)),'max':float(half.max()),'min':float(half.min())})
 s=evalsets(bits(Path('dev.txt')),906)[1];ref=score(f,s)['bits_per_bit'];out['readout_ablation']={}
 weights=[f.memory_read.weight,f.abstract_read.weight[:,:16],f.abstract_read.weight[:,16:]]+([f.new_read.weight[:,:16],f.new_read.weight[:,16:],f.new_read.weight] if hasattr(f,'new_read') else [])
 for i,w in enumerate(weights):
  old=w.clone();w.zero_();v=score(f,s)['bits_per_bit'];w.copy_(old);out['readout_ablation'][str(i+1) if i<5 else 'both_new']={'loss_increase':v-ref,'readout_norm':float(old.norm())}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',default='latest',nargs='?');a=p.parse_args();torch.set_num_threads(1);r={}
 for arm in ['control','serial','branching']:
  f=load(arm,torch.load(f'{arm}/{a.stage}.pt',weights_only=True)).eval();r[arm]=measure(f);Path(f'geometry_{a.stage}.json').write_text(json.dumps(r,indent=2));print(arm,r[arm]['bits'],[round(z['effective_rank'],3) for z in r[arm]['bank_spectrum']],r[arm]['readout_ablation'],flush=True)
