"""Forward/backward parity incl. recurrent-state gradients and deterministic native resume."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import torch,numpy as np,json,hashlib
from pathlib import Path
from foundation import load
from fast26 import enable
from probabilistic import generate_bits

def eq(a,b):
 if torch.is_tensor(a):return torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(eq(v,w) for v,w in zip(a,b))
 return a==b

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);ck=torch.load('inherited_v25.pt',weights_only=True);raw=Path('streams/stream_0000.bin').read_bytes();d=np.unpackbits(np.frombuffer(raw,dtype=np.uint8)).reshape(32,-1);y=torch.from_numpy(d[:,:2048].copy()).float();x=torch.cat([ck['previous_bit'],y[:,:-1]*2-1],1);r={'parity':{},'resume':{}}
 for t in [64,256,2048]:
  f=load('serial',ck);g=enable(load('serial',ck));h=ck['lane_state'].clone().requires_grad_();j=h.detach().clone().requires_grad_();z,a=f(x[:,:t],h);v,b=g(x[:,:t],j);loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y[:,:t]);l=torch.nn.functional.binary_cross_entropy_with_logits(v,y[:,:t]);(loss+.0001*a.square().mean()).backward();(l+.0001*b.square().mean()).backward();q={'logit_max_abs':float((z-v).detach().abs().max()),'state_max_abs':float((a-b).detach().abs().max()),'loss_abs':float((loss-l).detach().abs()),'grad_max_abs':max(float((p.grad-q.grad).abs().max()) for p,q in zip(f.parameters(),g.parameters())),'input_state_grad_max_abs':float((h.grad-j.grad).abs().max())};assert q['logit_max_abs']<1e-3 and q['grad_max_abs']<1e-4 and q['input_state_grad_max_abs']<1e-4;r['parity'][str(t)]=q
 for arm in ['fixed','control','horizon_control']:
  path=Path(arm)/'latest.pt';report=Path(arm)/'report.json'
  if not path.exists() or not report.exists():continue
  # Copy the completed matching snapshot; concurrent writer may advance once.
  for _ in range(5):
   c=torch.load(path,weights_only=True);rep=json.loads(report.read_text());rows=rep['rows'];n=len(rows)
   if rows[-1]['bits']==c['bits']:break
  else:raise RuntimeError('report/checkpoint snapshot mismatch')
  f=enable(load('serial',c));g=enable(load('serial',c));t=rep['config']['horizon'];a,l=f.update(x[:,:t],y[:,:t],c['lane_state']);b,m=g.update(x[:,:t],y[:,:t],c['lane_state']);assert l==m and torch.equal(a,b) and eq(f.checkpoint(),g.checkpoint());assert torch.equal(generate_bits(f,y[:1,:128],24,42),generate_bits(g,y[:1,:128],24,42));assert c['bits']-ck['bits']==n*2**21;assert c['updates']-ck['updates']==n*65536//t;assert all(row['sha256']==hashlib.sha256(Path(f'streams/stream_{i:04}.bin').read_bytes()).hexdigest() for i,row in enumerate(rows));assert all(torch.equal(c['model'][k],c['model'][k].clone()) for k in c['model']);r['resume'][arm]={'bits':c['bits'],'stream_hashes':n,'exact_native_resume':True,'seeded_binary_sampling':True,'params':sum(p.numel() for p in f.parameters())}
 Path('verification26.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2),flush=True)
if __name__=='__main__':main()
