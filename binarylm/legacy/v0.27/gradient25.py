"""External signed gradient geometry and parameter-group RMS; no learning."""
import json, math, sys
from pathlib import Path
import numpy as np,torch
from foundation import load
from curriculum import bits
import layered_environment as le

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);train=bits(Path('train.txt'));nur=bits(Path('nursery.txt'));p=le.pools();rng=np.random.default_rng(25301);raw=rng.integers(0,2,4096*8,dtype=np.uint8);batches=[]
 for k in range(6):
  le.WEIGHTS=np.eye(6,dtype=int)[k]*100;v,*_=le.layered(raw,25302,train,nur,p);y=torch.tensor(v.reshape(32,-1).copy()).float();x=torch.cat([torch.zeros(32,1),y[:,:-1]*2-1],1);batches.append((x,y))
 r={}
 for stage in sys.argv[1:]:
  f=load('serial',torch.load(f'serial/{stage}.pt',weights_only=True)).eval();named=list(f.named_parameters());params=[v for _,v in named];groups={'fast':[i for i,(n,v) in enumerate(named) if n.startswith(('rnn.','readout.'))], 'bank1':[i for i,(n,v) in enumerate(named) if n.startswith(('write.','gate.','memory_read.'))], 'bank2':[i for i,(n,v) in enumerate(named) if n.startswith(('writes.0.','gates.0.'))], 'bank3':[i for i,(n,v) in enumerate(named) if n.startswith(('writes.1.','gates.1.'))], 'bank4':[i for i,(n,v) in enumerate(named) if n.startswith(('new_writes.0.','new_gates.0.'))], 'bank5':[i for i,(n,v) in enumerate(named) if n.startswith(('new_writes.1.','new_gates.1.'))], 'abstract_read':[i for i,(n,v) in enumerate(named) if n.startswith('abstract_read.')], 'new_read':[i for i,(n,v) in enumerate(named) if n.startswith('new_read.')]};alls=[];norms=[];rms=[]
  for x,y in batches:
   gs=[];ns=[];rr=[]
   for j in range(12):
    row=(j%2)*16;pos=256+(j//2)*64
    with torch.no_grad():_,h=f(x[row:row+16,:pos]);
    z,_=f(x[row:row+16,pos:pos+64],h);loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y[row:row+16,pos:pos+64]);g=list(torch.autograd.grad(loss,params));vec=torch.cat([a.flatten() for a in g]).detach().numpy();norm=np.linalg.norm(vec);gs.append(vec/max(norm,1e-12));ns.append(float(norm));rr.append({k:float(torch.cat([g[i].flatten() for i in ix]).square().mean().sqrt()) for k,ix in groups.items()})
   alls.append(gs);norms.append(float(np.mean(ns)));rms.append({k:float(np.mean([a[k] for a in rr])) for k in groups})
  A=np.array(alls,dtype=np.float64);G=np.einsum('irp,jrp->ij',A,A)/A.shape[1];rho=G/np.trace(G);e=np.linalg.eigvalsh(rho).clip(0);e/=e.sum();r[stage]={'bits':f.bits,'names':le.NAMES,'gram':G.tolist(),'effective_rank':float(np.exp(-(e[e>0]*np.log(e[e>0])).sum())),'eigenvalues':e[::-1].tolist(),'mean_gradient_norm':norms,'group_rms_by_layer':rms,'group_rms_mean':{k:float(np.mean([a[k] for a in rms])) for k in groups},'replicates':12};Path('gradient25.json').write_text(json.dumps(r,indent=2));print(stage,r[stage]['effective_rank'],r[stage]['group_rms_mean'],flush=True)
if __name__=='__main__':main()
