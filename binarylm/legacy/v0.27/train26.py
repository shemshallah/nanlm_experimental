"""Long credit assignment and bounded deep-bank LR intervention. CPU only.
No new objectives, no forward model changes. Native backend optional.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse,json,time,math,hashlib,copy
from pathlib import Path
import numpy as np,torch
from foundation import load
from curriculum import bits,evalsets
from probe import score

def main():
 p=argparse.ArgumentParser();p.add_argument('arm');p.add_argument('--horizon',type=int,default=2048);p.add_argument('--deep-lr',type=float,default=2.);p.add_argument('--chunks',type=int,default=54);p.add_argument('--backend',choices=['native','reference'],default='native');p.add_argument('--threads',type=int,default=1);a=p.parse_args();assert 65536%a.horizon==0;assert 1<=a.deep_lr<=4
 torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
 out=Path(a.arm);out.mkdir(exist_ok=True);ck=torch.load('inherited_v25.pt',weights_only=True);f=load('serial',ck);h=ck['lane_state'].clone();prev=ck['previous_bit'].clone();ref=f.forward
 if a.backend=='native':
  from fast26 import enable
  enable(f)
 native=f.forward;sets=evalsets(bits(Path('dev.txt')),906)
 def measure():
  f.forward=ref
  try:return {k:score(f,s) for k,s in zip(['mixed','clean','iid'],sets)}
  finally:f.forward=native
 groups={str(i):[q for n,q in f.named_parameters() if n.startswith(prefix)] for i,prefix in [(3,('writes.1.','gates.1.')),(4,('new_writes.0.','new_gates.0.')),(5,('new_writes.1.','new_gates.1.'))]}
 # Newest group contains IV/V writes, gates, readout only; retain exact Adam moments.
 f.opt.param_groups[-1]['lr']*=a.deep_lr
 config={'horizon':a.horizon,'deep_lr_multiplier':a.deep_lr,'backend':a.backend,'threads':a.threads,'params':sum(q.numel() for q in f.parameters()),'rewiring_every_optimizer_steps':32}
 r={'config':config,'initial_bits':f.bits,'initial':measure(),'rows':[]};anchor=r['initial']['clean']['bits_per_bit']
 if (out/'latest.pt').exists():
  c=torch.load(out/'latest.pt',weights_only=True);r=json.loads((out/'report.json').read_text());assert r['config']==config and r['rows'][-1]['bits']==c['bits'];f.restore(c);h=c['lane_state'];prev=c['previous_bit'];anchor=r['initial']['clean']['bits_per_bit']
 else:torch.save(dict(**f.checkpoint(),lane_state=h,previous_bit=prev,route='serial',training_config=config),out/'initial.pt')
 for i in range(len(r['rows']),a.chunks):
  if r.get('stopped'):break
  path=Path(f'streams/stream_{i:04}.bin')
  while not path.with_suffix('.json').exists():time.sleep(.2)
  raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest();assert sha==json.loads(path.with_suffix('.json').read_text())['sha256'];y=torch.from_numpy(np.unpackbits(np.frombuffer(raw,dtype=np.uint8)).reshape(32,-1).copy()).float();x=torch.cat([prev,y[:,:-1]*2-1],1);t=time.perf_counter();ls=[];samples=[]
  for pos in range(0,y.shape[1],a.horizon):
   sample=pos in (0,y.shape[1]-a.horizon)
   if sample:before={k:[p.detach().clone() for p in v] for k,v in groups.items()}
   h,l=f.update(x[:,pos:pos+a.horizon],y[:,pos:pos+a.horizon],h);ls.append(l)
   if sample:
    samples.append({k:{'grad_rms':float(torch.cat([p.grad.detach().flatten() for p in v]).square().mean().sqrt()),'update_rms':float(torch.cat([(p.detach()-q).flatten() for p,q in zip(v,before[k])]).square().mean().sqrt())} for k,v in groups.items()})
   if not math.isfinite(l):break
  prev=y[:,-1:]*2-1;sec=time.perf_counter()-t;v=measure();q={'bits':f.bits,'validation':v,'train_bits_per_bit':float(np.mean(ls)/math.log(2)),'seconds':sec,'bits_per_second':len(ls)*32*a.horizon/sec,'sha256':sha,'updates':f.updates,'rewires':f.rewires,'deep_grad_update_samples':samples};r['rows'].append(q)
  bad=not np.isfinite(q['train_bits_per_bit']) or not all(torch.isfinite(p).all() for p in f.parameters()) or v['clean']['bits_per_bit']>anchor+.065 or v['iid']['bits_per_bit']>1.06 or (len(r['rows'])>=3 and all(z['validation']['clean']['bits_per_bit']>anchor+.03 for z in r['rows'][-3:]))
  if bad:r['stopped']='guard'
  torch.save(dict(**f.checkpoint(),lane_state=h,previous_bit=prev,route='serial',training_config=config),out/'latest.tmp');(out/'latest.tmp').replace(out/'latest.pt');(out/'report.tmp').write_text(json.dumps(r,indent=2));(out/'report.tmp').replace(out/'report.json');print(i+1,json.dumps(q),flush=True)
  if bad:break
if __name__=='__main__':main()
