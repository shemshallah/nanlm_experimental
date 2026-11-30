import argparse,json,time,math,hashlib
from pathlib import Path
import numpy as np,torch
from slow_field import SlowField
from foundation import load
from curriculum import bits,evalsets
from probe import score

def main():
 p=argparse.ArgumentParser();p.add_argument('arm',choices=['control','serial','branching']);p.add_argument('--chunks',type=int,default=24);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 out=Path(a.arm);f=load(a.arm);ck=torch.load('inherited.pt',weights_only=True);h=ck['lane_state'].clone();prev=ck['previous_bit'].clone()
 if a.arm!='control':h=torch.cat([h,h.new_zeros(1,h.shape[1],32)],-1)
 sets=evalsets(bits(Path('dev.txt')),906);measure=lambda:{k:score(f,s) for k,s in zip(['mixed','clean','iid'],sets)};r={'arm':a.arm,'params':sum(p.numel() for p in f.parameters()),'initial':measure(),'initial_bits':f.bits,'rows':[]};anchor=r['initial']['clean']['bits_per_bit']
 if not (out/'initial.pt').exists():torch.save(dict(**f.checkpoint(),lane_state=h,previous_bit=prev,route=a.arm),out/'initial.pt')
 if (out/'latest.pt').exists():
  ck=torch.load(out/'latest.pt',weights_only=True);f.restore(ck);h=ck['lane_state'].clone();prev=ck['previous_bit'].clone();r=json.loads((out/'report.json').read_text());assert r['rows'][-1]['bits']==f.bits
 for i in range(len(r['rows']),a.chunks):
  if Path('STOP').exists():break
  path=Path(f'streams/stream_{i:04}.bin');deadline=time.time()+300
  while not path.with_suffix('.json').exists():
   if Path('STOP').exists():return
   if time.time()>deadline:raise RuntimeError('stream timeout')
   time.sleep(.2)
  raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==json.loads(path.with_suffix('.json').read_text())['sha256'];y=torch.from_numpy(np.unpackbits(np.frombuffer(raw,dtype=np.uint8)).reshape(32,-1).copy()).float();x=torch.cat([prev,y[:,:-1]*2-1],1);t=time.perf_counter();ls=[]
  for pos in range(0,y.shape[1],64):h,l=f.update(x[:,pos:pos+64],y[:,pos:pos+64],h);ls.append(l)
  prev=y[:,-1:]*2-1;sec=time.perf_counter()-t;v=measure();q={'bits':f.bits,'validation':v,'train_bits_per_bit':float(np.mean(ls)/math.log(2)),'seconds':sec,'bits_per_second':y.numel()/sec,'sha256':hashlib.sha256(raw).hexdigest(),'updates':f.updates,'rewires':f.rewires};r['rows'].append(q);torch.save(dict(**f.checkpoint(),lane_state=h,previous_bit=prev,route=a.arm),out/'latest.pt');(out/'report.tmp').write_text(json.dumps(r,indent=2));(out/'report.tmp').replace(out/'report.json');print(json.dumps(q),flush=True)
  if not np.isfinite(q['train_bits_per_bit']) or v['clean']['bits_per_bit']>anchor+.065 or v['iid']['bits_per_bit']>1.06 or (len(r['rows'])>=3 and all(z['validation']['clean']['bits_per_bit']>anchor+.03 for z in r['rows'][-3:])):r['stopped']='guard';Path('STOP').write_text(a.arm);(out/'report.json').write_text(json.dumps(r,indent=2));break
if __name__=='__main__':main()
