"""Separate matched credit-assignment pilot; no changes to the primary trainer.
Both arms use 256 bits/lane per optimizer step, differing only in state detachment.
"""
import argparse,json,hashlib,math,time,types
from pathlib import Path
import numpy as np,torch
from foundation import load
from curriculum import bits,evalsets
from probe import score

def main():
 p=argparse.ArgumentParser();p.add_argument('horizon',type=int,choices=[64,256]);p.add_argument('--chunks',type=int,default=2);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 ck=torch.load('serial/v24_endpoint.pt',weights_only=True);f=load('serial',ck);h=ck['lane_state'];prev=ck['previous_bit'];forward=f.forward
 def truncated(self,x,h=None):
  if not self.training or x.shape[1]<=a.horizon:return forward(x,h)
  zs=[]
  for j in range(0,x.shape[1],a.horizon):
   z,h=forward(x[:,j:j+a.horizon],h);zs.append(z);h=h.detach()
  return torch.cat(zs,1),h
 f.forward=types.MethodType(truncated,f)
 sets=evalsets(bits(Path('dev.txt')),906)
 def measure():
  f.eval();return {k:score(f,s) for k,s in zip(['mixed','clean','iid'],sets)}
 initial=measure();anchor=initial['clean']['bits_per_bit'];r={'horizon':a.horizon,'optimizer_window':256,'initial':initial,'rows':[]};out=Path(f'horizon{a.horizon}');out.mkdir(exist_ok=True)
 for i in range(24,24+a.chunks):
  path=Path(f'streams/stream_{i:04}.bin');raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest();assert sha==json.loads(path.with_suffix('.json').read_text())['sha256'];y=torch.from_numpy(np.unpackbits(np.frombuffer(raw,dtype=np.uint8)).reshape(32,-1).copy()).float();x=torch.cat([prev,y[:,:-1]*2-1],1);f.train();t=time.perf_counter();ls=[]
  for j in range(0,y.shape[1],256):h,l=f.update(x[:,j:j+256],y[:,j:j+256],h);ls.append(l)
  prev=y[:,-1:]*2-1;elapsed=time.perf_counter()-t;v=measure();row={'bits':f.bits,'updates':f.updates,'rewires':f.rewires,'sha256':sha,'train_bits_per_bit':float(np.mean(ls)/math.log(2)),'validation':v,'seconds':elapsed,'bits_per_second':y.numel()/elapsed};r['rows'].append(row);torch.save(dict(**f.checkpoint(),lane_state=h,previous_bit=prev,route='serial'),out/'latest.pt');(out/'report.json').write_text(json.dumps(r,indent=2));print(json.dumps(row),flush=True)
  if not np.isfinite(row['train_bits_per_bit']) or v['clean']['bits_per_bit']>anchor+.065 or v['iid']['bits_per_bit']>1.06 or (len(r['rows'])>=3 and all(z['validation']['clean']['bits_per_bit']>anchor+.03 for z in r['rows'][-3:])):r['stopped']='guard';(out/'report.json').write_text(json.dumps(r,indent=2));break
if __name__=='__main__':main()
