"""Matched long-horizon pilot with identical 8192-bit/lane optimizer cadence.
Microbatch lanes to bound CPU activation memory; retain full gradients within each requested horizon.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import argparse,torch,math,time,json,hashlib,numpy as np
from pathlib import Path
from foundation import load
from fast26 import enable
from curriculum import bits,evalsets
from probe import score

def step(f,x,y,h,horizon):
 f.opt.zero_grad(set_to_none=True);hs=[];lossval=0.;B,T=y.shape
 for i in range(0,B,8):
  q=h[:,i:i+8].contiguous();xx=x[i:i+8];yy=y[i:i+8]
  for t in range(0,T,horizon):
   z,q=f(xx[:,t:t+horizon],q);loss=torch.nn.functional.binary_cross_entropy_with_logits(z,yy[:,t:t+horizon],reduction='sum')/y.numel();loss.backward();lossval+=float(loss.detach());q=q.detach()
  hs.append(q)
 torch.nn.utils.clip_grad_norm_(f.parameters(),1.);w=f.rnn.weight_hh_l0
 with torch.no_grad():f.salience.mul_(.9).add_(w.grad.abs(),alpha=.1);w.grad.mul_(f.mask)
 f.opt.step();f.updates+=1;f.bits+=y.numel()
 with torch.no_grad():
  w.mul_(f.mask)
  if f.adaptive and f.updates%32==0:
   old=w.abs().masked_fill(~f.mask,float('inf')).argmin(1);new=f.salience.masked_fill(f.mask,-1).argmax(1);row=torch.arange(len(w));valid=f.mask.any(1)&(~f.mask).any(1);row=row[valid];old=old[valid];new=new[valid];f.mask[row,old]=False;f.mask[row,new]=True;w[row,old]=0;w[row,new]=0;f.rewires+=len(row)
   for k in ('exp_avg','exp_avg_sq'):f.opt.state[w][k][row,old]=0;f.opt.state[w][k][row,new]=0
   f.salience[row,old]=0;f.salience[row,new]=0
 return torch.cat(hs,1),lossval

def main():
 p=argparse.ArgumentParser();p.add_argument('horizon',type=int,choices=[2048,8192]);p.add_argument('--chunks',type=int,default=2);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 ck=torch.load('inherited_v25.pt',weights_only=True);f=load('serial',ck);ref=f.forward;enable(f);native=f.forward;h=ck['lane_state'].clone();prev=ck['previous_bit'].clone();sets=evalsets(bits(Path('dev.txt')),906)
 def measure():
  f.forward=ref
  try:return {k:score(f,v) for k,v in zip(['mixed','clean','iid'],sets)}
  finally:f.forward=native
 r={'horizon':a.horizon,'optimizer_window':8192,'lane_microbatch':8,'initial':measure(),'rows':[]};out=Path(f'pilot{a.horizon}');out.mkdir(exist_ok=True)
 for i in range(a.chunks):
  path=Path(f'streams/stream_{i:04}.bin');raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest();assert sha==json.loads(path.with_suffix('.json').read_text())['sha256'];y=torch.from_numpy(np.unpackbits(np.frombuffer(raw,dtype=np.uint8)).reshape(32,-1).copy()).float();x=torch.cat([prev,y[:,:-1]*2-1],1);t0=time.perf_counter();ls=[]
  for j in range(0,y.shape[1],8192):h,l=step(f,x[:,j:j+8192],y[:,j:j+8192],h,a.horizon);ls.append(l)
  sec=time.perf_counter()-t0;prev=y[:,-1:]*2-1;row={'bits':f.bits,'updates':f.updates,'rewires':f.rewires,'validation':measure(),'seconds':sec,'bits_per_second':y.numel()/sec,'sha256':sha,'train_bits_per_bit':float(np.mean(ls)/math.log(2))};r['rows'].append(row);torch.save(dict(**f.checkpoint(),lane_state=h,previous_bit=prev,route='serial'),out/'latest.pt');(out/'report.json').write_text(json.dumps(r,indent=2));print(json.dumps(row),flush=True)
  if not math.isfinite(row['train_bits_per_bit']) or row['validation']['clean']['bits_per_bit']>r['initial']['clean']['bits_per_bit']+.065 or row['validation']['iid']['bits_per_bit']>1.06:break
if __name__=='__main__':main()
