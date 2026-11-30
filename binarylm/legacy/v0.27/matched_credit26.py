"""Isolate gradient horizon: same prediction targets, same incoming state, same loss and optimizer cadence."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,torch,numpy as np
from pathlib import Path
from foundation import load
from fast26 import enable
PREFIX=[('writes.1.','gates.1.'),('new_writes.0.','new_gates.0.'),('new_writes.1.','new_gates.1.')]

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);ck=torch.load('inherited_v25.pt',weights_only=True);f=enable(load('serial',ck));d=np.unpackbits(np.fromfile('streams/stream_0000.bin',dtype=np.uint8)).reshape(32,-1);y=torch.from_numpy(d[:,:8192].copy()).float();x=torch.cat([ck['previous_bit'],y[:,:-1]*2-1],1);r={}
 for window in (2048,8192):
  # Eight persistent lanes to bound native activation memory for 8192.
  for horizon in (64,256,512,1024,2048,4096,8192):
   if horizon>window:continue
   rows=[]
   for off in (0,8,16,24):
    xx=x[off:off+8,:window];yy=y[off:off+8,:window];s=ck['lane_state'][:,off:off+8].clone();zs=[];f.opt.zero_grad(set_to_none=True)
    for p in range(0,window,horizon):
     z,s=f(xx[:,p:p+horizon],s);zs.append(z);s=s.detach()
    zz=torch.cat(zs,1);loss=torch.nn.functional.binary_cross_entropy_with_logits(zz,yy);loss.backward();row={'loss':float(loss.detach())}
    for i,prefix in enumerate(PREFIX,3):row[str(i)]=float(torch.cat([p.grad.flatten() for n,p in f.named_parameters() if n.startswith(prefix)]).square().mean().sqrt())
    rows.append(row)
   q={k:float(np.mean([v[k] for v in rows])) for k in rows[0]};r.setdefault(str(window),{})[str(horizon)]=q;print(window,horizon,q,flush=True);Path('matched_credit26.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
