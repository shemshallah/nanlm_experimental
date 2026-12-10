"""Compare explicit and streaming uniform-address computation on CPU.
Saved tensor bytes are cumulative logical bytes saved by autograd, not peak RAM.
"""
import json, time, statistics, torch
from pathlib import Path
from temporal301 import Temporal

def run(width,mode):
 torch.manual_seed(30106);m=Temporal(width,mode);x=torch.randint(0,2,(1,128));results=[]
 for _ in range(4):
  m.zero_grad(set_to_none=True);saved=[0]
  def pack(t):saved[0]+=t.numel()*t.element_size();return t
  start=time.perf_counter()
  with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
   p,s,e,k=m(x);loss=-p.gather(-1,x[...,None]).mean();loss.backward()
  results.append((time.perf_counter()-start,saved[0],float(loss.detach())))
 return dict(seconds=statistics.median(r[0] for r in results[1:]),saved_bytes=results[-1][1],loss=results[-1][2])
if __name__=='__main__':
 torch.set_num_threads(2);out={str(w):{m:run(w,m) for m in ('uniform','uniform_fast')} for w in (128,512)};Path('results301/efficient_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
