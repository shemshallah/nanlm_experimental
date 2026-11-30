import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,sys,torch,numpy as np,hashlib
from pathlib import Path
from foundation import load
from fast26 import enable
from probe import score
from probabilistic import evaluate

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);raw=Path('fresh_test26.txt').read_bytes();d=np.unpackbits(np.frombuffer(raw,dtype=np.uint8));out={}
 # Use 8 disjoint windows on the fresh material, plus an independent native probability probe.
 for p in sys.argv[1:]:
  ck=torch.load(p,weights_only=True);f=load('serial',ck).eval();scores=[score(f,d[k:k+65536]) for k in range(0,8*65536,65536)];enable(f);out[p]={'bits':f.bits,'clean_loss_mean':float(np.mean([x['bits_per_bit'] for x in scores])),'clean_accuracy_mean':float(np.mean([x['accuracy'] for x in scores])),'windows':scores,'probabilistic':evaluate(f,raw,n=512,samples=8)};print(p,out[p]['bits'],out[p]['clean_loss_mean'],flush=True)
 Path('fresh_eval26_'+('initial' if len(sys.argv)==2 else 'final')+'.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
