import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import sys,json,torch,numpy as np
from pathlib import Path
from foundation import load
from bank_geometry import measure
from inspect25 import clamp,gaps
from probabilistic import evaluate
from curriculum import bits,evalsets
from probe import score
from fast26 import enable

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 ck=torch.load(sys.argv[1],weights_only=True);f=load('serial',ck).eval();r={'bits':f.bits,'geometry':measure(f),'clamp':clamp(f)}
 # Use fast native inference for the heavier causal and native-sampling probes.
 enable(f);r['gaps']=gaps(f);r['probabilistic']=evaluate(f,Path('new_test.txt').read_bytes(),n=512,samples=8)
 Path(sys.argv[2]).write_text(json.dumps(r,indent=2));print(f.bits, [q['effective_rank'] for q in r['geometry']['bank_spectrum']],[(k,v['sets']['clean']['mean_clamp_delta']) for k,v in r['clamp'].items()],r['gaps']['2048']['new_banks'],flush=True)
if __name__=='__main__':main()
