"""Sample raw binary output from an explicitly selected checkpoint/topology."""
import argparse
from pathlib import Path
import numpy as np,torch
from foundation import load
from probabilistic import generate_bits
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('arm',choices=['control','serial','branching']);p.add_argument('prompt',type=Path,help='packed binary input file');p.add_argument('out',type=Path);p.add_argument('--bits',type=int,default=512);p.add_argument('--seed',type=int,default=24);p.add_argument('--checkpoint',type=Path);a=p.parse_args();torch.set_num_threads(1)
 if a.bits<=0 or a.bits%8: p.error('--bits must be a positive multiple of eight for packed output')
 x=torch.tensor(np.unpackbits(np.frombuffer(a.prompt.read_bytes(),dtype=np.uint8))[None,:].copy());f=load(a.arm,torch.load(a.checkpoint or Path(a.arm)/'latest.pt',weights_only=True)).eval();v=generate_bits(f,x,a.bits,a.seed,1);a.out.write_bytes(np.packbits(v.numpy(),axis=1).tobytes())
