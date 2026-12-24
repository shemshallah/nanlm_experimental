#!/usr/bin/env python3
"""Temporary CPU test of retrieval memory upgrades on calib."""
import json, math, time, sys
import numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_unified import CausalCorpusMemory
WIKI="/home/ubuntu/data/v3data/wiki.train.raw"
seg_np=np.stack([np.asarray(np.memmap(WIKI,mode='r',dtype=np.uint8)[17_500_000+j*2048:17_500_000+(j+1)*2048]).copy() for j in range(4)])
segs=torch.from_numpy(seg_np.astype(np.int64)); shifts=torch.arange(7,-1,-1); y=((segs.unsqueeze(-1)>>shifts)&1).float().cuda()
def bpb(bits):
    t=torch.from_numpy(np.asarray(bits,dtype=np.float32)).cuda()
    return float(F.binary_cross_entropy_with_logits(t,y).item()/math.log(2)*8)
def per(bits):
    t=torch.from_numpy(np.asarray(bits,dtype=np.float32)).cuda()
    return [round(float(F.binary_cross_entropy_with_logits(t[j],y[j]).item()/math.log(2)*8),5) for j in range(4)]
orig=(2,4,6,8,10,12,16)
base=CausalCorpusMemory(WIKI,orders=orig,alphas=(0.5,1.0,2.0),word_K=16,word_betas=(0.001,0.02,0.1),exclude_span=(17500000,17508192),holdout_bytes=2000000,cache_dir=None)
mode=sys.argv[1] if len(sys.argv)>1 else 'all'
if mode in ('bigram','all'):
    for K in (16,):
        cm=CausalCorpusMemory(WIKI,orders=orig,alphas=(0.5,1.0,2.0),word_K=K,word_betas=(0.001,0.02,0.1),word_bigram_betas=(0.001,0.02,0.1),exclude_span=(17500000,17508192),holdout_bytes=2000000,cache_dir=None)
        t=time.monotonic(); bits,meta=cm.scan_word_bigram(seg_np,use_cache=False); print('WORD_BIGRAM sec',round(time.monotonic()-t,1), [round(bpb(bits[i]),5) for i in range(bits.shape[0])], flush=True)
if mode in ('long','all'):
    for orders,alphas in [((18,20,24,32),(0.05,0.2)),((24,32,48),(0.02,0.05)),((3,5,7,9,11,14,18,22,28),(0.5,1.0,2.0)),(orig+(20,24,32),(0.5,1.0,2.0))]:
        cm=CausalCorpusMemory(WIKI,orders=orders,alphas=alphas,word_K=16,word_betas=(0.001,0.02,0.1),exclude_span=(17500000,17508192),holdout_bytes=2000000,cache_dir=None)
        t=time.monotonic(); out=cm.scan(seg_np,use_cache=False); print('CTX',orders,alphas,'sec',round(time.monotonic()-t,1), [round(bpb(out[0][i]),5) for i in range(out[0].shape[0])], flush=True)
