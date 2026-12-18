"""Standalone byte-level evaluation for v3.79 multi-horizon retrieval.

Uses training bytes only for the suffix index and scores a held-out raw-byte
stream. It is intentionally separate from the symbiotic GPU runner until
matched CPU evidence establishes that the transport law is useful.
"""
import argparse
import hashlib
import json
import math
import numpy as np
from transport_horizons379 import MultiHorizonIndex


def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def evaluate(train_path, valid_path, max_bytes=65536, max_candidates=256,
             max_index_records=5_000_000, independence_gap=4096):
    train=np.memmap(train_path,dtype=np.uint8,mode="r")
    valid=np.memmap(valid_path,dtype=np.uint8,mode="r")
    if len(train)<=16 or len(valid)<=16:
        raise ValueError("both streams must contain more than 16 bytes")
    n=min(int(max_bytes),len(valid)-16)
    index=MultiHorizonIndex(train,max_candidates=max_candidates,
        max_index_records=max_index_records,independence_gap=independence_gap)
    counts=np.zeros(5,dtype=np.float64)
    sampled=np.zeros(5,dtype=np.float64)
    ess=np.zeros(5,dtype=np.float64)
    nll=0.0
    unigram=np.bincount(train,minlength=256).astype(np.float64)+0.5
    unigram/=unigram.sum()
    baseline=0.0
    covered=0
    for i in range(16,16+n):
        ctx=np.asarray(valid[i-16:i],dtype=np.uint8)
        target=int(valid[i])
        out=index.predict(ctx,before=len(train))
        nll-=math.log2(max(float(out.fused[target]),1e-300))
        baseline-=math.log2(float(unigram[target]))
        counts+=out.counts
        sampled+=out.sampled_counts
        ess+=out.effective
        covered+=int(out.counts[-1]>0)
    result={
        "status":"HORIZON_HELDOUT_EVALUATION_PASS",
        "train_sha256":digest(train_path),"valid_sha256":digest(valid_path),
        "train_bytes":len(train),"valid_bytes":len(valid),
        "scored_bytes":n,"index_records":len(index.records),
        "index_stride":index.index_stride,"max_candidates":max_candidates,
        "multi_horizon_bits_per_byte":nll/n,
        "training_unigram_bits_per_byte":baseline/n,
        "delta_vs_unigram_bits_per_byte":(nll-baseline)/n,
        "deepest_horizon_coverage":covered/n,
        "mean_index_matches_by_horizon":(counts/n).tolist(),
        "mean_sampled_candidates_by_horizon":(sampled/n).tolist(),
        "mean_effective_support_by_horizon":(ess/n).tolist(),
        "horizons_bytes":[2,4,8,12,16],
    }
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True)
    p.add_argument("--valid",required=True)
    p.add_argument("--max-bytes",type=int,default=65536)
    p.add_argument("--max-candidates",type=int,default=256)
    p.add_argument("--max-index-records",type=int,default=5_000_000)
    p.add_argument("--independence-gap",type=int,default=4096)
    p.add_argument("--out")
    a=p.parse_args()
    result=evaluate(a.train,a.valid,a.max_bytes,a.max_candidates,
                    a.max_index_records,a.independence_gap)
    text=json.dumps(result,indent=2,allow_nan=False)
    if a.out:
        with open(a.out,"w") as f:f.write(text+"\\n")
    print(text)


if __name__=="__main__":
    main()
