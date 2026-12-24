#!/usr/bin/env python3
"""Temporary CPU diagnostic: v2 Witten-Bell/word-ngram retrieval standalone BPB."""
import math, time, sys
import numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_unified import CausalCorpusMemory
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
raw = np.memmap(WIKI, mode="r", dtype=np.uint8)
seg_np = np.stack([np.asarray(raw[17_500_000 + j * 2048:17_500_000 + (j + 1) * 2048]).copy() for j in range(4)])
seg = torch.from_numpy(seg_np.astype(np.int64)); shifts = torch.arange(7, -1, -1)
y = ((seg.unsqueeze(-1) >> shifts) & 1).float()
# byte class masks for breakdown
b = seg_np
classes = {
    "space": (b == 32) | (b == 10) | (b == 13) | (b == 9),
    "lower": (b >= 97) & (b <= 122),
    "upper": (b >= 65) & (b <= 90),
    "digit": (b >= 48) & (b <= 57),
    "other": ~(((b == 32) | (b == 10) | (b == 13) | (b == 9)) | ((b >= 97) & (b <= 122)) | ((b >= 65) & (b <= 90)) | ((b >= 48) & (b <= 57))),
}
def bpb(bits, mask=None):
    t = torch.from_numpy(np.asarray(bits, dtype=np.float32))
    per = F.binary_cross_entropy_with_logits(t, y, reduction="none").sum(-1) / math.log(2.0)  # bits per byte
    if mask is not None:
        m = torch.from_numpy(mask.astype(np.float32))
        return float((per * m).sum() / max(1.0, float(m.sum())))
    return float(per.mean())

def run(tag, **kw):
    cm = CausalCorpusMemory(WIKI, exclude_span=(17500000, 17508192), holdout_bytes=2000000, cache_dir=None, **kw)
    t = time.monotonic()
    out = cm.scan(seg_np, use_cache=False)
    ctx, cmta, word, wmeta = out
    print("TAG", tag, "ctx_ch", ctx.shape[0], "word_ch", word.shape[0], "sec", round(time.monotonic() - t, 1), flush=True)
    for i in range(ctx.shape[0]):
        print("  ctx", i, "bpb", round(bpb(ctx[i]), 6), {k: round(bpb(ctx[i], m), 4) for k, m in classes.items()}, flush=True)
    for i in range(word.shape[0]):
        print("  word", i, "bpb", round(bpb(word[i]), 6), {k: round(bpb(word[i], m), 4) for k, m in classes.items()}, flush=True)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("old", "all"):
        run("old", orders=(2,4,6,8,10,12,16), alphas=(0.5,1.0,2.0), word_K=16, word_betas=(0.001,0.02,0.1))
    if mode in ("v2", "all"):
        run("v2", retrieval_v2=True)
    if mode in ("v2long", "all"):
        run("v2long", retrieval_v2=True,
            v2_orders=(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,24,32,48,64,96,128),
            v2_ctx_alphas=(-32.0,-16.0,-64.0))
    if mode in ("matrix", "all"):
        orders = (1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,24,32,48,64,96,128)
        cm = CausalCorpusMemory(WIKI, orders=(2,4), alphas=(1.0,), exclude_span=(17500000,17508192), holdout_bytes=2000000, cache_dir=None)
        import math as _m
        sched = {}
        Ls = np.array(orders, dtype=np.float64)
        sched["wb32_const"] = -32.0 * np.ones(len(orders))
        sched["wb16_const"] = -16.0 * np.ones(len(orders))
        sched["wb8_const"] = -8.0 * np.ones(len(orders))
        sched["wb2_const"] = -2.0 * np.ones(len(orders))
        sched["wb32_tau16"] = -32.0 * np.exp(-(Ls - 2.0) / 16.0)
        sched["wb16_tau24"] = -16.0 * np.exp(-(Ls - 2.0) / 24.0)
        sched["fixed005"] = 0.05 * np.ones(len(orders))
        sched["fixed02"] = 0.2 * np.ones(len(orders))
        sched["fixed1"] = 1.0 * np.ones(len(orders))
        sched["invL"] = np.maximum(0.02, 4.0 / Ls)
        sched["invL2"] = np.maximum(0.02, 32.0 / (Ls * Ls))
        names = list(sched.keys())
        mat = np.stack([sched[k] for k in names], 0)
        t = time.monotonic()
        bits, meta = cm.scan_ctx_matrix(seg_np, orders, mat, use_cache=False)
        print("MATRIX sec", round(time.monotonic() - t, 1), flush=True)
        for i, k in enumerate(names):
            print("  mat", k, "bpb", round(bpb(bits[i]), 6), {kk: round(bpb(bits[i], mm), 4) for kk, mm in classes.items()}, flush=True)
    if mode in ("word4", "all"):
        for models in [(-4.0,-4.0,-2.0), (-4.0,-4.0,-2.0,-1.0), (-16.0,-8.0,-4.0,-2.0), (-2.0,-2.0,-1.0,-0.5), (-1.0,-1.0,-0.5,-0.2)]:
            run("word4_"+str(models), retrieval_v2=True, v2_word_models=models)
