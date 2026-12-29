#!/usr/bin/env python3
"""Causal test-time feature-readout adaptation probe on train-calib.

Extracts frozen deep-fusion features causally from the base checkpoint, then
tests strictly prequential (online, causal) readout adaptation over observed
bytes. Selection only uses train-calib; no panels.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (
    evaluate_train_calib_bpb, load_unified_checkpoint, bytes_to_bits_torch,
)


def bpb_from_logits(logits, y):
    bce = np.log1p(np.exp(-np.abs(logits))) + np.maximum(logits, 0.0) - logits * y
    bits = bce.sum(axis=1) / math.log(2.0)
    return float((bits.sum() + 8.0) / 8192.0)


def online_linear_resid(base, feats, y, lr=0.01, eps=1e-5, wd=0.0,
                        max_w=12.0, reset_per_seg=False, seed=0):
    """feats [T,8,K] float32; base [T,8]; y [T,8]; causal AdaGrad per bit."""
    T, B, K = feats.shape
    W = np.zeros((B, K), dtype=np.float64)
    G = np.full((B, K), 1e-6, dtype=np.float64)
    wb = np.zeros((B,), dtype=np.float64)
    gb = np.full((B,), 1e-6, dtype=np.float64)
    out = np.empty((T, B), dtype=np.float32)
    if reset_per_seg:
        segs = 4; seg_len = T // segs
        bounds = set([i * seg_len for i in range(segs + 1)])
    else:
        bounds = set()
    for t in range(T):
        if reset_per_seg and t in bounds:
            W.fill(0.0); G.fill(1e-6); wb.fill(0.0); gb.fill(1e-6)
        for b in range(B):
            f = feats[t, b].astype(np.float64)
            z = float(base[t, b]) + float(W[b] @ f) + float(wb[b])
            if z > 20.0: z = 20.0
            if z < -20.0: z = -20.0
            out[t, b] = z
            p = 1.0 / (1.0 + math.exp(-z))
            err = float(y[t, b]) - p
            G[b] += f * f
            step = lr * err / np.sqrt(G[b] + eps)
            W[b] += step * f
            gb[b] += 1.0
            wb[b] += lr * err / math.sqrt(gb[b] + eps)
            if wd > 0.0:
                W[b] *= (1.0 - wd)
            if max_w > 0:
                np.clip(W[b], -max_w, max_w, out=W[b])
                wb[b] = min(max_w, max(max_w * -1, wb[b]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--wiki-train', default='/home/ubuntu/data/v3data/wiki.train.raw')
    ap.add_argument('--retrieval-calib-cache', required=True)
    ap.add_argument('--cal-offset', type=int, default=17_500_000)
    ap.add_argument('--segment-bytes', type=int, default=2048)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='')
    ap.add_argument('--save-feats', default='')
    a = ap.parse_args()
    device = a.device if (a.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    model, meta = load_unified_checkpoint(a.checkpoint, device=device)
    model.eval()
    raw = np.memmap(a.wiki_train, mode='r', dtype=np.uint8)
    calib = np.stack([np.asarray(raw[a.cal_offset + j * a.segment_bytes:
                                        a.cal_offset + (j + 1) * a.segment_bytes],
                                  dtype=np.uint8).copy() for j in range(4)])
    arr = calib.reshape(-1)
    stream = torch.from_numpy(arr.astype(np.int64))[None].to(device)
    bits = bytes_to_bits_torch(stream)
    inp = bits[:, :-1].contiguous(); tgt = bits[:, 1:].contiguous()
    z = np.load(a.retrieval_calib_cache)
    feats_r = torch.from_numpy(np.asarray(z['feats'], dtype=np.float32)).to(device)
    r_arr = feats_r.reshape(-1, int(feats_r.shape[-2]), 8)[1:]
    rl = r_arr.unsqueeze(0).contiguous()
    rm = torch.ones((1, inp.shape[1]), device=device, dtype=torch.float32)
    captured = []
    def hook(mod, inputs, output):
        captured.append(output.detach().float())
    h = model.fusion.deep_net.register_forward_hook(hook)
    t0 = time.time()
    with torch.no_grad():
        logits, aux = model.forward_components(inp, tgt, retr_logits=rl, retr_mask=rm, return_aux=True)
    h.remove()
    print('EXTRACTED', len(captured), 'TIME', round(time.time()-t0,2), flush=True)
    if len(captured) != 8:
        raise RuntimeError(f'expected 8 deep calls, got {len(captured)}')
    logits = logits.float().cpu().numpy()[0]
    y = tgt.float().cpu().numpy()[0]
    fd = torch.stack(captured, dim=2)  # [1,T,8,dh]
    print('SHAPES', logits.shape, y.shape, tuple(fd.shape), flush=True)
    base_bpb = bpb_from_logits(logits, y)
    print('BASE_BPB', base_bpb, flush=True)
    T, B, D = fd.shape[1], fd.shape[2], fd.shape[3]
    feats = fd[0].cpu().numpy().astype(np.float32)  # [T,8,D]
    if a.save_feats:
        np.savez(a.save_feats, logits=logits, y=y, feats=feats.astype(np.float16))
        print('SAVED_FEATS', a.save_feats, flush=True)
    results = []
    # Raw full-dim linear adaptive residual over deep features.
    for lr in (0.001, 0.002, 0.005, 0.01, 0.02):
        for wd in (0.0, 0.001):
            t1 = time.time()
            out = online_linear_resid(logits, feats, y, lr=lr, wd=wd)
            v = bpb_from_logits(out, y)
            results.append(dict(kind='full', lr=lr, wd=wd, bpb=v, sec=round(time.time()-t1,2)))
            print('RESULT', json.dumps(results[-1]), flush=True)
    # Random-projected lower-dimensional adaptive residual.
    rng = np.random.default_rng(12345)
    R = rng.standard_normal((D, 128)).astype(np.float32) / math.sqrt(D)
    proj = (feats.reshape(-1, D) @ R).reshape(T, B, 128)
    for k in (16, 32, 64, 128):
        sub = proj[:, :, :k]
        for lr in (0.005, 0.01, 0.02, 0.05):
            t1 = time.time()
            out = online_linear_resid(logits, sub, y, lr=lr, wd=0.0)
            v = bpb_from_logits(out, y)
            results.append(dict(kind=f'proj{k}', lr=lr, bpb=v, sec=round(time.time()-t1,2)))
            print('RESULT', json.dumps(results[-1]), flush=True)
    best = min(results, key=lambda x: x['bpb'])
    print('BEST', json.dumps(best), 'GAIN', base_bpb - best['bpb'], flush=True)
    if a.out:
        json.dump(dict(base_bpb=base_bpb, best=best, results=results), open(a.out, 'w'), indent=1)

if __name__ == '__main__':
    main()
