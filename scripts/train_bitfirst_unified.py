#!/usr/bin/env python3
"""Train the single-weight bit-first unified symbiotic SSCF model.

One train-only path, one unified conditional-bit BPB objective (+ orthogonality
regularizer), all components jointly trained and saved in one checkpoint:

  Stage 1 (from-noise mirroring): random uniform source bytes streamed as bits
    under x_{t+1} = bit_reverse(x_t); all components initialized from noise and
    trained jointly until mirroring starts.
  Stage 2 (normal corpus bits): WikiText-103 train bytes converted through the
    same corpus->bits path; excludes the calibration span and train-tail
    holdout.  BitFirstCore + fresh NoTokenLM + fresh ByTeLM + bit-core
    conditional residual fusion + optional cached causal char/word n-gram
    retrieval channels train jointly under one final bit BPB loss.

No canonical branch, no external pretrained/vendored architecture, no
transformers, no transformer.  One self-contained checkpoint format
``sscf-bitfirst-unified-v3``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binarylm.bitfirst_unified import (
    CHECKPOINT_FORMAT,
    BitFirstUnifiedLM,
    bytes_to_bits_torch,
    evaluate_branch_train_calib_bpb,
    evaluate_train_calib_bpb,
    load_unified_checkpoint,
    new_bitfirst_model_from_noise,
    param_breakdown,
    param_count,
    save_unified_checkpoint,
)
from binarylm.muon import Muon

LN2 = math.log(2.0)
_REV_TABLE = np.array(
    [int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8
)


def build_model_cfg(a) -> dict:
    core_cfg = dict(
        d_model=int(a.d_model), n_layers=int(a.n_layers),
        n_heads=int(a.n_heads), head_dim=int(a.head_dim),
        mlp_hidden=int(a.mlp_hidden), conv_kernel=int(a.conv_kernel),
        head_hid=int(a.head_hid), chunk=int(a.chunk),
        hash_buckets=int(a.core_hash_buckets), hash_dim=int(a.core_hash_dim),
        hash_offsets=tuple(int(x) for x in str(a.core_hash_offsets).split(",") if x.strip()),
        use_frontier=not bool(a.disable_frontier_modules),
        long_mem_buckets=int(a.core_long_mem_buckets),
        long_mem_dim=int(a.core_long_mem_dim),
        long_mem_offsets=tuple(
            int(x) for x in str(a.core_long_mem_offsets).split(",") if x.strip()),
        long_mem_views=int(a.core_long_mem_views),
    )
    nt_patch = tuple(int(x) for x in str(a.nt_patch_sizes).split(",") if x.strip())
    nt_cfg = dict(
        d_model=int(a.nt_d_model), n_layers=int(a.nt_layers),
        n_heads=int(a.nt_heads), head_dim=int(a.nt_head_dim),
        mlp_hidden=int(a.nt_mlp_hidden), conv_kernel=int(a.nt_conv_kernel),
        patch_sizes=nt_patch, chunk=int(a.nt_chunk),
        hash_buckets=int(a.nt_hash_buckets), hash_dim=int(a.nt_hash_dim),
        hash_offsets=tuple(int(x) for x in str(a.nt_hash_offsets).split(",") if x.strip()),
        use_frontier=not bool(a.disable_frontier_modules),
    )
    bt_dil = tuple(int(x) for x in str(a.bt_dilations).split(",") if x.strip())
    bt_cfg = dict(
        d_model=int(a.bt_d_model), n_layers=int(a.bt_layers),
        n_heads=int(a.bt_heads), head_dim=int(a.bt_head_dim),
        mlp_hidden=int(a.bt_mlp_hidden), conv_kernel=int(a.bt_conv_kernel),
        dilations=bt_dil, patch_size=int(a.bt_patch_size),
        chunk=int(a.bt_chunk),
        hash_buckets=int(a.bt_hash_buckets), hash_dim=int(a.bt_hash_dim),
        hash_offsets=tuple(int(x) for x in str(a.bt_hash_offsets).split(",") if x.strip()),
        use_frontier=not bool(a.disable_frontier_modules),
    )
    mask_vals = [float(x) for x in str(a.retrieval_channel_mask).split(",") if x.strip()]
    mask = tuple(mask_vals) if mask_vals else None
    if mask is not None and len(mask) != int(a.retrieval_channels):
        raise ValueError("--retrieval-channel-mask must match --retrieval-channels")
    return dict(
        core_config=core_cfg, notokenlm_config=nt_cfg,
        bytelm_config=bt_cfg, fusion_hid=int(a.fusion_hid),
        fusion_wide_hid=int(a.fusion_wide_hid),
        fusion_temporal_dim=int(a.fusion_temporal_dim),
        fusion_temporal_layers=int(a.fusion_temporal_layers),
        fusion_temporal_dilations=tuple(
            int(x) for x in str(a.fusion_temporal_dilations).split(",") if x.strip()),
        fusion_temporal_kernel=int(a.fusion_temporal_kernel),
        fusion_temporal_long_dilations=tuple(
            int(x) for x in str(a.fusion_temporal_long_dilations).split(",") if x.strip()),
        fusion_temporal_long_layers=int(a.fusion_temporal_long_layers),
        fusion_temporal_wide_dim=int(a.fusion_temporal_wide_dim),
        fusion_temporal_wide_layers=int(a.fusion_temporal_wide_layers),
        fusion_temporal_wide_dilations=tuple(
            int(x) for x in str(a.fusion_temporal_wide_dilations).split(",") if x.strip()),
        fusion_temporal_wide_long_dilations=tuple(
            int(x) for x in str(a.fusion_temporal_wide_long_dilations).split(",") if x.strip()),
        fusion_temporal_wide_long_layers=int(a.fusion_temporal_wide_long_layers),
        fusion_temporal_wide_kernel=int(a.fusion_temporal_wide_kernel),
        fusion_temporal_ultra_dim=int(a.fusion_temporal_ultra_dim),
        fusion_temporal_ultra_layers=int(a.fusion_temporal_ultra_layers),
        fusion_temporal_ultra_dilations=tuple(
            int(x) for x in str(a.fusion_temporal_ultra_dilations).split(",") if x.strip()),
        fusion_temporal_ultra_kernel=int(a.fusion_temporal_ultra_kernel),
        fusion_temporal_ultra_windows=tuple(
            int(x) for x in str(a.fusion_temporal_ultra_windows).split(",") if x.strip()),
        long_branch_dim=int(a.long_branch_dim),
        long_branch_layers=int(a.long_branch_layers),
        long_branch_heads=int(a.long_branch_heads),
        long_branch_head_dim=int(a.long_branch_head_dim),
        long_branch_mlp_hidden=int(a.long_branch_mlp_hidden),
        long_branch_conv_kernel=int(a.long_branch_conv_kernel),
        long_branch_chunk=int(a.long_branch_chunk),
        long_branch_use_frontier=not bool(a.long_branch_no_frontier),
        long_branch_gate_init=float(a.long_branch_gate_init),
        long_branch_mode=str(a.long_branch_mode or "hidden"),
        long_branch_head_hid=int(a.long_branch_head_hid),
        long_branch_dropout=(float(a.long_branch_dropout)
                             if float(a.long_branch_dropout) >= 0 else 0.0),
        n_retrieval_channels=int(a.retrieval_channels),
        fusion_hash_buckets=int(a.fusion_hash_buckets),
        fusion_hash_dim=int(a.fusion_hash_dim),
        fusion_hash_offsets=tuple(int(x) for x in str(a.fusion_hash_offsets).split(",") if x.strip()),
        retrieval_channel_mask=mask,
        fusion_hash_enabled=not bool(a.disable_fusion_hash),
        include_hash_memory=not bool(a.omit_fusion_hash_memory),
    )


def build_rich_access_masks(model, r_old: int, r_new: int):
    """Boolean update masks for only the new rich-channel slices/readouts."""
    h = int(model.fusion.core_proj.out_features)
    masks = {}
    for name, p in model.named_parameters():
        shape = p.shape
        m = None
        if name.startswith("fusion.rich_"):
            m = torch.ones(shape, dtype=torch.bool, device=p.device)
        elif name == "fusion.scalar_proj.weight":
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[:, 2 + r_old:2 + r_new] = True
        elif name == "fusion.retr_linear":
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[:, r_old:r_new] = True
        elif name == "fusion.bayes_weights":
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[:, 2 + r_old:2 + r_new] = True
        elif any(tok in name for tok in (".temp_attn.", ".temp_wide_attn.",
                                         ".temp_ultra_attn.")):
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            if name.endswith(".weight"):
                m[1 + r_old:1 + r_new, :] = True
            else:
                m[1 + r_old:1 + r_new] = True
        elif name == "fusion.temp_in_proj.weight":
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[:, r_old:r_new] = True
        elif name in ("fusion.temp_wide_in_proj.weight",
                      "fusion.temp_ultra_in_proj.weight"):
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[:, r_old:r_new] = True
            m[:, r_new + r_old:r_new + r_new] = True
        elif name == "long_branch.retr_proj.weight":
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[:, r_old * 8:r_new * 8] = True
        elif name == "long_branch.retr_bit_proj.weight":
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[:, r_old:r_new] = True
        elif name in ("long_branch.retr_norm.weight",
                      "long_branch.retr_norm.bias"):
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[r_old * 8:r_new * 8] = True
        elif name in ("fusion.deep_net.0.weight", "fusion.deep_net.0.bias"):
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[h + r_old:h + r_new] = True
        elif name == "fusion.deep_net.1.weight":
            m = torch.zeros(shape, dtype=torch.bool, device=p.device)
            m[:, h + r_old:h + r_new] = True
        if m is not None and bool(m.any()):
            masks[name] = m
    return masks


def make_noise_mirror_batch(B: int, T: int, rng: np.random.Generator,
                            device: str):
    src = rng.integers(0, 256, size=(B, 1), dtype=np.uint8)
    seq = np.empty((B, T + 1), dtype=np.uint8)
    seq[:, 0::2] = src
    seq[:, 1::2] = _REV_TABLE[src]
    raw = torch.from_numpy(seq).to(device)
    bits = bytes_to_bits_torch(raw)
    return bits[:, :-1].contiguous(), bits[:, 1:].contiguous()


class CorpusBitsSampler:
    """Train-only corpus sampler converting packed bytes to the unified bit stream."""

    def __init__(self, path: str, seq: int, cal_lo: int, cal_hi: int,
                 holdout_bytes: int, seed: int):
        self.wiki = np.memmap(path, mode="r", dtype=np.uint8)
        self.seq = int(seq)
        self.cal_lo = int(cal_lo)
        self.cal_hi = int(cal_hi)
        self.holdout = int(holdout_bytes)
        self.length = len(self.wiki)
        self.max_start = self.length - self.holdout - (self.seq + 1)
        if self.max_start <= 1:
            raise ValueError("corpus too short for requested sequence/holdout")
        self.rng = np.random.default_rng(int(seed) + 7919)

    def sample_rows(self, n: int) -> np.ndarray:
        offs = self.rng.integers(0, self.max_start, size=int(n), dtype=np.int64)
        while True:
            bad = (offs + self.seq + 1 > self.cal_lo) & (offs < self.cal_hi)
            if not bool(bad.any()):
                break
            offs[bad] = self.rng.integers(0, self.max_start,
                                          size=int(bad.sum()), dtype=np.int64)
        return np.stack([
            np.asarray(self.wiki[int(o):int(o) + self.seq + 1], dtype=np.uint8)
            for o in offs
        ])

    def sample_bits_batch(self, B: int, device: str):
        rows = self.sample_rows(B)
        bits = bytes_to_bits_torch(torch.from_numpy(rows).to(device))
        return bits[:, :-1].contiguous(), bits[:, 1:].contiguous()


class ExtraCorpusSampler:
    """Uniform random-window sampler over an extra train-only raw corpus."""

    def __init__(self, path: str, seq: int, seed: int):
        self.data = np.memmap(path, mode="r", dtype=np.uint8)
        self.seq = int(seq)
        self.length = len(self.data)
        self.max_start = self.length - (self.seq + 1)
        if self.max_start <= 1:
            raise ValueError("extra corpus too short for requested sequence")
        self.rng = np.random.default_rng(int(seed) + 104729)

    def sample_rows(self, n: int) -> np.ndarray:
        offs = self.rng.integers(0, self.max_start, size=int(n), dtype=np.int64)
        return np.stack([
            np.asarray(self.data[int(o):int(o) + self.seq + 1], dtype=np.uint8)
            for o in offs
        ])


def compute_retrieval_feats(wiki: str, segments: np.ndarray, cal_lo: int,
                            cal_hi: int, holdout: int,
                            orders, ctx_alphas, wb_beta: float) -> np.ndarray:
    """Channels: char context alphas + word-bigram beta -> [N,T,R,8]."""
    from binarylm.sscf_unified import CausalCorpusMemory
    cm = CausalCorpusMemory(
        str(wiki), orders=tuple(orders), alphas=tuple(float(x) for x in ctx_alphas),
        word_K=16, word_betas=(), word_bigram_betas=(float(wb_beta),),
        exclude_span=(int(cal_lo), int(cal_hi)),
        holdout_bytes=int(holdout), cache_dir=None)
    ctx, _ = cm.scan(segments, use_cache=False)
    wb, _ = cm.scan_word_bigram(segments, use_cache=False)
    chans = [ctx[i] for i in range(ctx.shape[0])] + [wb[0]]
    return np.stack(chans, axis=2).astype(np.float32)


def _ctx_alphas(a):
    vals = [float(x) for x in str(a.retrieval_ctx_alphas).split(",") if x.strip()]
    return vals if vals else [2.0]


def load_calib_retrieval(a, calib: np.ndarray, R: int) -> torch.Tensor:
    cache = Path(a.retrieval_calib_cache) if a.retrieval_calib_cache else None
    if cache is not None and cache.exists():
        z = np.load(cache)
        feats = np.asarray(z["feats"], dtype=np.float32)
        if feats.shape[:2] == calib.shape and feats.shape[2] == R:
            return torch.from_numpy(feats).cuda()
    orders = [int(x) for x in str(a.retrieval_orders).split(",") if x.strip()]
    feats = compute_retrieval_feats(
        a.wiki_train, calib, a.cal_lo, a.cal_hi, a.holdout_bytes,
        orders, _ctx_alphas(a), a.retrieval_wb_beta)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, bytes=calib, feats=feats)
    return torch.from_numpy(feats).cuda()


class UnifiedOptimizer:
    """One optimizer facade: AdamW for dense params + SparseAdam for hash tables."""

    def __init__(self, dense_groups, sparse_params, lr, betas=(0.9, 0.95),
                 eps=1e-8, sparse_lr_mult: float = 1.0,
                 muon_params=None, muon_lr_mult: float = 1.0,
                 muon_momentum: float = 0.95, muon_ns_steps: int = 5,
                 weight_decay: float = 0.01, fused_adam: bool = False):
        fused_ok = False
        if bool(fused_adam) and torch.cuda.is_available():
            try:
                self.dense = torch.optim.AdamW(
                    dense_groups, lr=lr, betas=betas, eps=eps, fused=True)
                fused_ok = True
            except Exception:
                fused_ok = False
        if not fused_ok:
            self.dense = torch.optim.AdamW(
                dense_groups, lr=lr, betas=betas, eps=eps)
        self.sparse = (torch.optim.SparseAdam(sparse_params, lr=lr,
                                              betas=betas, eps=eps)
                       if sparse_params else None)
        self.muon = (Muon(muon_params, lr=lr * float(muon_lr_mult),
                          momentum=float(muon_momentum),
                          nesterov=True, ns_steps=int(muon_ns_steps),
                          weight_decay=float(weight_decay),
                          lr_mult=float(muon_lr_mult))
                     if muon_params else None)
        for g in self.dense.param_groups:
            g["lr_mult"] = 1.0
        if self.sparse is not None:
            for g in self.sparse.param_groups:
                g["lr_mult"] = float(sparse_lr_mult)

    @property
    def param_groups(self):
        groups = []
        if self.muon is not None:
            groups += list(self.muon.param_groups)
        groups += list(self.dense.param_groups)
        if self.sparse is not None:
            groups += list(self.sparse.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True):
        self.dense.zero_grad(set_to_none=set_to_none)
        if self.sparse is not None:
            self.sparse.zero_grad(set_to_none=set_to_none)
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.dense.step()
        if self.sparse is not None:
            self.sparse.step()
        if self.muon is not None:
            self.muon.step()


class _ConcatRows:
    """Row-sharded wrapper over multiple memmap arrays (no disk copy)."""
    def __init__(self, parts):
        self.parts = list(parts)
        self.shape = (sum(int(p.shape[0]) for p in self.parts),) + tuple(self.parts[0].shape[1:])
        self.dtype = self.parts[0].dtype
        self.ndim = len(self.shape)
        self.nbytes = int(sum(int(p.nbytes) for p in self.parts))
        self._cum = np.cumsum([0] + [int(p.shape[0]) for p in self.parts])

    def __len__(self):
        return int(self.shape[0])

    def _rows(self, idx):
        idx = np.asarray(idx)
        if idx.ndim == 0:
            idx = idx.reshape(1)
        outs = []
        for pi, part in enumerate(self.parts):
            lo, hi = int(self._cum[pi]), int(self._cum[pi + 1])
            j = np.nonzero((idx >= lo) & (idx < hi))[0]
            if j.size:
                # map back to original fancy-index order later via argsort
                local = idx[j] - lo
                vals = np.asarray(part[local])
                outs.append((j, vals))
        if not outs:
            raise IndexError("empty row index")
        out = None
        for j, vals in outs:
            if out is None:
                out = np.empty((idx.shape[0],) + vals.shape[1:], dtype=vals.dtype)
            out[j] = vals
        return out

    def __getitem__(self, key):
        if isinstance(key, tuple):
            idx = key[0]
            rest = key[1:]
            if isinstance(idx, slice):
                idx = np.arange(self.shape[0])[idx]
            rows = self._rows(idx)
            return rows[(slice(None),) + rest]
        if isinstance(key, slice):
            idx = np.arange(self.shape[0])[key]
            return self._rows(idx)
        if isinstance(key, (int, np.integer)):
            k = int(key)
            if k < 0: k += self.shape[0]
            for pi, part in enumerate(self.parts):
                lo, hi = int(self._cum[pi]), int(self._cum[pi + 1])
                if lo <= k < hi:
                    return part[k - lo]
            raise IndexError(k)
        return self._rows(key)


def _load_one_pool_dir(p, R_expected, seq):
    if p.is_dir():
        for feat_name in ("pool_feats_f16.npy", "pool_feats.npy"):
            fp = p / feat_name
            bp = p / "pool_bytes.npy"
            if fp.exists() and bp.exists():
                pb = np.load(bp, mmap_mode="r")
                pf = np.load(fp, mmap_mode="r")
                if (pb.ndim == 2 and pf.ndim == 4
                        and pb.shape[1] == seq + 1
                        and pf.shape[1] == seq + 1
                        and pf.shape[2] == R_expected
                        and pb.shape[0] == pf.shape[0]):
                    return pb, pf
    return None, None


def load_retrieval_pool(a):
    raw_pool = str(a.retrieval_pool) if a.retrieval_pool else ""
    if not raw_pool:
        return None, None
    R_expected = int(a.retrieval_channels)
    # Optional comma-separated multiple pool directories; concatenated logically.
    paths = [Path(x.strip()) for x in raw_pool.split(',') if x.strip()]
    if len(paths) > 1:
        pbs, pfs = [], []
        for pth in paths:
            if not pth.exists():
                continue
            pb, pf = _load_one_pool_dir(pth, R_expected, a.seq)
            if pb is not None:
                pbs.append(pb); pfs.append(pf)
        if not pbs:
            return None, None
        if len(pbs) == 1:
            pb, pf = pbs[0], pfs[0]
            ncap = int(getattr(a, "retrieval_pool_max_rows", 0) or 0)
            if ncap > 0:
                pb = pb[:ncap]; pf = pf[:ncap]
            return pb, pf
        return _ConcatRows(pbs), _ConcatRows(pfs)
    p = paths[0] if paths else None
    if p is None or not p.exists():
        return None, None
    pb, pf = _load_one_pool_dir(p, R_expected, a.seq)
    if pb is not None:
        ncap = int(getattr(a, "retrieval_pool_max_rows", 0) or 0)
        if ncap > 0:
            pb = pb[:ncap]; pf = pf[:ncap]
        return pb, pf
    files = sorted(p.glob("*.npz")) if p.is_dir() else [p]
    parts_b, parts_f = [], []
    for f in files:
        z = np.load(f)
        b = np.asarray(z["bytes"], dtype=np.uint8)
        ft = np.asarray(z["feats"], dtype=np.float32)
        if b.shape[1] != a.seq + 1 or ft.shape[1] != a.seq + 1:
            continue
        if ft.ndim != 4 or ft.shape[2] != R_expected:
            continue
        parts_b.append(b)
        parts_f.append(ft)
    if not parts_b:
        return None, None
    n = sum(x.shape[0] for x in parts_b)
    pool_b = np.empty((n, a.seq + 1), dtype=np.uint8)
    pool_f = np.empty((n, a.seq + 1, R_expected, 8), dtype=np.float32)
    off = 0
    for b, ft in zip(parts_b, parts_f):
        ln = b.shape[0]
        pool_b[off:off + ln] = b
        pool_f[off:off + ln] = ft
        off += ln
    del parts_b, parts_f
    return pool_b, pool_f


def set_corpus_lr(opt: torch.optim.Optimizer, step_in_stage: int,
                  total_steps: int, peak_lr: float, min_lr: float,
                  warmup: int, wsd: bool = False,
                  stable_frac: float = 0.6) -> float:
    if warmup > 0 and step_in_stage < warmup:
        lr = peak_lr * float(step_in_stage + 1) / float(warmup)
    elif wsd:
        stable_end = warmup + max(1, int(round(max(0, total_steps - warmup)
                                                    * float(stable_frac))))
        if step_in_stage < stable_end:
            lr = peak_lr
        else:
            denom = max(1, total_steps - stable_end)
            prog = min(1.0, max(0.0, float(step_in_stage - stable_end) / float(denom)))
            lr = peak_lr - (peak_lr - min_lr) * prog
    else:
        denom = max(1, total_steps - warmup)
        prog = min(1.0, max(0.0, float(step_in_stage - warmup) / float(denom)))
        lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
    for g in opt.param_groups:
        g["lr"] = lr * float(g.get("lr_mult", 1.0))
    return lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki-train", default="/home/ubuntu/data/v3data/wiki.train.raw")
    ap.add_argument("--out", default="/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--reset-retrieval-fusion", action="store_true",
                    help="on resume, zero retrieval-specific fusion weights to recalibrate on clean pool")
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--calib-seg-bytes", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="number of micro-batches per optimizer step for normal/fusion training")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--min-lr", type=float, default=4e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--sparse-lr-mult", type=float, default=0.3,
                    help="SparseAdam learning-rate multiplier relative to dense AdamW")
    ap.add_argument("--muon-lr", type=float, default=0.002,
                    help="Muon peak learning rate (hidden 2D matrices); orthogonalized updates")
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--muon-ns-steps", type=int, default=5)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ortho-weight", type=float, default=0.2)
    ap.add_argument("--aux-core-weight", type=float, default=1.0,
                    help="weight of auxiliary bit-core BPB loss keeping the primary bit path strong")
    ap.add_argument("--stage1-max-steps", type=int, default=100)
    ap.add_argument("--stage1-lr", type=float, default=1e-3)
    ap.add_argument("--stage1-bit-acc", type=float, default=0.95)
    ap.add_argument("--stage1-exact-acc", type=float, default=0.60)
    ap.add_argument("--stage1-check-every", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-run-best", action="store_true",
                    help="also save best eval of this run even if it does not beat resume baseline")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--compile-mode", default="default",
                    help="torch.compile mode (default, reduce-overhead, max-autotune)")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--fp16", action="store_true",
                    help="use float16 autocast + GradScaler (for T4/P100 Kaggle GPUs)")
    ap.add_argument("--fused-adam", action="store_true",
                    help="use CUDA fused AdamW for dense parameters")
    ap.add_argument("--cudnn-benchmark", action="store_true",
                    help="enable cudnn benchmark (fixed-shape speed option)")
    # Bit core
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--mlp-hidden", type=int, default=2048)
    ap.add_argument("--conv-kernel", type=int, default=5)
    ap.add_argument("--head-hid", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--core-hash-buckets", type=int, default=8000000)
    ap.add_argument("--core-hash-dim", type=int, default=8)
    ap.add_argument("--core-hash-offsets", default="0,1,2,4,6,8,10,12,14,15")
    ap.add_argument("--core-long-mem-buckets", type=int, default=0,
                    help="optional large long-context hashed neural memory table buckets")
    ap.add_argument("--core-long-mem-dim", type=int, default=8)
    ap.add_argument("--core-long-mem-offsets",
                    default="1,2,4,8,12,16,24,32,48,64")
    ap.add_argument("--core-long-mem-views", type=int, default=8)
    # Fresh NoTokenLM feeder
    ap.add_argument("--nt-d-model", type=int, default=256)
    ap.add_argument("--nt-layers", type=int, default=1)
    ap.add_argument("--nt-heads", type=int, default=2)
    ap.add_argument("--nt-head-dim", type=int, default=16)
    ap.add_argument("--nt-mlp-hidden", type=int, default=512)
    ap.add_argument("--nt-conv-kernel", type=int, default=5)
    ap.add_argument("--nt-patch-sizes", default="4,16")
    ap.add_argument("--nt-chunk", type=int, default=256)
    ap.add_argument("--nt-hash-buckets", type=int, default=8000000)
    ap.add_argument("--nt-hash-dim", type=int, default=8)
    ap.add_argument("--nt-hash-offsets", default="0,1,2,3,7,11,15")
    # Fresh ByTeLM feeder
    ap.add_argument("--bt-d-model", type=int, default=256)
    ap.add_argument("--bt-layers", type=int, default=1)
    ap.add_argument("--bt-heads", type=int, default=2)
    ap.add_argument("--bt-head-dim", type=int, default=16)
    ap.add_argument("--bt-mlp-hidden", type=int, default=512)
    ap.add_argument("--bt-conv-kernel", type=int, default=3)
    ap.add_argument("--bt-dilations", default="1,2,4,8")
    ap.add_argument("--bt-patch-size", type=int, default=8)
    ap.add_argument("--bt-chunk", type=int, default=256)
    ap.add_argument("--bt-hash-buckets", type=int, default=7800000)
    ap.add_argument("--bt-hash-dim", type=int, default=8)
    ap.add_argument("--bt-hash-offsets", default="0,1,2,3,4,5,6,7,8")
    ap.add_argument("--fusion-hid", type=int, default=128)
    ap.add_argument("--fusion-wide-hid", type=int, default=0,
                    help="optional wider residual fusion MLP hidden width (zero-impact init)")
    ap.add_argument("--fusion-temporal-dim", type=int, default=0,
                    help="optional bit-time causal retrieval temporal encoder dim (zero-impact init)")
    ap.add_argument("--fusion-temporal-layers", type=int, default=2)
    ap.add_argument("--fusion-temporal-dilations", default="1,2,4,8,16,32")
    ap.add_argument("--fusion-temporal-kernel", type=int, default=3)
    ap.add_argument("--fusion-temporal-long-dilations", default="")
    ap.add_argument("--fusion-temporal-long-layers", type=int, default=0)
    ap.add_argument("--fusion-temporal-wide-dim", type=int, default=0,
                    help="optional wider parallel bit-time temporal branch dim")
    ap.add_argument("--fusion-temporal-wide-layers", type=int, default=2)
    ap.add_argument("--fusion-temporal-wide-dilations", default="1,2,4,8,16,32")
    ap.add_argument("--fusion-temporal-wide-long-dilations",
                    default="64,128,256,512,1024")
    ap.add_argument("--fusion-temporal-wide-long-layers", type=int, default=2)
    ap.add_argument("--fusion-temporal-wide-kernel", type=int, default=3)
    ap.add_argument("--fusion-temporal-ultra-dim", type=int, default=0,
                    help="optional long-context temporal neural memory branch dim")
    ap.add_argument("--fusion-temporal-ultra-layers", type=int, default=2)
    ap.add_argument("--fusion-temporal-ultra-dilations",
                    default="1,4,16,64,256,1024,2048,4096")
    ap.add_argument("--fusion-temporal-ultra-kernel", type=int, default=3)
    ap.add_argument("--fusion-temporal-ultra-windows",
                    default="64,256,1024,4096")
    ap.add_argument("--long-branch-dim", type=int, default=0,
                    help="fresh dense long-context byte encoder branch width")
    ap.add_argument("--long-branch-layers", type=int, default=8)
    ap.add_argument("--long-branch-heads", type=int, default=8)
    ap.add_argument("--long-branch-head-dim", type=int, default=64)
    ap.add_argument("--long-branch-mlp-hidden", type=int, default=1536)
    ap.add_argument("--long-branch-conv-kernel", type=int, default=5)
    ap.add_argument("--long-branch-chunk", type=int, default=256)
    ap.add_argument("--long-branch-no-frontier", action="store_true")
    ap.add_argument("--long-branch-gate-init", type=float, default=0.1)
    ap.add_argument("--long-branch-mode", choices=("hidden", "logits"), default=None,
                    help="dense branch output mode: hidden residual or conditional-bit logit residual")
    ap.add_argument("--long-branch-head-hid", type=int, default=256)
    ap.add_argument("--long-branch-dropout", type=float, default=-1.0,
                    help="dense branch residual dropout (-1 keeps checkpoint/branch default)")
    ap.add_argument("--fusion-hash-buckets", type=int, default=9100000)
    ap.add_argument("--fusion-hash-dim", type=int, default=8)
    ap.add_argument("--fusion-hash-offsets", default="0,1,2,3,4,5,7,9,11,13,15")
    # Frontier causal multi-channel char-context + word-bigram retrieval
    ap.add_argument("--retrieval-pool", default="/home/ubuntu/data/retr_pool_v4_shards")
    ap.add_argument("--retrieval-pool-frac", type=float, default=0.25)
    ap.add_argument("--retrieval-pool-max-rows", type=int, default=0,
                    help="optional cap to use only the first N rows of the retrieval pool (train/val split)")
    ap.add_argument("--extra-train-corpus", default="",
                    help="optional extra train-only raw byte corpus mixed into raw training batches")
    ap.add_argument("--extra-train-frac", type=float, default=1.0,
                    help="fraction of raw training rows drawn from --extra-train-corpus")
    ap.add_argument("--replay-corpus", default="",
                    help="optional old replay corpus path mixed into local raw rows")
    ap.add_argument("--replay-frac", type=float, default=0.0,
                    help="fraction of local raw rows drawn from --replay-corpus")
    ap.add_argument("--anchor-distill-weight", type=float, default=0.0,
                    help="frozen starting-model soft-target BCE distillation weight")
    ap.add_argument("--anchor-l2-weight", type=float, default=0.0,
                    help="L2-SP penalty weight toward starting checkpoint trainable params")
    ap.add_argument("--extra-val-file", default="",
                    help="optional raw byte file for extra held-out validation BPB logging")
    ap.add_argument("--extra-val-offset", type=int, default=0,
                    help="byte offset in --extra-val-file for an 8192-byte validation span")
    ap.add_argument("--extra-val-feats", default="",
                    help="optional .npy causal retrieval features for --extra-val-file")
    ap.add_argument("--retrieval-calib-cache", default="/home/ubuntu/work/retr_calib_v4.npz")
    ap.add_argument("--retrieval-orders", default="2,4,6,8,10,12,16")
    ap.add_argument("--retrieval-ctx-alphas", default="1.0,2.0")
    ap.add_argument("--retrieval-wb-beta", type=float, default=0.02)
    ap.add_argument("--retrieval-channels", type=int, default=3)
    ap.add_argument("--expand-retrieval-channels", type=int, default=0,
                    help="on resume, expand legacy fusion retrieval channels (padded zero-init)")
    ap.add_argument("--retrieval-channel-names", default="",
                    help="comma-separated channel labels stored in metadata")
    ap.add_argument("--retrieval-channel-mask", default="",
                    help="comma-separated 0/1 gates applied inside the model to retrieval channels")
    ap.add_argument("--disable-fusion-hash", action="store_true",
                    help="bypass the fusion sparse hash memory branch")
    ap.add_argument("--omit-fusion-hash-memory", action="store_true",
                    help="omit fusion sparse hash table parameters entirely (for warm-start expansions)")
    ap.add_argument("--train-fusion-only", action="store_true",
                    help="freeze core/feeders and train only fusion head (pilot mode)")
    ap.add_argument("--train-backbone-only", action="store_true",
                    help="freeze fusion head and train only core/feeders")
    ap.add_argument("--train-memory-only", action="store_true",
                    help="freeze the base and train only the new long_mem branch")
    ap.add_argument("--train-long-branch-only", action="store_true",
                    help="freeze the base and train only the new dense long_branch encoder")
    ap.add_argument("--train-long-branch-core-only", action="store_true",
                    help="fast path: train long_branch against bit-core loss only (skip fusion/feeders forward)")
    ap.add_argument("--train-long-branch-lm-only", action="store_true",
                    help="fast path: train logit-mode long_branch as standalone byte LM on full corpus")
    ap.add_argument("--train-core-lm-only", action="store_true",
                    help="fast path: train bit_core alone as standalone byte LM on full corpus")
    ap.add_argument("--train-long-branch-residual", action="store_true",
                    help="fast path: train logit-mode long_branch as residual on frozen base logits")
    ap.add_argument("--train-long-branch-fusion", action="store_true",
                    help="deep symbiotic: freeze base core/feeders and jointly train long_branch + full fusion")
    ap.add_argument("--train-deep-fusion-head-only", action="store_true",
                    help="freeze base/branch/legacy fusion and train only fusion.deep_* residual head")
    ap.add_argument("--train-rich-head-only", action="store_true",
                    help="freeze everything and train only fusion.rich_* rich-expert residual head")
    ap.add_argument("--train-rich-access-only", action="store_true",
                    help="freeze all old weights and train only the expanded R-channel slices in fusion/branch/deep head")
    ap.add_argument("--train-prefixes", default="",
                    help="freeze all params except names starting with any comma-separated prefix")
    ap.add_argument("--train-lora-only", action="store_true",
                    help="freeze all base params and train only LoRA A/B adapter parameters")
    ap.add_argument("--rich-base-channels", type=int, default=40)
    ap.add_argument("--cache-residual-base-logits", action="store_true",
                    help="precompute frozen base logits for retrieval pool before residual training")
    ap.add_argument("--residual-raw-every", type=int, default=0,
                    help="every K residual steps insert one raw full-corpus branch-LM step (0=off)")
    ap.add_argument("--residual-raw-weight", type=float, default=1.0,
                    help="loss scale for raw-corpus auxiliary branch-LM steps")
    ap.add_argument("--retrieval-channel-dropout", type=float, default=0.0,
                    help="random per-row retrieval-channel dropout probability during fusion training")
    ap.add_argument("--self-distill-weight", type=float, default=0.0,
                    help="student-teacher self-distillation weight (teacher = same model clean view under no_grad)")
    ap.add_argument("--label-weight", type=float, default=1.0,
                    help="ground-truth conditional-bit BCE weight (self-distill-only uses 0)")
    ap.add_argument("--frozen-teacher-logits", default="",
                    help="optional .npy [N,seq,8] cached clean teacher logits aligned to pool rows")
    ap.add_argument("--save-final", action="store_true",
                    help="unconditionally save final weights at end of stage2 (for staged runs)")
    ap.add_argument("--save-branch-best", action="store_true",
                    help="save checkpoint to --out whenever standalone branch train-calib BPB improves")
    ap.add_argument("--save-eval-dir", default="",
                    help="optional directory to save a checkpoint at every train-calib eval for SWA/selection")
    ap.add_argument("--save-core-best", action="store_true",
                    help="save checkpoint to --out whenever standalone bit_core train-calib BPB improves")
    ap.add_argument("--train-new-branch-mlp-only", action="store_true",
                    help="freeze all params except the zero-impact expanded branch MLP slices")
    ap.add_argument("--branch-mlp-old-hidden", type=int, default=1792,
                    help="original SwiGLU hidden width before zero-impact MLP width expansion")
    ap.add_argument("--fusion-adam-only", action="store_true",
                    help="route fusion-head matrices to AdamW instead of Muon")
    ap.add_argument("--adam-only", action="store_true",
                    help="route all dense parameters to AdamW (disable Muon for this run)")
    ap.add_argument("--enable-frontier-modules", action="store_true",
                    help="activate delta memory, orthogonal mixers and MoE branches")
    ap.add_argument("--disable-frontier-modules", action="store_true",
                    help="bypass delta memory/orthogonal mixer/MoE branches (faster scaling path)")
    ap.add_argument("--enable-bayes-fusion", action="store_true",
                    help="activate learned Bayesian probability-space mixture head")
    ap.add_argument("--wsd-schedule", action="store_true",
                    help="use warmup-stable-decay LR schedule instead of cosine")
    ap.add_argument("--stable-frac", type=float, default=0.6)
    # Optional Stage-3 train-only neighbor-article adaptation
    ap.add_argument("--adapt-pool", default="")
    ap.add_argument("--adapt-steps", type=int, default=0)
    ap.add_argument("--adapt-lr", type=float, default=3e-5)
    ap.add_argument("--adapt-eval-every", type=int, default=25)
    a = ap.parse_args()

    torch.manual_seed(int(a.seed))
    np.random.seed(int(a.seed))
    torch.backends.cuda.matmul.allow_tf32 = True
    if bool(a.cudnn_benchmark):
        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise RuntimeError("GPU required for bit-first unified training")
    use_bf16 = (not bool(a.no_bf16)) and (not bool(a.fp16))
    amp_dtype = torch.float16 if bool(a.fp16) else torch.bfloat16
    amp_enabled = bool(use_bf16 or a.fp16)

    cfg = build_model_cfg(a)
    existing_meta = {}
    if a.resume:
        expand_R = int(a.expand_retrieval_channels) if a.expand_retrieval_channels > 0 else None
        frontier_override = (True if a.enable_frontier_modules
                             else (False if a.disable_frontier_modules else None))
        bayes_override = True if a.enable_bayes_fusion else None
        mask_vals = ([float(x) for x in str(a.retrieval_channel_mask).split(",") if x.strip()]
                     if str(a.retrieval_channel_mask).strip() else None)
        hash_override = False if a.disable_fusion_hash else None
        model, existing_meta = load_unified_checkpoint(
            a.resume, device=device, retrieval_channels_override=expand_R,
            enable_frontier=frontier_override,
            enable_bayes_fusion=bayes_override,
            retrieval_channel_mask_override=mask_vals,
            fusion_hash_enabled_override=hash_override,
            include_hash_memory_override=(
                False if a.omit_fusion_hash_memory else None),
            fusion_wide_hid_override=(int(a.fusion_wide_hid)
                                      if int(a.fusion_wide_hid) > 0 else None),
            fusion_temporal_dim_override=(int(a.fusion_temporal_dim)
                                          if int(a.fusion_temporal_dim) > 0 else None),
            fusion_temporal_layers_override=(int(a.fusion_temporal_layers)
                                             if int(a.fusion_temporal_dim) > 0 else None),
            fusion_temporal_dilations_override=(
                [int(x) for x in str(a.fusion_temporal_dilations).split(",") if x.strip()]
                if int(a.fusion_temporal_dim) > 0 else None),
            fusion_temporal_kernel_override=(int(a.fusion_temporal_kernel)
                                             if int(a.fusion_temporal_dim) > 0 else None),
            fusion_temporal_long_dilations_override=(
                [int(x) for x in str(a.fusion_temporal_long_dilations).split(",") if x.strip()]
                if int(a.fusion_temporal_dim) > 0 else None),
            fusion_temporal_long_layers_override=(
                int(a.fusion_temporal_long_layers)
                if int(a.fusion_temporal_dim) > 0 else None),
            fusion_temporal_wide_dim_override=(
                int(a.fusion_temporal_wide_dim)
                if int(a.fusion_temporal_wide_dim) > 0 else None),
            fusion_temporal_wide_layers_override=(
                int(a.fusion_temporal_wide_layers)
                if int(a.fusion_temporal_wide_dim) > 0 else None),
            fusion_temporal_wide_dilations_override=(
                [int(x) for x in str(a.fusion_temporal_wide_dilations).split(",") if x.strip()]
                if int(a.fusion_temporal_wide_dim) > 0 else None),
            fusion_temporal_wide_long_dilations_override=(
                [int(x) for x in str(a.fusion_temporal_wide_long_dilations).split(",") if x.strip()]
                if int(a.fusion_temporal_wide_dim) > 0 else None),
            fusion_temporal_wide_long_layers_override=(
                int(a.fusion_temporal_wide_long_layers)
                if int(a.fusion_temporal_wide_dim) > 0 else None),
            fusion_temporal_wide_kernel_override=(
                int(a.fusion_temporal_wide_kernel)
                if int(a.fusion_temporal_wide_dim) > 0 else None),
            fusion_temporal_ultra_dim_override=(
                int(a.fusion_temporal_ultra_dim)
                if int(a.fusion_temporal_ultra_dim) > 0 else None),
            fusion_temporal_ultra_layers_override=(
                int(a.fusion_temporal_ultra_layers)
                if int(a.fusion_temporal_ultra_dim) > 0 else None),
            fusion_temporal_ultra_dilations_override=(
                [int(x) for x in str(a.fusion_temporal_ultra_dilations).split(",") if x.strip()]
                if int(a.fusion_temporal_ultra_dim) > 0 else None),
            fusion_temporal_ultra_kernel_override=(
                int(a.fusion_temporal_ultra_kernel)
                if int(a.fusion_temporal_ultra_dim) > 0 else None),
            fusion_temporal_ultra_windows_override=(
                [int(x) for x in str(a.fusion_temporal_ultra_windows).split(",") if x.strip()]
                if int(a.fusion_temporal_ultra_dim) > 0 else None),
            core_long_mem_buckets_override=(
                int(a.core_long_mem_buckets)
                if int(a.core_long_mem_buckets) > 0 else None),
            core_long_mem_dim_override=(
                int(a.core_long_mem_dim)
                if int(a.core_long_mem_buckets) > 0 else None),
            core_long_mem_offsets_override=(
                [int(x) for x in str(a.core_long_mem_offsets).split(",") if x.strip()]
                if int(a.core_long_mem_buckets) > 0 else None),
            core_long_mem_views_override=(
                int(a.core_long_mem_views)
                if int(a.core_long_mem_buckets) > 0 else None),
            long_branch_dim_override=(
                int(a.long_branch_dim)
                if int(a.long_branch_dim) > 0 else None),
            long_branch_layers_override=(
                int(a.long_branch_layers)
                if int(a.long_branch_dim) > 0 else None),
            long_branch_heads_override=(
                int(a.long_branch_heads)
                if int(a.long_branch_dim) > 0 else None),
            long_branch_head_dim_override=(
                int(a.long_branch_head_dim)
                if int(a.long_branch_dim) > 0 else None),
            long_branch_mlp_hidden_override=(
                int(a.long_branch_mlp_hidden)
                if int(a.long_branch_dim) > 0 else None),
            long_branch_conv_kernel_override=(
                int(a.long_branch_conv_kernel)
                if int(a.long_branch_dim) > 0 else None),
            long_branch_chunk_override=(
                int(a.long_branch_chunk)
                if int(a.long_branch_dim) > 0 else None),
            long_branch_use_frontier_override=(
                (not bool(a.long_branch_no_frontier))
                if int(a.long_branch_dim) > 0 else None),
            long_branch_gate_init_override=(
                float(a.long_branch_gate_init)
                if int(a.long_branch_dim) > 0 else None),
            long_branch_mode_override=(
                str(a.long_branch_mode)
                if (int(a.long_branch_dim) > 0
                    and a.long_branch_mode is not None) else None),
            long_branch_head_hid_override=(
                int(a.long_branch_head_hid)
                if int(a.long_branch_dim) > 0 else None),
            long_branch_dropout_override=(
                float(a.long_branch_dropout)
                if float(a.long_branch_dropout) >= 0 else None))
        model = model.to(device)
        if a.expand_retrieval_channels > 0:
            print("EXPANDED_RETRIEVAL_CHANNELS", json.dumps({
                "to": int(model.fusion.n_retrieval_channels)}), flush=True)
        if a.reset_retrieval_fusion:
            Rm = int(model.fusion.n_retrieval_channels)
            with torch.no_grad():
                model.fusion.retr_linear.zero_()
                if model.fusion.scalar_proj.weight.shape[1] >= 2 + Rm:
                    model.fusion.scalar_proj.weight[:, 2:2 + Rm].zero_()
            print("RESET_RETRIEVAL_FUSION", flush=True)
    else:
        model = new_bitfirst_model_from_noise(cfg).to(device)
    if a.train_fusion_only:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("fusion."))
        print("TRAIN_FUSION_ONLY", json.dumps({
            "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}),
            flush=True)
    if a.train_backbone_only:
        for name, p in model.named_parameters():
            p.requires_grad_(not name.startswith("fusion."))
        print("TRAIN_BACKBONE_ONLY", json.dumps({
            "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}),
            flush=True)
    if a.train_memory_only:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("bit_core.long_mem"))
        print("TRAIN_MEMORY_ONLY", json.dumps({
            "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "names": [n for n, p in model.named_parameters() if p.requires_grad]}),
            flush=True)
    rich_masks = None
    rich_anchors = None
    if str(a.train_prefixes).strip():
        prefs = [x.strip() for x in str(a.train_prefixes).split(',') if x.strip()]
        for name, p in model.named_parameters():
            p.requires_grad_(any(name.startswith(pref) for pref in prefs))
        print("TRAIN_PREFIXES", json.dumps({
            "prefixes": prefs,
            "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "names": [n for n, p in model.named_parameters() if p.requires_grad]}), flush=True)
    if a.train_lora_only:
        for name, p in model.named_parameters():
            p.requires_grad_(("lora_A" in name) or ("lora_B" in name))
        print("TRAIN_LORA_ONLY", json.dumps({
            "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "names": [n for n, p in model.named_parameters() if p.requires_grad][:12]}), flush=True)
    if a.train_new_branch_mlp_only:
        old_h = int(a.branch_mlp_old_hidden)
        for p in model.parameters():
            p.requires_grad_(False)
        rich_masks = {}
        rich_anchors = {}
        for name, p in model.named_parameters():
            if (".mlp.w13.weight" in name and name.startswith("long_branch.blocks.")) or (
                    ".mlp.w2.weight" in name and name.startswith("long_branch.blocks.")):
                new_h = int(p.shape[0] // 2) if name.endswith(".w13.weight") else int(p.shape[1])
                if new_h <= old_h:
                    continue
                p.requires_grad_(True)
                m = torch.zeros_like(p, dtype=torch.bool)
                if name.endswith(".w13.weight"):
                    m[old_h:new_h] = True
                    m[new_h + old_h:2 * new_h] = True
                else:
                    m[:, old_h:new_h] = True
                rich_masks[p] = m
                rich_anchors[p] = p.detach().clone()
        print("TRAIN_NEW_BRANCH_MLP_ONLY", json.dumps({
            "old_hidden": old_h,
            "trainable_params": int(sum(int(m.sum().item()) for m in rich_masks.values())),
            "tensors": len(rich_masks)}), flush=True)
    if (a.train_long_branch_only or a.train_long_branch_lm_only
            or a.train_long_branch_residual):
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("long_branch."))
        print("TRAIN_LONG_BRANCH_ONLY", json.dumps({
            "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "lm_only": bool(a.train_long_branch_lm_only),
            "residual": bool(a.train_long_branch_residual)}), flush=True)
        if model.long_branch is None:
            raise RuntimeError("long-branch training requested without a long_branch")
        if ((a.train_long_branch_lm_only or a.train_long_branch_residual)
                and model.long_branch.mode != "logits"):
            raise RuntimeError("lm/residual fast paths require --long-branch-mode logits")
    if a.train_long_branch_fusion:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("long_branch.")
                             or name.startswith("fusion."))
        print("TRAIN_LONG_BRANCH_FUSION", json.dumps({
            "trainable": int(sum(p.numel() for p in model.parameters()
                                 if p.requires_grad)),
            "long_branch": int(sum(p.numel() for n, p in model.named_parameters()
                                   if n.startswith("long_branch."))),
            "fusion": int(sum(p.numel() for n, p in model.named_parameters()
                              if n.startswith("fusion.")))}), flush=True)
        if model.long_branch is None:
            raise RuntimeError("long-branch fusion training requires a long_branch")
    if a.train_core_lm_only:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("bit_core."))
        print("TRAIN_CORE_LM_ONLY", json.dumps({
            "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "core": int(sum(p.numel() for n, p in model.named_parameters()
                             if n.startswith("bit_core.")))}), flush=True)
    if a.train_deep_fusion_head_only:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("fusion.deep_"))
        print("TRAIN_DEEP_FUSION_HEAD_ONLY", json.dumps({
            "trainable": int(sum(p.numel() for p in model.parameters()
                                 if p.requires_grad)),
            "names": [n for n, p in model.named_parameters()
                      if p.requires_grad]}), flush=True)
    if a.train_rich_head_only:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("fusion.rich_"))
        print("TRAIN_RICH_HEAD_ONLY", json.dumps({
            "trainable": int(sum(p.numel() for p in model.parameters()
                                 if p.requires_grad)),
            "names": [n for n, p in model.named_parameters()
                      if p.requires_grad]}), flush=True)
    if a.train_rich_access_only:
        r_new = int(model.fusion.n_retrieval_channels)
        name_masks = build_rich_access_masks(
            model, int(a.rich_base_channels), r_new)
        for name, p in model.named_parameters():
            p.requires_grad_(name in name_masks)
        rich_masks = {}
        rich_anchors = {}
        for name, p in model.named_parameters():
            if name in name_masks:
                rich_masks[p] = name_masks[name]
                rich_anchors[p] = p.detach().clone()
        print("TRAIN_RICH_ACCESS_ONLY", json.dumps({
            "r_old": int(a.rich_base_channels), "r_new": r_new,
            "trainable_entries": int(sum(int(m.sum().item())
                                         for m in rich_masks.values())),
            "param_names": [n for n in name_masks]}), flush=True)
    anchor_model = None
    anchor_l2_params = []
    if float(a.anchor_distill_weight) > 0.0 or float(a.anchor_l2_weight) > 0.0:
        import copy
        if float(a.anchor_distill_weight) > 0.0:
            anchor_model = copy.deepcopy(model)
            anchor_model.to(device)
            anchor_model.eval()
            for _p in anchor_model.parameters():
                _p.requires_grad_(False)
            print("ANCHOR_TEACHER_READY", json.dumps({
                "weight": float(a.anchor_distill_weight)}), flush=True)
        if float(a.anchor_l2_weight) > 0.0:
            anchor_l2_params = [(name, p.detach().clone())
                                for name, p in model.named_parameters() if p.requires_grad]
            print("ANCHOR_L2_READY", json.dumps({
                "weight": float(a.anchor_l2_weight),
                "tensors": len(anchor_l2_params),
                "params": int(sum(t.numel() for _, t in anchor_l2_params))}), flush=True)
    n_params = param_count(model)
    breakdown = param_breakdown(model)
    print("MODEL", json.dumps({"config": model.config, "params": n_params,
                               "param_breakdown": breakdown,
                               "checkpoint_format": CHECKPOINT_FORMAT,
                               "resume": str(a.resume or "")}), flush=True)

    decay, no_decay, sparse_params, clip_params, muon_params = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "hash_mem.table.weight" in name or "long_mem.table.weight" in name:
            sparse_params.append(p)
            continue
        clip_params.append(p)
        if (p.ndim == 2 and min(p.shape) >= 16 and max(p.shape) >= 64
                and not any(tok in name for tok in ("bit_head", "head.", "out_w"))
                and not name.endswith("bit_encoder.0.weight")
                and not bool(a.adam_only)
                and not (a.fusion_adam_only and name.startswith("fusion."))):
            muon_params.append(p)
        else:
            (decay if p.ndim >= 2 else no_decay).append(p)
    muon_ratio = float(a.muon_lr) / max(float(a.lr), 1e-12)
    opt = UnifiedOptimizer(
        [{"params": decay, "weight_decay": float(a.weight_decay)},
         {"params": no_decay, "weight_decay": 0.0}],
        sparse_params, lr=float(a.stage1_lr), betas=(0.9, 0.95), eps=1e-8,
        sparse_lr_mult=float(a.sparse_lr_mult),
        muon_params=muon_params, muon_lr_mult=muon_ratio,
        muon_momentum=float(a.muon_momentum),
        muon_ns_steps=int(a.muon_ns_steps),
        weight_decay=float(a.weight_decay),
        fused_adam=bool(a.fused_adam),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=bool(a.fp16))
    base_lr = float(a.stage1_lr)
    train_model = model
    if not a.no_compile:
        train_model = torch.compile(model, mode=str(a.compile_mode))

    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    calib = np.stack([
        np.asarray(raw[a.cal_lo + j * a.calib_seg_bytes:
                       a.cal_lo + (j + 1) * a.calib_seg_bytes], dtype=np.uint8).copy()
        for j in range(4)
    ])
    corpus = CorpusBitsSampler(a.wiki_train, a.seq, a.cal_lo, a.cal_hi,
                               a.holdout_bytes, a.seed)
    extra_corpus = None
    if str(a.extra_train_corpus).strip():
        extra_corpus = ExtraCorpusSampler(a.extra_train_corpus, a.seq, a.seed)
        print("EXTRA_TRAIN_CORPUS", json.dumps({
            "path": str(a.extra_train_corpus), "bytes": int(extra_corpus.length),
            "frac": float(a.extra_train_frac), "seq": int(a.seq)}), flush=True)
    replay_corpus = None
    if str(a.replay_corpus).strip() and float(a.replay_frac) > 0.0:
        replay_corpus = ExtraCorpusSampler(a.replay_corpus, a.seq, int(a.seed) + 777)
        print("REPLAY_CORPUS", json.dumps({
            "path": str(a.replay_corpus), "bytes": int(replay_corpus.length),
            "frac": float(a.replay_frac), "seq": int(a.seq)}), flush=True)
    if float(a.replay_frac) > 0.0:
        _p_ex = (float(a.extra_train_frac) if extra_corpus is not None else 0.0)
        if _p_ex + float(a.replay_frac) > 1.0001:
            raise ValueError("extra_train_frac + replay_frac must be <= 1.0")
    extra_val_bytes = None
    if str(a.extra_val_file).strip():
        _ev_raw = np.memmap(a.extra_val_file, mode="r", dtype=np.uint8)
        _ev_off = int(a.extra_val_offset)
        if len(_ev_raw) < _ev_off + 8192:
            raise ValueError("extra-val-file too short for 8192-byte span")
        extra_val_bytes = np.stack([
            np.asarray(_ev_raw[_ev_off + j * 2048:_ev_off + (j + 1) * 2048],
                       dtype=np.uint8).copy() for j in range(4)
        ])
        print("EXTRA_VAL", json.dumps({
            "path": str(a.extra_val_file), "offset": _ev_off}), flush=True)
    frozen_teacher_logits = None
    if str(a.frozen_teacher_logits).strip():
        _ft = np.load(a.frozen_teacher_logits).astype(np.float32)
        frozen_teacher_logits = torch.from_numpy(_ft).to(device)
        print("FROZEN_TEACHER_LOGITS", json.dumps({
            "path": str(a.frozen_teacher_logits), "shape": list(_ft.shape)}), flush=True)
    extra_val_feats = None
    if extra_val_bytes is not None and str(a.extra_val_feats).strip():
        extra_val_feats = torch.from_numpy(
            np.load(a.extra_val_feats).astype(np.float32)).to(device)
        print("EXTRA_VAL_FEATS", json.dumps({
            "path": str(a.extra_val_feats),
            "shape": list(extra_val_feats.shape)}), flush=True)

    rng_extra_mix = np.random.default_rng(int(a.seed) + 424242)
    def sample_raw_rows(n: int) -> np.ndarray:
        n = int(n)
        if extra_corpus is None and replay_corpus is None:
            return corpus.sample_rows(n)
        p_ex = max(0.0, min(1.0, float(a.extra_train_frac))) if extra_corpus is not None else 0.0
        p_rp = max(0.0, min(1.0, float(a.replay_frac))) if replay_corpus is not None else 0.0
        if p_ex + p_rp > 1.0:
            total = p_ex + p_rp
            p_ex /= total; p_rp /= total
        p_wk = max(0.0, 1.0 - p_ex - p_rp)
        probs = [p_ex, p_rp, p_wk]
        if p_rp <= 0.0:
            # preserve legacy stochastic rounding path
            frac = p_ex
            if frac <= 0.0:
                return corpus.sample_rows(n)
            if frac >= 1.0:
                return extra_corpus.sample_rows(n)
            exp_ex = n * frac
            n_ex = int(np.floor(exp_ex))
            if rng_extra_mix.random() < (exp_ex - n_ex):
                n_ex += 1
            if n_ex >= n:
                return extra_corpus.sample_rows(n)
            if n_ex <= 0:
                return corpus.sample_rows(n)
            return np.concatenate([extra_corpus.sample_rows(n_ex),
                                   corpus.sample_rows(n - n_ex)], axis=0)
        picks = rng_extra_mix.choice(3, size=n, p=probs)
        parts = []
        for idx, src in enumerate((extra_corpus, replay_corpus, corpus)):
            if src is None:
                continue
            cnt = int((picks == idx).sum())
            if cnt > 0:
                parts.append(src.sample_rows(cnt))
        return np.concatenate(parts, axis=0)
    # Frontier retrieval cache: large multi-channel precomputed training pool.
    pool_bytes = pool_feats_cpu = None
    if a.retrieval_pool_frac > 0 and a.retrieval_pool:
        pool_bytes, pool_feats_cpu = load_retrieval_pool(a)
    if pool_bytes is not None:
        print("RETRIEVAL_POOL", json.dumps({
            "rows": int(pool_bytes.shape[0]),
            "mb": round(float(pool_bytes.nbytes) / 1e6, 2),
            "seq": int(a.seq),
            "channels": int(pool_feats_cpu.shape[-2]),
            "frac": float(a.retrieval_pool_frac)}), flush=True)
    R = int(pool_feats_cpu.shape[-2]) if pool_feats_cpu is not None else int(a.retrieval_channels)
    calib_retr = (load_calib_retrieval(a, calib, R)
                  if (a.retrieval_pool_frac > 0
                      or a.train_long_branch_core_only
                      or a.train_long_branch_lm_only
                      or a.train_long_branch_residual
                      or a.train_core_lm_only) else None)
    if calib_retr is not None:
        print("CALIB_RETRIEVAL", tuple(calib_retr.shape), flush=True)

    out_path = Path(a.out)
    # Resumed runs compare against the *actual* reloaded checkpoint score in
    # true bits/byte.  Legacy checkpoint metadata stored nats/byte and is
    # therefore not a safe promotion threshold.
    resume_baseline = None
    if a.resume:
        ev0 = evaluate_train_calib_bpb(
            model, calib, device=device, retr_logits=calib_retr,
            return_breakdown=True)
        resume_baseline = dict(ev0)
        print("RESUME_BASELINE", json.dumps({
            "train_calib_bpb": ev0["bpb"], "core_bpb": ev0.get("core_bpb"),
            "segments": ev0["segments"]}), flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    global_step = int(existing_meta.get("step", 0)) if a.resume else 0
    stage1_hist = dict(existing_meta.get("stage1") or {
        "steps": 0, "bit_acc": None, "exact_acc": None,
        "threshold_bit_acc": a.stage1_bit_acc,
        "threshold_exact_acc": a.stage1_exact_acc,
        "source": "random noise bytes under x_{t+1}=bit_reverse(x_t)",
    })
    best_bpb = float("inf")
    best_segments = None
    best_step = -1
    best_stage2_step = -1
    run_best_bpb = float("inf")
    run_best_true_bpb = float("inf")
    run_best_segments = None
    run_best_step = -1
    branch_best_bpb = float("inf")
    core_best_bpb = float("inf")
    if a.resume:
        best_bpb = float(existing_meta.get("train_calib_bpb", float("inf")))
        best_segments = existing_meta.get("train_calib_segments")
        if existing_meta.get("eval_units") != "bits_per_byte":
            # Legacy meta stored conditional-bit nats/byte; convert to true bits/byte.
            best_bpb = best_bpb / LN2
            if best_segments is not None:
                best_segments = [float(x) / LN2 for x in best_segments]
        best_step = int(existing_meta.get("best_step", existing_meta.get("step", -1)))
        best_stage2_step = int(existing_meta.get("stage2_step", -1))
    if resume_baseline is not None:
        # Authoritative threshold: only save a checkpoint that strictly beats
        # the reloaded starting weights in true bits/byte.
        best_bpb = float(resume_baseline["bpb"])
        best_segments = [float(x) for x in resume_baseline["segments"]]
        if best_step < 0:
            best_step = global_step
    retr_channel_names = [x.strip() for x in str(a.retrieval_channel_names).split(",") if x.strip()]
    if not retr_channel_names:
        retr_channel_names = ([f"char_context_alpha{x}" for x in _ctx_alphas(a)]
                              + [f"word_bigram_beta{a.retrieval_wb_beta}"])
    if len(retr_channel_names) < R:
        retr_channel_names += [f"retrieval_channel_{i}" for i in
                               range(len(retr_channel_names), R)]
    retr_channel_names = retr_channel_names[:R]
    meta_common = {
        "single_weight_set": True,
        "symbiotic_joint_weights": True,
        "canonical_present": False,
        "external_backbones_present": False,
        "external_pretrained_weights_present": False,
        "vendored_third_party_architecture_present": False,
        "transformers_dependency": False,
        "transformer_present": False,
        "notokenlm_present": True,
        "notokenlm_fresh_implementation": True,
        "bit_core_sparse_hash_memory": dict(
            buckets=int(a.core_hash_buckets), dim=int(a.core_hash_dim)),
        "notokenlm_sparse_hash_memory": dict(
            buckets=int(a.nt_hash_buckets), dim=int(a.nt_hash_dim)),
        "bytelm_present": True,
        "bytelm_fresh_implementation": True,
        "bytelm_sparse_hash_memory": dict(
            buckets=int(a.bt_hash_buckets), dim=int(a.bt_hash_dim)),
        "fusion_sparse_hash_memory": dict(
            buckets=int(a.fusion_hash_buckets), dim=int(a.fusion_hash_dim)),
        "target_param_scale": 300_000_000,
        "word_char_retrieval_present": bool(pool_feats_cpu is not None or calib_retr is not None),
        "retrieval_nonparametric_frozen": True,
        "retrieval_pool_mb": round(float(pool_bytes.nbytes) / 1e6, 2) if pool_bytes is not None else 0.0,
        "orthogonality": {"orthogonal_projection_init": True,
                           "ortho_weight": float(a.ortho_weight)},
        "muon": {"enabled": bool(len(muon_params) > 0), "lr": float(a.muon_lr),
                 "momentum": float(a.muon_momentum),
                 "ns_steps": int(a.muon_ns_steps),
                 "n_params_2d_hidden": int(sum(p.numel() for p in muon_params))},
        "bayes_probability_fusion": bool(getattr(model.fusion, "use_bayes_fusion", False)),
        "frontier_modules_active": bool(any(getattr(b, "use_frontier", False)
                                           for b in model.bit_core.blocks)),
        "optimizer": ("Muon (dense 2D hidden matrices) + AdamW + SparseAdam"
                      if muon_params else "AdamW + SparseAdam"),
        "corpus_ingestion": "raw bytes -> MSB-first 8-bit stream via bytes_to_bits_torch",
        "loss": "one unified conditional-bit BPB objective + orthogonality decorrelation regularizer; all components jointly trained",
        "train_calib_eval": "contiguous 4x2048 train-calib bytes; byte0 uniform 8-bit prior; bit-first causal",
        "eval_units": "bits_per_byte",
        "seed": int(existing_meta.get("seed", a.seed)),
        "params": int(n_params),
        "param_breakdown": dict(breakdown),
        "model_config": dict(model.config),
        "train_corpus": str(a.wiki_train),
        "cal_span": [int(a.cal_lo), int(a.cal_hi)],
        "holdout_bytes": int(a.holdout_bytes),
        "retrieval_config": {
            "channels": retr_channel_names,
            "n_channels": int(R),
            "orders": a.retrieval_orders,
            "ctx_alphas": _ctx_alphas(a),
            "word_bigram_beta": float(a.retrieval_wb_beta),
            "pool_fraction": float(a.retrieval_pool_frac),
            "pool_rows": int(pool_bytes.shape[0]) if pool_bytes is not None else 0,
            "pool_mb": round(float(pool_bytes.nbytes) / 1e6, 2) if pool_bytes is not None else 0.0,
            "pool_path": str(a.retrieval_pool),
            "calib_cache": str(a.retrieval_calib_cache),
        },
    }

    # Stage 1: from-noise mirroring
    if not a.resume:
        ema_bit = ema_exact = 0.0
        bit_acc = exact_acc = 0.0
        stage1_done = False
        noise_rng = np.random.default_rng(int(a.seed) + 101)
        for s1_step in range(int(a.stage1_max_steps)):
            warm = min(20, max(1, int(a.stage1_max_steps)))
            lr = base_lr * float(min(1.0, (s1_step + 1) / warm))
            for g in opt.param_groups:
                g["lr"] = lr * float(g.get("lr_mult", 1.0))
            inp, tgt = make_noise_mirror_batch(a.batch, a.seq, noise_rng, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype,
                                    enabled=amp_enabled):
                logits, aux = train_model.forward_components(inp, tgt, return_aux=True)
            bce = F.binary_cross_entropy_with_logits(logits.float(), tgt)
            core_bce = F.binary_cross_entropy_with_logits(
                aux["core_logits"].float(), tgt)
            loss = (bce + float(a.aux_core_weight) * core_bce
                    + float(a.ortho_weight) * aux["ortho_loss"])
            scaler.scale(loss).backward()
            if scaler.is_enabled():
                scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(clip_params, float(a.grad_clip))
            scaler.step(opt)
            scaler.update()
            global_step += 1
            with torch.no_grad():
                pred = (logits.detach() > 0).float()
                bit_acc = float((pred == tgt).float().mean().item())
                exact_acc = float((pred == tgt).all(dim=-1).float().mean().item())
                if s1_step == 0:
                    ema_bit, ema_exact = bit_acc, exact_acc
                else:
                    ema_bit = 0.8 * ema_bit + 0.2 * bit_acc
                    ema_exact = 0.8 * ema_exact + 0.2 * exact_acc
            if s1_step % int(a.log_every) == 0 or bit_acc >= a.stage1_bit_acc:
                print("S1", json.dumps({
                    "step": s1_step + 1,
                    "loss_bpb": round(float(bce.item()) / LN2 * 8.0, 5),
                    "ortho_loss": round(float(aux["ortho_loss"].item()), 5),
                    "bit_acc": round(bit_acc, 5), "exact_acc": round(exact_acc, 5),
                    "ema_bit": round(ema_bit, 5), "ema_exact": round(ema_exact, 5),
                    "lr": lr, "grad_norm": round(float(gn), 4),
                }), flush=True)
            if ((s1_step + 1) % int(a.stage1_check_every) == 0
                    and bit_acc >= a.stage1_bit_acc
                    and exact_acc >= a.stage1_exact_acc):
                stage1_done = True
                stage1_hist.update({"steps": s1_step + 1, "bit_acc": bit_acc,
                                    "exact_acc": exact_acc, "ema_bit": ema_bit,
                                    "ema_exact": ema_exact})
                break
        if not stage1_done:
            stage1_hist.update({"steps": int(a.stage1_max_steps), "bit_acc": bit_acc,
                                "exact_acc": exact_acc, "ema_bit": ema_bit,
                                "ema_exact": ema_exact, "hit_threshold": False})
            print("S1_MAX_NO_THRESHOLD", json.dumps(stage1_hist), flush=True)
        else:
            stage1_hist.update({"hit_threshold": True})
            print("STAGE1_MIRRORING_ACHIEVED", json.dumps(stage1_hist), flush=True)
    else:
        print("RESUME_CORPUS_BITS", json.dumps({"path": a.resume, "step": global_step,
                                                "best_train_calib_bpb": best_bpb}), flush=True)
    cached_base_logits = None
    if a.train_long_branch_residual and a.cache_residual_base_logits:
        if pool_bytes is None or pool_feats_cpu is None:
            raise RuntimeError("--cache-residual-base-logits requires retrieval pool")
        n_pool_rows = int(pool_bytes.shape[0])
        print("CACHE_BASE_LOGITS_START", json.dumps({
            "rows": n_pool_rows, "batch": int(a.batch)}), flush=True)
        t_cache = time.monotonic()
        cached_base_logits = torch.empty(
            (n_pool_rows, int(a.seq), 8), dtype=torch.float32, device=device)
        model.eval()
        cache_bs = int(a.batch)
        with torch.no_grad():
            for lo in range(0, n_pool_rows, cache_bs):
                hi = min(n_pool_rows, lo + cache_bs)
                nb = hi - lo
                raw_c = torch.from_numpy(
                    np.ascontiguousarray(pool_bytes[lo:hi])).to(device)
                b_c = bytes_to_bits_torch(raw_c)
                inp_c = b_c[:, :-1].contiguous()
                tgt_c = b_c[:, 1:].contiguous()
                retr_c = torch.from_numpy(
                    np.ascontiguousarray(
                        pool_feats_cpu[lo:hi, 1:int(a.seq) + 1])).to(device)
                mask_c = torch.ones((nb, int(a.seq)), device=device,
                                    dtype=torch.float32)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype,
                                        enabled=amp_enabled):
                    base_c = model.forward_base_components(
                        inp_c, tgt_c, retr_logits=retr_c, retr_mask=mask_c)
                cached_base_logits[lo:hi] = base_c.float()
                if (lo // max(1, cache_bs)) % 20 == 0:
                    print("CACHE_BASE_LOGITS", json.dumps({
                        "done": hi, "total": n_pool_rows,
                        "sec": round(time.monotonic() - t_cache, 1)}), flush=True)
        print("CACHE_BASE_LOGITS_DONE", json.dumps({
            "rows": n_pool_rows, "mb": round(
                cached_base_logits.numel() * 4 / 1e6, 1),
            "sec": round(time.monotonic() - t_cache, 2)}), flush=True)
        pool_feats_cpu = None
        gc.collect()
        torch.cuda.empty_cache()
    print("STAGE2_CORPUS_BITS_START", flush=True)

    # Stage 2: normal corpus bits with cached causal retrieval channels
    t_stage2 = time.monotonic()
    rng_pool = np.random.default_rng(int(a.seed) + 303)
    nonfinite_skips = 0
    for s2_step in range(int(a.steps)):
        lr = set_corpus_lr(opt, s2_step, int(a.steps), float(a.lr),
                           float(a.min_lr), int(a.warmup),
                           wsd=bool(a.wsd_schedule),
                           stable_frac=float(a.stable_frac))
        opt.zero_grad(set_to_none=True)
        accum = max(1, int(a.grad_accum))
        accum_bce = 0.0; accum_core = 0.0; accum_ortho = 0.0
        step_nonfinite = False
        kind = "normal"
        for micro in range(accum):
            do_branch_lm = bool(a.train_long_branch_lm_only)
            do_core_lm = bool(a.train_core_lm_only)
            do_branch_res = bool(a.train_long_branch_residual)
            do_raw_aux = (do_branch_res and int(a.residual_raw_every) > 0
                          and (s2_step + 1) % int(a.residual_raw_every) == 0)
            kind = "normal"
            if do_core_lm:
                rows = sample_raw_rows(a.batch)
                raw_batch = torch.from_numpy(rows).to(device)
                bits = bytes_to_bits_torch(raw_batch)
                inp = bits[:, :-1].contiguous()
                tgt = bits[:, 1:].contiguous()
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype,
                                        enabled=amp_enabled):
                    core_logits = model.bit_core.forward_bits(inp, tgt)
                    loss = F.binary_cross_entropy_with_logits(
                        core_logits.float(), tgt)
                bce = loss
                core_bce = loss
                ortho_val = 0.0
                kind = "core_lm"
            elif do_branch_lm or do_raw_aux:
                rows = sample_raw_rows(a.batch)
                raw_batch = torch.from_numpy(rows).to(device)
                bits = bytes_to_bits_torch(raw_batch)
                inp = bits[:, :-1].contiguous()
                tgt = bits[:, 1:].contiguous()
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype,
                                        enabled=amp_enabled):
                    branch_logits = model.long_branch.forward_logits(inp, tgt)
                    loss = F.binary_cross_entropy_with_logits(
                        branch_logits.float(), tgt)
                    if do_raw_aux:
                        loss = loss * float(a.residual_raw_weight)
                bce = loss
                core_bce = loss
                ortho_val = 0.0
                kind = "raw_aux" if do_raw_aux else "branch_lm"
            elif do_branch_res:
                if cached_base_logits is not None:
                    idx = rng_pool.integers(0, pool_bytes.shape[0], size=a.batch)
                    rows = np.ascontiguousarray(pool_bytes[idx])
                    raw_batch = torch.from_numpy(rows).to(device)
                    bits = bytes_to_bits_torch(raw_batch)
                    inp = bits[:, :-1].contiguous()
                    tgt = bits[:, 1:].contiguous()
                    idx_t = torch.from_numpy(idx).to(device)
                    base_logits = cached_base_logits[idx_t]
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype,
                                            enabled=amp_enabled):
                        branch_logits = model.long_branch(inp, tgt)
                        logits = base_logits + branch_logits.float()
                        loss = F.binary_cross_entropy_with_logits(
                            logits.float(), tgt)
                    bce = loss
                    core_bce = loss
                    ortho_val = 0.0
                    kind = "residual_cached"
                else:
                    if pool_bytes is None or pool_feats_cpu is None:
                        raise RuntimeError("residual training requires retrieval pool")
                    idx = rng_pool.integers(0, pool_bytes.shape[0], size=a.batch)
                    rows = np.ascontiguousarray(pool_bytes[idx])
                    raw_batch = torch.from_numpy(rows).to(device)
                    bits = bytes_to_bits_torch(raw_batch)
                    inp = bits[:, :-1].contiguous()
                    tgt = bits[:, 1:].contiguous()
                    retr_batch = torch.from_numpy(np.ascontiguousarray(
                        pool_feats_cpu[idx, 1:a.seq + 1])).to(device)
                    retr_mask = torch.ones(
                        (a.batch, a.seq), device=device, dtype=torch.float32)
                    was_training = model.training
                    model.eval()
                    with torch.no_grad(), torch.amp.autocast(
                            device_type="cuda", dtype=amp_dtype,
                            enabled=amp_enabled):
                        base_logits = model.forward_base_components(
                            inp, tgt, retr_logits=retr_batch, retr_mask=retr_mask)
                    model.train(was_training)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype,
                                            enabled=amp_enabled):
                        branch_logits = model.long_branch(inp, tgt)
                        logits = base_logits.float() + branch_logits.float()
                        loss = F.binary_cross_entropy_with_logits(
                            logits.float(), tgt)
                    bce = loss
                    core_bce = loss
                    ortho_val = 0.0
                    kind = "residual_online"
            elif do_branch_lm:
                raise RuntimeError("unreachable")
            else:
                retr_batch = None
                retr_mask = None
                retr_batch_clean = None
                frozen_teacher_targets = None
                if pool_feats_cpu is not None and a.retrieval_pool_frac > 0:
                    n_pool = max(1, int(round(a.batch * float(a.retrieval_pool_frac))))
                    n_pool = min(n_pool, a.batch)
                    n_local = a.batch - n_pool
                    idx = rng_pool.integers(0, pool_bytes.shape[0], size=n_pool)
                    if frozen_teacher_logits is not None and n_pool == a.batch:
                        frozen_teacher_targets = frozen_teacher_logits[
                            torch.from_numpy(idx).to(device)]
                    pool_rows = np.ascontiguousarray(pool_bytes[idx])
                    if n_local > 0:
                        local_rows = sample_raw_rows(n_local)
                        rows = np.concatenate([pool_rows, local_rows], axis=0)
                    else:
                        rows = np.ascontiguousarray(pool_rows)
                    retr_batch = torch.zeros((a.batch, a.seq, R, 8), device=device,
                                             dtype=torch.float32)
                    retr_feats = torch.from_numpy(
                        np.ascontiguousarray(pool_feats_cpu[idx, 1:a.seq + 1])).to(device)
                    retr_batch[:n_pool] = retr_feats
                    retr_mask = torch.zeros((a.batch, a.seq), device=device, dtype=torch.float32)
                    retr_mask[:n_pool] = 1.0
                    drop_p = float(a.retrieval_channel_dropout)
                    if drop_p > 0.0:
                        retr_batch_clean = retr_batch
                        keep = (torch.rand((a.batch, 1, R, 1), device=device)
                                >= drop_p).to(retr_batch.dtype)
                        retr_batch = retr_batch * keep
                else:
                    rows = sample_raw_rows(a.batch)
                    if R > 0:
                        # Match the zero-retrieval local-row path used by the
                        # mixed pool batches (masked-out zero features).
                        retr_batch = torch.zeros((a.batch, a.seq, R, 8), device=device,
                                                 dtype=torch.float32)
                        retr_mask = torch.zeros((a.batch, a.seq), device=device, dtype=torch.float32)
                if retr_batch_clean is None or (pool_feats_cpu is not None and a.retrieval_pool_frac > 0 and float(a.retrieval_channel_dropout) <= 0.0):
                    retr_batch_clean = retr_batch
                raw_batch = torch.from_numpy(rows).to(device)
                bits = bytes_to_bits_torch(raw_batch)
                inp = bits[:, :-1].contiguous()
                tgt = bits[:, 1:].contiguous()
                if a.train_long_branch_core_only:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype,
                                            enabled=amp_enabled):
                        h_core, core_logits = model.bit_core.forward_hidden_bits(inp, tgt)
                        if model.long_branch is not None:
                            h_res = model.long_branch.encode_bits(inp)
                            if model.training:
                                h_res = F.dropout(h_res, p=0.1)
                            h_core = h_core + h_res
                            core_logits = model.bit_core.bit_head(h_core, tgt)
                        loss = F.binary_cross_entropy_with_logits(core_logits.float(), tgt)
                    bce = loss
                    core_bce = loss
                    ortho_val = 0.0
                    kind = "core_only"
                else:
                    self_distill_val = 0.0
                    if float(a.self_distill_weight) > 0.0:
                        if frozen_teacher_targets is not None:
                            t_prob = torch.sigmoid(frozen_teacher_targets.float())
                        else:
                            was_training_t = train_model.training
                            train_model.eval()
                            with torch.no_grad(), torch.amp.autocast(
                                    device_type="cuda", dtype=amp_dtype,
                                    enabled=amp_enabled):
                                t_logits = train_model.forward_components(
                                    inp, tgt, retr_logits=retr_batch_clean,
                                    retr_mask=retr_mask, return_aux=False)
                                t_prob = torch.sigmoid(t_logits.float())
                            train_model.train(was_training_t)
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype,
                                            enabled=amp_enabled):
                        logits, aux = train_model.forward_components(
                            inp, tgt, retr_logits=retr_batch, retr_mask=retr_mask,
                            return_aux=True)
                    bce = F.binary_cross_entropy_with_logits(logits.float(), tgt)
                    core_bce = F.binary_cross_entropy_with_logits(
                        aux["core_logits"].float(), tgt)
                    loss = (float(a.label_weight) * bce
                            + float(a.aux_core_weight) * core_bce
                            + float(a.ortho_weight) * aux["ortho_loss"])
                    if float(a.self_distill_weight) > 0.0:
                        distill = F.binary_cross_entropy_with_logits(
                            logits.float(), t_prob)
                        loss = loss + float(a.self_distill_weight) * distill
                        self_distill_val = float(distill.item())
                    if anchor_model is not None:
                        with torch.no_grad(), torch.amp.autocast(
                                device_type="cuda", dtype=amp_dtype,
                                enabled=amp_enabled):
                            a_logits = anchor_model.forward_components(
                                inp, tgt, retr_logits=retr_batch_clean,
                                retr_mask=retr_mask, return_aux=False)
                            a_prob = torch.sigmoid(a_logits.float())
                        ad = F.binary_cross_entropy_with_logits(
                            logits.float(), a_prob)
                        loss = loss + float(a.anchor_distill_weight) * ad
                    if anchor_l2_params:
                        _l2 = logits.new_zeros(())
                        _amap = {n: p for n, p in model.named_parameters() if p.requires_grad}
                        for _n, _a in anchor_l2_params:
                            _p = _amap.get(_n)
                            if _p is not None:
                                _l2 = _l2 + ((_p.float() - _a.float()) ** 2).sum()
                        loss = loss + float(a.anchor_l2_weight) * _l2
                    ortho_val = float(aux["ortho_loss"].item())
            if not torch.isfinite(loss):
                step_nonfinite = True
            else:
                scaler.scale(loss / accum).backward()
                accum_bce += float(bce.item())
                accum_core += float(core_bce.item())
                accum_ortho += float(ortho_val)
        if step_nonfinite:
            opt.zero_grad(set_to_none=True)
            try: del loss
            except Exception: pass
            try: del logits
            except Exception: pass
            try: del aux
            except Exception: pass
            try: del bce
            except Exception: pass
            try: del core_bce
            except Exception: pass
            try: del t_prob
            except Exception: pass
            try: del frozen_teacher_targets
            except Exception: pass
            torch.cuda.empty_cache()
            global_step += 1
            if nonfinite_skips < 5 or nonfinite_skips % 100 == 0:
                print("SKIP_NONFINITE_LOSS", json.dumps({
                    "stage2_step": s2_step + 1, "global_step": global_step}), flush=True)
            nonfinite_skips += 1
            continue
        bce = torch.tensor(accum_bce / accum)
        core_bce = torch.tensor(accum_core / accum)
        ortho_val = accum_ortho / accum
        if rich_masks:
            for p, m in rich_masks.items():
                if p.grad is not None:
                    p.grad.mul_(m)
        if scaler.is_enabled():
            scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(clip_params, float(a.grad_clip))
        if not torch.isfinite(gn):
            if scaler.is_enabled():
                # Consume the recorded inf/nan check and skip the optimizer step.
                scaler.step(opt)
                scaler.update()
            opt.zero_grad(set_to_none=True)
            try: del loss
            except Exception: pass
            try: del logits
            except Exception: pass
            try: del aux
            except Exception: pass
            try: del bce
            except Exception: pass
            try: del core_bce
            except Exception: pass
            try: del t_prob
            except Exception: pass
            try: del frozen_teacher_targets
            except Exception: pass
            torch.cuda.empty_cache()
            global_step += 1
            if nonfinite_skips < 5 or nonfinite_skips % 100 == 0:
                print("SKIP_NONFINITE_GRAD", json.dumps({
                    "stage2_step": s2_step + 1, "global_step": global_step,
                    "grad_norm": str(gn)}), flush=True)
            nonfinite_skips += 1
            continue
        scaler.step(opt)
        scaler.update()
        if rich_masks:
            with torch.no_grad():
                for p, m in rich_masks.items():
                    p.data[~m] = rich_anchors[p][~m]
        global_step += 1

        do_eval = ((s2_step + 1) % int(a.eval_every) == 0)
        if do_eval:
            calib_logits = calib_retr if (calib_retr is not None) else None
            evd = evaluate_train_calib_bpb(
                model, calib, device=device, retr_logits=calib_logits,
                return_breakdown=True)
            ev_bpb = evd["bpb"]
            ev_seg = evd["segments"]
            true_bpb = None
            true_seg = None
            _res_ep = (existing_meta.get("eval_postprocess") or {}) if isinstance(existing_meta, dict) else {}
            if _res_ep.get("online_residual", False):
                _true_bpb, _true_seg = evaluate_train_calib_bpb(
                    model, calib, device=device, retr_logits=calib_logits,
                    online_bayes=bool(_res_ep.get("online_bayes", False)),
                    bayes_prior_full=float(_res_ep.get("bayes_prior_full", 10.0)),
                    bayes_alpha=float(_res_ep.get("bayes_alpha", 0.25)),
                    bayes_gamma=float(_res_ep.get("bayes_gamma", 0.999)),
                    online_residual=True,
                    online_residual_lr=float(_res_ep.get("online_residual_lr", 0.02)),
                    online_residual_buckets=int(_res_ep.get("online_residual_buckets", 5)),
                    online_residual_extra_channels=_res_ep.get("online_residual_extra_channels"),
                    online_residual_rich_ppm=bool(_res_ep.get("online_residual_rich_ppm", False)),
                    online_residual_base_lr_mult=float(_res_ep.get("online_residual_base_lr_mult", 1.0)),
                    online_residual_bias_lr_mult=float(_res_ep.get("online_residual_bias_lr_mult", 1.0)),
                    online_residual_grad_decay=float(_res_ep.get("online_residual_grad_decay", 1.0)))
                true_bpb = float(_true_bpb)
                true_seg = [float(x) for x in _true_seg]
            extra_val_bpb = None
            if extra_val_bytes is not None:
                if extra_val_feats is not None:
                    _ev_retr = extra_val_feats
                    _ev_mask = None
                else:
                    _ev_retr = None
                    _ev_mask = None
                    if R > 0:
                        _ev_retr = torch.zeros((int(extra_val_bytes.size) - 1, R, 8),
                                               device=device, dtype=torch.float32)
                        _ev_mask = torch.zeros((1, int(extra_val_bytes.size) - 1),
                                               device=device, dtype=torch.float32)
                _evb, _ = evaluate_train_calib_bpb(
                    model, extra_val_bytes, device=device, retr_logits=_ev_retr,
                    retr_mask=_ev_mask, return_breakdown=False)
                extra_val_bpb = float(_evb)
            branch_bpb = None
            branch_seg = None
            if (model.long_branch is not None
                    and model.long_branch.mode == "logits"):
                branch_bpb, branch_seg = evaluate_branch_train_calib_bpb(
                    model, calib, device=device)
            elapsed2 = time.monotonic() - t_stage2
            eval_rec = {
                "stage2_step": s2_step + 1, "global_step": global_step,
                "train_calib_bpb": ev_bpb, "core_bpb": evd.get("core_bpb"),
                "segments": ev_seg, "elapsed_sec": round(elapsed2, 2),
            }
            if true_bpb is not None:
                eval_rec["true_calib_bpb"] = true_bpb
                eval_rec["true_segments"] = true_seg
            if extra_val_bpb is not None:
                eval_rec["extra_val_bpb"] = extra_val_bpb
            if branch_bpb is not None:
                eval_rec["branch_bpb"] = branch_bpb
                eval_rec["branch_segments"] = branch_seg
            if model.long_branch is not None and model.long_branch.mode == "logits":
                eval_rec["res_gate"] = float(model.long_branch.res_gate.item())
            print("EVAL", json.dumps(eval_rec), flush=True)
            if str(a.save_eval_dir).strip():
                _edir = Path(str(a.save_eval_dir))
                _edir.mkdir(parents=True, exist_ok=True)
                _meta_ev = dict(meta_common)
                _meta_ev.update({
                    "step": int(global_step), "stage2_step": int(s2_step + 1),
                    "stage1": stage1_hist, "train_calib_bpb": float(ev_bpb),
                    "train_calib_segments": [float(x) for x in ev_seg],
                    "true_calib_bpb": true_bpb,
                    "true_calib_segments": true_seg,
                    "best_step": int(global_step),
                    "eval_checkpoint": True,
                    "elapsed_sec": round(time.monotonic() - started, 2),
                    "training_args": vars(a),
                })
                save_unified_checkpoint(_edir / f"step_{global_step}.pt", model, _meta_ev)
            core_bpb_ev = evd.get("core_bpb")
            if (a.save_core_best and core_bpb_ev is not None
                    and float(core_bpb_ev) < core_best_bpb):
                core_best_bpb = float(core_bpb_ev)
                meta_c = dict(meta_common)
                meta_c.update({
                    "step": int(global_step),
                    "stage2_step": int(s2_step + 1),
                    "stage1": stage1_hist,
                    "train_calib_bpb": float(ev_bpb),
                    "train_calib_segments": [float(x) for x in ev_seg],
                    "core_train_calib_bpb": float(core_bpb_ev),
                    "best_step": int(global_step),
                    "elapsed_sec": round(time.monotonic() - started, 2),
                    "training_args": vars(a),
                    "saved_core_best": True,
                })
                save_unified_checkpoint(out_path, model, meta_c)
                print("SAVED_CORE_BEST", json.dumps({
                    "path": str(out_path), "core_train_calib_bpb": float(core_bpb_ev),
                    "train_calib_bpb": float(ev_bpb), "step": int(global_step)}), flush=True)
            if (a.save_branch_best and branch_bpb is not None
                    and branch_bpb < branch_best_bpb):
                branch_best_bpb = branch_bpb
                meta_b = dict(meta_common)
                meta_b.update({
                    "step": int(global_step),
                    "stage2_step": int(s2_step + 1),
                    "stage1": stage1_hist,
                    "train_calib_bpb": float(ev_bpb),
                    "train_calib_segments": [float(x) for x in ev_seg],
                    "branch_train_calib_bpb": float(branch_bpb),
                    "branch_train_calib_segments": branch_seg,
                    "best_step": int(global_step),
                    "elapsed_sec": round(time.monotonic() - started, 2),
                    "training_args": vars(a),
                    "saved_branch_best": True,
                })
                save_unified_checkpoint(out_path, model, meta_b)
                print("SAVED_BRANCH_BEST", json.dumps({
                    "path": str(out_path),
                    "branch_train_calib_bpb": float(branch_bpb),
                    "branch_segments": branch_seg,
                    "step": int(global_step)}), flush=True)
            if ev_bpb < best_bpb:
                best_bpb = ev_bpb
                best_segments = ev_seg
                best_step = global_step
                best_stage2_step = s2_step + 1
                meta = dict(meta_common)
                meta.update({
                    "step": int(global_step),
                    "stage2_step": int(s2_step + 1),
                    "stage1": stage1_hist,
                    "train_calib_bpb": float(best_bpb),
                    "train_calib_segments": [float(x) for x in best_segments],
                    "best_step": int(best_step),
                    "elapsed_sec": round(time.monotonic() - started, 2),
                    "training_args": vars(a),
                })
                if branch_bpb is not None:
                    meta["branch_train_calib_bpb"] = float(branch_bpb)
                    meta["branch_train_calib_segments"] = branch_seg
                save_unified_checkpoint(out_path, model, meta)
                print("SAVED_BEST", json.dumps({
                    "path": str(out_path), "train_calib_bpb": best_bpb,
                    "segments": best_segments, "step": best_step,
                }), flush=True)
            if true_bpb is not None and true_bpb < run_best_true_bpb:
                run_best_true_bpb = true_bpb
                meta_tb = dict(meta_common)
                meta_tb.update({
                    "step": int(global_step), "stage2_step": int(s2_step + 1),
                    "stage1": stage1_hist, "train_calib_bpb": float(ev_bpb),
                    "train_calib_segments": [float(x) for x in ev_seg],
                    "true_calib_bpb": float(true_bpb),
                    "true_calib_segments": true_seg,
                    "best_step": int(global_step),
                    "save_true_best": True,
                    "elapsed_sec": round(time.monotonic() - started, 2),
                    "training_args": vars(a),
                })
                tb_path = out_path.with_name(out_path.stem + ".true_best" + out_path.suffix)
                save_unified_checkpoint(tb_path, model, meta_tb)
                print("SAVED_TRUE_BEST", json.dumps({
                    "path": str(tb_path), "train_calib_bpb": float(ev_bpb),
                    "true_calib_bpb": float(true_bpb), "step": int(global_step)}), flush=True)
            if a.save_run_best and ev_bpb < run_best_bpb:
                run_best_bpb = ev_bpb
                run_best_segments = ev_seg
                run_best_step = global_step
                rb_path = out_path.with_name(out_path.stem + ".run_best" + out_path.suffix)
                meta_rb = dict(meta_common)
                meta_rb.update({
                    "step": int(global_step),
                    "stage2_step": int(s2_step + 1),
                    "stage1": stage1_hist,
                    "train_calib_bpb": float(ev_bpb),
                    "train_calib_segments": [float(x) for x in ev_seg],
                    "best_step": int(global_step),
                    "run_best_without_resume_gate": True,
                    "elapsed_sec": round(time.monotonic() - started, 2),
                    "training_args": vars(a),
                })
                if branch_bpb is not None:
                    meta_rb["branch_train_calib_bpb"] = float(branch_bpb)
                    meta_rb["branch_train_calib_segments"] = branch_seg
                save_unified_checkpoint(rb_path, model, meta_rb)
                print("SAVED_RUN_BEST", json.dumps({
                    "path": str(rb_path), "train_calib_bpb": ev_bpb,
                    "segments": ev_seg, "step": global_step,
                }), flush=True)

        if (s2_step + 1) % int(a.log_every) == 0 or do_eval:
            elapsed2 = time.monotonic() - t_stage2
            log_rec = {
                "stage2_step": s2_step + 1, "global_step": global_step,
                "kind": kind,
                "loss_bpb": round(float(bce.item()) / LN2 * 8.0, 5),
                "core_loss_bpb": round(float(core_bce.item()) / LN2 * 8.0, 5),
                "ortho_loss": round(ortho_val, 5),
                "lr": lr, "grad_norm": round(float(gn), 4),
                "elapsed_sec": round(elapsed2, 2),
                "bytes_seen": int((s2_step + 1) * a.batch * a.seq),
                "bytes_per_sec": int((s2_step + 1) * a.batch * a.seq / max(elapsed2, 1e-9)),
                "best_train_calib_bpb": best_bpb if best_step >= 0 else None,
            }
            if model.long_branch is not None and model.long_branch.mode == "logits":
                log_rec["res_gate"] = float(model.long_branch.res_gate.item())
            print("S2", json.dumps(log_rec), flush=True)

    if a.save_final:
        meta_final = dict(meta_common)
        meta_final.update({
            "step": int(global_step),
            "stage2_step": int(a.steps),
            "stage1": stage1_hist,
            "train_calib_bpb": float(best_bpb) if best_bpb < float("inf") else None,
            "train_calib_segments": ([float(x) for x in best_segments]
                                     if best_segments is not None else None),
            "best_step": int(best_step),
            "elapsed_sec": round(time.monotonic() - started, 2),
            "training_args": vars(a),
            "saved_final_unconditional": True,
        })
        save_unified_checkpoint(out_path, model, meta_final)
        print("SAVED_FINAL", json.dumps({
            "path": str(out_path), "step": int(global_step),
            "train_calib_bpb": meta_final["train_calib_bpb"]}), flush=True)

    # Stage 3 (optional): joint adaptation on clean train-only neighbor-article pool
    if a.adapt_steps > 0 and a.adapt_pool and Path(a.adapt_pool).exists():
        za = np.load(a.adapt_pool)
        adapt_bytes = np.asarray(za["bytes"], dtype=np.uint8)
        adapt_feats = np.asarray(za["feats"], dtype=np.float32)
        if (adapt_bytes.ndim == 2 and adapt_bytes.shape[1] == a.seq + 1
                and adapt_feats.ndim == 4 and adapt_feats.shape[1] == a.seq + 1
                and adapt_feats.shape[2] == R):
            print("STAGE3_ADAPT_START", json.dumps({
                "rows": int(adapt_bytes.shape[0]), "steps": int(a.adapt_steps),
                "lr": float(a.adapt_lr)}), flush=True)
            adapt_rng = np.random.default_rng(int(a.seed) + 505)
            t_adapt = time.monotonic()
            for s3 in range(int(a.adapt_steps)):
                prog = float(s3) / max(1, int(a.adapt_steps) - 1)
                lr = float(a.adapt_lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for g in opt.param_groups:
                    g["lr"] = lr * float(g.get("lr_mult", 1.0))
                idx = adapt_rng.integers(0, adapt_bytes.shape[0], size=a.batch)
                rows = adapt_bytes[idx].copy()
                retr_batch = torch.from_numpy(
                    np.ascontiguousarray(adapt_feats[idx, 1:a.seq + 1])).to(device)
                retr_mask = torch.ones((a.batch, a.seq), device=device, dtype=torch.float32)
                bits = bytes_to_bits_torch(torch.from_numpy(rows).to(device))
                inp = bits[:, :-1].contiguous()
                tgt = bits[:, 1:].contiguous()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype,
                                        enabled=amp_enabled):
                    logits, aux = train_model.forward_components(
                        inp, tgt, retr_logits=retr_batch, retr_mask=retr_mask,
                        return_aux=True)
                bce = F.binary_cross_entropy_with_logits(logits.float(), tgt)
                core_bce = F.binary_cross_entropy_with_logits(
                    aux["core_logits"].float(), tgt)
                loss = (bce + float(a.aux_core_weight) * core_bce
                        + float(a.ortho_weight) * aux["ortho_loss"])
                scaler.scale(loss).backward()
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(clip_params, float(a.grad_clip))
                scaler.step(opt)
                scaler.update()
                global_step += 1
                do_eval = ((s3 + 1) % int(a.adapt_eval_every) == 0
                           or s3 == int(a.adapt_steps) - 1)
                if do_eval:
                    evd = evaluate_train_calib_bpb(
                        model, calib, device=device,
                        retr_logits=calib_retr if calib_retr is not None else None,
                        return_breakdown=True)
                    ev_bpb, ev_seg = evd["bpb"], evd["segments"]
                    print("ADAPT", json.dumps({
                        "adapt_step": s3 + 1, "global_step": global_step,
                        "loss_bpb": round(float(bce.item()) / LN2 * 8.0, 5),
                        "train_calib_bpb": ev_bpb,
                        "core_bpb": evd.get("core_bpb"),
                        "segments": ev_seg, "lr": lr,
                        "elapsed_sec": round(time.monotonic() - t_adapt, 2),
                    }), flush=True)
                    if ev_bpb < best_bpb:
                        best_bpb = ev_bpb
                        best_segments = ev_seg
                        best_step = global_step
                        meta = dict(meta_common)
                        meta.update({
                            "step": int(global_step),
                            "stage2_step": int(s2_step + 1) if 's2_step' in locals() else 0,
                            "stage1": stage1_hist,
                            "train_calib_bpb": float(best_bpb),
                            "train_calib_segments": [float(x) for x in best_segments],
                            "best_step": int(best_step),
                            "adapted_neighbor_steps": int(s3 + 1),
                            "elapsed_sec": round(time.monotonic() - started, 2),
                            "training_args": vars(a),
                        })
                        save_unified_checkpoint(out_path, model, meta)
                        print("SAVED_BEST", json.dumps({
                            "path": str(out_path), "train_calib_bpb": best_bpb,
                            "segments": best_segments, "step": best_step,
                        }), flush=True)

    if best_step < 0:
        evd = evaluate_train_calib_bpb(
            model, calib, device=device,
            retr_logits=calib_retr if calib_retr is not None else None,
            return_breakdown=True)
        ev_bpb, ev_seg = evd["bpb"], evd["segments"]
        best_bpb, best_segments, best_step = ev_bpb, ev_seg, global_step
        best_stage2_step = int(a.steps)
        meta = dict(meta_common)
        meta.update({
            "step": int(global_step), "stage2_step": int(best_stage2_step),
            "stage1": stage1_hist, "train_calib_bpb": float(best_bpb),
            "train_calib_segments": [float(x) for x in best_segments],
            "best_step": int(best_step),
            "elapsed_sec": round(time.monotonic() - started, 2),
            "training_args": vars(a),
        })
        save_unified_checkpoint(out_path, model, meta)
        print("SAVED_FINAL", json.dumps(meta), flush=True)
    print("DONE", json.dumps({
        "checkpoint": str(out_path), "best_train_calib_bpb": best_bpb,
        "best_segments": best_segments, "best_step": best_step,
        "stage1": stage1_hist, "elapsed_sec": round(time.monotonic() - started, 2),
    }), flush=True)


if __name__ == "__main__":
    main()
