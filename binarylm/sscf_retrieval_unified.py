"""Unified SSCF retrieval-memory hybrid.

Promotes the causal hidden-state kNN memory into the canonical unified model as
a first-class frozen-expert stage:

  canonical 50M base hidden + frozen wiki experts
    -> byte distribution p_base
  train-only hidden-state memory (raw or learned-metric keys)
    -> retrieved next-byte distribution p_mem
  p = combine(p_base, p_mem; calibrated fusion selected on train_calib__0..3)
    -> exact conditional bit logits (same conversion as canonical wiki expert)
    -> canonical M3 multi-timescale Bayesian router / predict_bits

The canonical checkpoint, base, wiki experts, M3 feature contract and router
are retained verbatim.  The memory datastore is deterministic from the
training corpus and can be rebuilt from wiki.train.raw excluding the
calibration span and fixed train-only holdout, or loaded from a prebuilt index.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from binarylm.sscf_metric_memory import MetricEncoder
    from binarylm.sscf_retrieval_memory import (
        aggregate_topk_distribution,
        combine_distributions,
        sample_chunk_starts,
    )
    from binarylm.sscf_unified import SSCFUnifiedSystem
except ImportError:  # pragma: no cover
    from sscf_metric_memory import MetricEncoder
    from sscf_retrieval_memory import (
        aggregate_topk_distribution,
        combine_distributions,
        sample_chunk_starts,
    )
    from sscf_unified import SSCFUnifiedSystem


DEFAULT_RETRIEVAL_CONFIG = {
    "version": 1,
    "key_kind": "raw_hidden",
    "key_dim": 608,
    "metric_hidden": 512,
    "chunks": 4096,
    "chunk_bytes": 2048,
    "seed": 141,
    "batch_chunks": 16,
    "cal_lo": 17_500_000,
    "cal_hi": 17_508_192,
    "holdout_bytes": 2_000_000,
    "topk": 64,
    "fusion": {"temperature": 0.02, "k": 64, "mode": "linear", "strength": 0.2},
}


def retrieval_config_from_report(report, key_kind="raw_hidden", key_dim=608,
                                 metric_hidden=512, datastore_seed=None):
    """Construct a promoted retrieval config from an experiment report."""
    cfg = json.loads(json.dumps(DEFAULT_RETRIEVAL_CONFIG))
    if key_kind == "metric_mlp":
        cfg["key_kind"] = "metric_mlp"
        cfg["key_dim"] = int(key_dim)
        cfg["metric_hidden"] = int(metric_hidden)
    else:
        cfg["key_kind"] = "raw_hidden"
        cfg["key_dim"] = 608
    run_cfg = report.get("config", {})
    cfg["chunks"] = int(run_cfg.get("chunks", run_cfg.get("mem_chunks", cfg["chunks"])))
    cfg["chunk_bytes"] = int(run_cfg.get("chunk_bytes", cfg["chunk_bytes"]))
    cfg["seed"] = int(run_cfg.get("seed", cfg["seed"]))
    if datastore_seed is not None:
        cfg["seed"] = int(datastore_seed)
    cfg["batch_chunks"] = int(run_cfg.get("build_batch", cfg["batch_chunks"]))
    cfg["topk"] = int(run_cfg.get("topk", cfg["topk"]))
    cfg["holdout_bytes"] = int(run_cfg.get("holdout_bytes", cfg["holdout_bytes"]))
    sel = report.get("selected", {})
    cfg["fusion"] = {
        "temperature": float(sel.get("temperature", 0.02)),
        "k": int(sel.get("k", 64)),
        "mode": str(sel.get("mode", "linear")),
        "strength": float(sel.get("strength", 0.2)),
    }
    return cfg


def sample_retrieval_chunk_starts(cfg, train_len):
    train_end = int(train_len) - int(cfg["holdout_bytes"])
    if train_end <= int(cfg["chunk_bytes"]):
        raise ValueError("training corpus too small for retrieval memory config")
    rng = np.random.default_rng(int(cfg["seed"]))
    return sample_chunk_starts(int(cfg["chunks"]), int(cfg["chunk_bytes"]),
                               train_end, int(cfg["cal_lo"]), int(cfg["cal_hi"]), rng)


def probs_to_bit_logits(probs, seg_bytes, clip=12.0):
    """Vectorized exact conditional-bit conversion (matches sscf_unified)."""
    seg = np.asarray(seg_bytes, dtype=np.uint8).reshape(-1)
    T = len(seg)
    p = torch.as_tensor(probs, dtype=torch.float64)
    L = p.shape[0]
    out = torch.zeros(T * 8, dtype=torch.float32)
    if L == 0:
        return out.numpy()
    c = torch.cat([torch.zeros((L, 1), dtype=torch.float64), p.cumsum(dim=-1)], dim=-1)
    ys = torch.from_numpy(seg[1:].astype(np.int64))
    rows = torch.arange(L)
    bits = torch.empty((L, 8), dtype=torch.float32)
    for b in range(8):
        width = 1 << (8 - b)
        prefix = ys >> (8 - b)
        lo = prefix * width
        mid = lo + (width >> 1)
        hi = lo + width
        m0 = c[rows, mid] - c[rows, lo]
        m1 = c[rows, hi] - c[rows, mid]
        p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9)
        p1 = p1.clamp(1e-7, 1.0 - 1e-7)
        bits[:, b] = torch.log(p1 / (1.0 - p1)).clamp(-8.0, 8.0).float()
    out[8:] = bits.reshape(-1)
    return out.clamp(-clip, clip).numpy()


def build_retrieval_index(base, train_path, cfg, encoder=None, device="cpu",
                          verbose=True):
    """Deterministically build (keys_t [d,N] fp16, targets [N] uint8) on device."""
    raw = np.memmap(str(train_path), mode="r", dtype=np.uint8)
    starts = sample_retrieval_chunk_starts(cfg, len(raw))
    chunk_bytes = int(cfg["chunk_bytes"])
    n_pos = len(starts) * (chunk_bytes - 1)
    d = int(cfg["key_dim"])
    keys_t = torch.empty((d, n_pos), dtype=torch.float16, device=device)
    targets = torch.empty((n_pos,), dtype=torch.uint8, device=device)
    use_amp = device.type == "cuda"
    batch_chunks = int(cfg.get("batch_chunks", 16))
    t0 = time.monotonic()
    write = 0
    with torch.no_grad():
        for bi in range(0, len(starts), batch_chunks):
            ss = starts[bi:bi + batch_chunks]
            xs = np.stack([np.asarray(raw[s:s + chunk_bytes], dtype=np.uint8) for s in ss])
            x = torch.from_numpy(xs.astype(np.int64)).to(device)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, hf, _ = base.forward_hidden(x[:, :-1])
            else:
                _, hf, _ = base.forward_hidden(x[:, :-1])
            hflat = hf.reshape(-1, 608).float()
            if cfg["key_kind"] == "metric_mlp":
                if encoder is None:
                    raise ValueError("metric_mlp memory requires encoder")
                z_list = []
                for i in range(0, hflat.shape[0], 131072):
                    z_list.append(encoder(hflat[i:i + 131072]))
                z = torch.cat(z_list, 0)
            else:
                z = F.normalize(hflat, dim=-1)
            tg = x[:, 1:].reshape(-1).to(torch.uint8)
            m = z.shape[0]
            keys_t[:, write:write + m] = z.half().t()
            targets[write:write + m] = tg
            write += m
            if verbose and (bi // batch_chunks) % 32 == 0:
                print("RETRIEVAL_INDEX", write, "/", n_pos,
                      "sec", round(time.monotonic() - t0, 1), flush=True)
    if write != n_pos:
        raise RuntimeError(f"retrieval index count mismatch: {write} != {n_pos}")
    return keys_t, targets


def save_retrieval_index(path, keys_t, targets):
    """Save a portable retrieval index (.pt)."""
    torch.save({
        "format": "sscf-retrieval-index-v1",
        "keys_t": keys_t.detach().cpu().half().contiguous(),
        "targets": targets.detach().cpu().to(torch.uint8).contiguous(),
    }, str(path))


def load_retrieval_index(path, device):
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or obj.get("format") != "sscf-retrieval-index-v1":
        raise ValueError("unsupported retrieval index format")
    return obj["keys_t"].to(device), obj["targets"].to(device)


class SSCFUnifiedRetrievalMemorySystem(SSCFUnifiedSystem):
    FORMAT = "sscf-unified-retrieval-memory-v1"

    def __init__(self, checkpoint, base_checkpoint=None, device="auto",
                 verbose=False, index_path=None, train_path=None):
        raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict) or raw.get("format") != self.FORMAT:
            raise ValueError(f"Unsupported checkpoint format: {raw.get('format') if isinstance(raw, dict) else type(raw)}")
        cfg_full = raw.get("config", {})
        weights_full = raw.get("weights", {})
        rcfg = cfg_full.get("retrieval_memory")
        if not rcfg:
            raise ValueError("retrieval-memory checkpoint lacks config.retrieval_memory")
        canonical_cfg = {k: v for k, v in cfg_full.items() if k != "retrieval_memory"}
        canonical_weights = {k: v for k, v in weights_full.items() if k != "retrieval_encoder"}
        canonical = {
            "format": SSCFUnifiedSystem.FORMAT,
            "config": canonical_cfg,
            "weights": canonical_weights,
            "meta": raw.get("meta", {}),
        }
        super().__init__(canonical, base_checkpoint=base_checkpoint, device=device, verbose=False)
        self.retrieval_config = json.loads(json.dumps(rcfg))
        self.retrieval_encoder = None
        if self.retrieval_config.get("key_kind") == "metric_mlp":
            enc_sd = weights_full.get("retrieval_encoder")
            if enc_sd is None:
                raise ValueError("metric_mlp retrieval checkpoint lacks retrieval_encoder weights")
            enc = MetricEncoder(608, hidden=int(self.retrieval_config.get("metric_hidden", 512)),
                                out_dim=int(self.retrieval_config["key_dim"])).to(self.device)
            enc.load_state_dict(enc_sd, strict=True)
            enc.eval()
            for p in enc.parameters():
                p.requires_grad_(False)
            self.retrieval_encoder = enc
        self.retrieval_index_path = index_path
        self.retrieval_train_path = train_path
        self.retrieval_keys_t = None
        self.retrieval_targets = None
        if index_path:
            self.retrieval_keys_t, self.retrieval_targets = load_retrieval_index(
                index_path, self.device)
        elif train_path is None:
            env = os.environ.get("SSCF_TRAIN_RAW")
            if env:
                self.retrieval_train_path = env
        self.checkpoint_path = str(checkpoint)
        self.checkpoint_meta = raw.get("meta", {})
        if verbose:
            print(f"SSCFUnifiedRetrievalMemorySystem loaded on {self.device}; "
                  f"params={self.param_count()} key_kind={self.retrieval_config.get('key_kind')} "
                  f"has_index={self.retrieval_keys_t is not None}", flush=True)

    def param_count(self):
        n = sum(p.numel() for p in self.base.parameters())
        n += sum(p.numel() for p in self.wiki_shared.parameters())
        n += sum(p.numel() for p in self.wiki_delta.parameters())
        n += int(self.m3_warm_w.size)
        if self.retrieval_encoder is not None:
            n += self.retrieval_encoder.param_count()
        return int(n)

    def _ensure_retrieval_index(self):
        if self.retrieval_keys_t is not None:
            return
        if not self.retrieval_train_path:
            raise ValueError("retrieval index not loaded; provide index_path or train_path wrapping wiki.train.raw")
        print("BUILDING_RETRIEVAL_INDEX", self.retrieval_train_path, flush=True)
        self.retrieval_keys_t, self.retrieval_targets = build_retrieval_index(
            self.base, self.retrieval_train_path, self.retrieval_config,
            encoder=self.retrieval_encoder, device=self.device, verbose=True)

    @torch.no_grad()
    def query_retrieval_memory(self, base_probs, base_logits, hf0):
        cfg = self.retrieval_config
        fusion = cfg["fusion"]
        topk = int(cfg.get("topk", 64))
        query_batch = int(cfg.get("query_batch", 16))
        if self.retrieval_keys_t is None:
            self._ensure_retrieval_index()
        if cfg.get("key_kind") == "metric_mlp":
            qkeys = self.retrieval_encoder(hf0.float()).half()
        else:
            qkeys = F.normalize(hf0.float(), dim=-1).half()
        vals_all = []
        tgt_all = []
        L = qkeys.shape[0]
        for i in range(0, L, query_batch):
            q = qkeys[i:i + query_batch].contiguous()
            scores = torch.matmul(q, self.retrieval_keys_t)
            vals, idx = torch.topk(scores, k=min(topk, scores.shape[1]), dim=-1)
            vals_all.append(vals.float().cpu())
            tgt_all.append(self.retrieval_targets[idx].cpu().long())
        sims = torch.cat(vals_all, 0)
        tgts = torch.cat(tgt_all, 0)
        pm = aggregate_topk_distribution(sims, tgts, fusion["temperature"], fusion["k"])
        pcomb = combine_distributions(base_probs.cpu().float(), pm,
                                      mode=fusion["mode"], strength=fusion["strength"])
        return pcomb.numpy(), sims

    @torch.no_grad()
    def wiki_bit_logits_from_segment(self, segment_bytes, clip=12.0, state=None):
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        out = np.zeros(T * 8, dtype=np.float32)
        if T <= 1:
            return out
        x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    bl, hf, _ = self.base.forward_hidden(x[:, :-1])
            else:
                bl, hf, _ = self.base.forward_hidden(x[:, :-1])
            base_logits = bl[0].float() + self.wiki_shared(hf.float())[0] + self.wiki_delta(hf.float())[0]
            base_probs = F.softmax(base_logits, dim=-1)
            pcomb, _ = self.query_retrieval_memory(base_probs, base_logits, hf[0])
        return probs_to_bit_logits(pcomb, seg, clip=clip)


def make_unified_retrieval_checkpoint(source_unified_checkpoint, out_path,
                                      retrieval_config, encoder_state=None,
                                      metrics=None, meta=None):
    """Combine canonical sscf-unified-v1 with a promoted retrieval-memory config."""
    base_ck = torch.load(source_unified_checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(base_ck, dict) or base_ck.get("format") != SSCFUnifiedSystem.FORMAT:
        raise ValueError("source unified checkpoint must be canonical sscf-unified-v1")
    cfg = json.loads(json.dumps(base_ck["config"]))
    cfg["name"] = "SSCF Unified Retrieval-Memory Hybrid"
    cfg["retrieval_memory"] = json.loads(json.dumps(retrieval_config))
    weights = {}
    for k, v in base_ck["weights"].items():
        if torch.is_tensor(v):
            weights[k] = v.detach().cpu().clone()
        elif isinstance(v, dict):
            weights[k] = {kk: vv.detach().cpu().clone() for kk, vv in v.items()}
        else:
            weights[k] = v
    if encoder_state is not None:
        weights["retrieval_encoder"] = {
            k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
            for k, v in encoder_state.items()
        }
    ckpt = {
        "format": SSCFUnifiedRetrievalMemorySystem.FORMAT,
        "config": cfg,
        "weights": weights,
        "meta": {
            "created_unix": int(time.time()),
            "source_unified_checkpoint": str(source_unified_checkpoint),
            "retrieval": json.loads(json.dumps(retrieval_config)),
            "metrics": metrics or {},
            **(meta or {}),
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    return ckpt
