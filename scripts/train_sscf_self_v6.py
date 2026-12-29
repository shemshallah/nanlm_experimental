#!/usr/bin/env python3
"""Train the v6 zero-initialized self extension from cached bit-feature shards.

This is the CPU/offline training driver for the extension inside the one
unified v6 architecture (``SSCFUnifiedExternalByteSystem``).  With
``--checkpoint`` / ``--out-checkpoint`` it initializes from an embedded v6
payload (if present) and writes a complete self-contained unified checkpoint
with ``weights.self_extension`` attached.  Without a checkpoint it saves the
extension payload for later ``attach_self_extension`` / unified checkpoint use.

Each shard is an ``.npz`` file with:
  router_bits: float32 [T,8]   (teacher/base bit logits; v5 router or fusion proxy)
  expert_bits: float32 [E,T,8] (feeder/expert bit logits)
  y_bits:      float32 [T,8]   (observed bit labels in {0,1})
  meta:        optional JSON string (provenance)

The v6 extension starts with ``self_gate=0`` so its initial prediction is
bit-exact equal to ``router_bits``.  The script freezes the base model and
trains only the extension parameters with truncated windows of the cached
stream, saving a checkpoint-ready extension payload plus a training report.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_self_v6 import (
    SelfExtension,
    attach_self_extension,
    hardness_weights,
    self_training_loss,
    validate_self_v6_config,
)


def load_shards(cache_dir: Path):
    shards = []
    for p in sorted(Path(cache_dir).glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        rb = np.asarray(z["router_bits"], dtype=np.float32)
        eb = np.asarray(z["expert_bits"], dtype=np.float32)
        yb = np.asarray(z["y_bits"], dtype=np.float32)
        if rb.ndim == 2 and rb.shape[-1] == 8:
            rb = rb[None]
        if eb.ndim == 3 and eb.shape[-1] == 8:
            eb = eb[None]
        if yb.ndim == 2 and yb.shape[-1] == 8:
            yb = yb[None]
        if not (rb.shape[-1] == 8 and eb.shape[-1] == 8 and yb.shape[-1] == 8):
            raise ValueError(f"invalid bit feature shape in {p}: {rb.shape} {eb.shape} {yb.shape}")
        if eb.shape[0] != rb.shape[0] or eb.shape[2] != rb.shape[1]:
            raise ValueError(f"expert/router shape mismatch in {p}")
        shards.append((rb, eb, yb, p.name))
    if not shards:
        raise FileNotFoundError(f"no .npz training shards in {cache_dir}")
    return shards


def sample_windows(shards, batch: int, window: int, rng: np.random.Generator):
    rbs, ebs, ybs = [], [], []
    for _ in range(batch):
        rb, eb, yb, _ = shards[int(rng.integers(0, len(shards)))]
        T = rb.shape[1]
        if T <= window:
            s = 0; rbw = rb[:, :T]; ebw = eb[:, :, :T]; ybw = yb[:, :T]
        else:
            s = int(rng.integers(0, T - window + 1))
            rbw = rb[:, s:s + window]; ebw = eb[:, :, s:s + window]; ybw = yb[:, s:s + window]
        rbs.append(rbw[0]); ebs.append(ebw[0]); ybs.append(ybw[0])
    # shapes: [B,T,8], [B,E,T,8], [B,T,8]
    return torch.from_numpy(np.stack(rbs)), torch.from_numpy(np.stack(ebs)), torch.from_numpy(np.stack(ybs))


def _curriculum_weights(router_bits, y_bits, args):
    if args.hardness_mix > 0:
        w = hardness_weights(router_bits, y_bits, power=args.hardness_power)
        return (1.0 - float(args.hardness_mix)) + float(args.hardness_mix) * w
    if args.focus_hardness:
        return hardness_weights(router_bits, y_bits, power=args.hardness_power)
    return None


def evaluate_shards(ext: SelfExtension, shards, window: int, device: str = "cpu"):
    ext.eval(); vals = []
    with torch.no_grad():
        for rb, eb, yb, _ in shards:
            T = rb.shape[1]
            for s in range(0, max(1, T - window + 1), window):
                r = torch.from_numpy(rb[:, s:s + window]).to(device)
                e = torch.from_numpy(eb[:, :, s:s + window]).to(device)
                y = torch.from_numpy(yb[:, s:s + window]).to(device)
                out, _ = ext.forward_bits(r, e, y, use_persistent=False)
                vals.append(float(torch.nn.functional.binary_cross_entropy_with_logits(out, y).detach().cpu()) * 8.0 / math.log(2.0))
    ext.train()
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-windows", type=int, default=4)
    ap.add_argument("--window-bytes", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--aux-weight", type=float, default=0.05)
    ap.add_argument("--anchor-weight", type=float, default=0.01)
    ap.add_argument("--ortho-weight", type=float, default=0.0)
    ap.add_argument("--focus-hardness", action="store_true")
    ap.add_argument("--hardness-mix", type=float, default=0.0,
                    help="if >0, mix unweighted CE with hardness-weighted CE at this weight (mean weight stays 1)")
    ap.add_argument("--hardness-power", type=float, default=1.0)
    ap.add_argument("--sync-persistent", action="store_true",
                    help="seed saved persistent memory buffers from trained memory values")
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--d-self", type=int, default=64)
    ap.add_argument("--memory-slots", type=int, default=16)
    ap.add_argument("--reasoning-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="capture fixed-shape extension forward+backward in a CUDA graph for speed")
    ap.add_argument("--checkpoint", default=None,
                    help="optional unified v5/v6 checkpoint to initialize from and attach to")
    ap.add_argument("--init-extension", default="",
                    help="optional saved SelfExtension payload to resume training from")
    ap.add_argument("--out-checkpoint", default=None,
                    help="optional path to write a complete unified checkpoint with self_extension embedded")
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    shards = load_shards(Path(a.cache_dir))
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    raw_ckpt = None
    if a.checkpoint:
        raw_ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    ext_payload = ((raw_ckpt or {}).get("weights") or {}).get("self_extension") if raw_ckpt else None
    if a.init_extension:
        ext_payload = torch.load(a.init_extension, map_location="cpu", weights_only=False)
        if "state_dict" not in ext_payload and "weights" in ext_payload:
            ext_payload = ext_payload["weights"]["self_extension"]
        print("INIT_FROM_EXTENSION_PAYLOAD", a.init_extension, flush=True)
    if ext_payload:
        # continue training an existing v6 extension; config comes from payload
        ext = SelfExtension.from_payload(ext_payload).to(a.device)
        print("INIT_FROM_EMBEDDED_SELF_EXTENSION", ext.cfg.get("d_self"), ext.cfg.get("memory_slots"), flush=True)
    else:
        ext = SelfExtension({"d_self": a.d_self, "memory_slots": a.memory_slots,
                             "reasoning_steps": a.reasoning_steps}).to(a.device)
    ext.train()
    opt = torch.optim.AdamW(ext.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    params = [p for p in ext.parameters() if p.requires_grad]
    use_graph = bool(a.cuda_graph and str(a.device).startswith("cuda") and torch.cuda.is_available())
    graph = None; st = None; graph_parts = None; graph_loss = None
    if use_graph:
        # warm up once (allocates grads / kernels) and capture fixed-shape forward+backward
        rb0, eb0, yb0 = sample_windows(shards, a.batch_windows, a.window_bytes, rng)
        rb0 = rb0.to(a.device); eb0 = eb0.to(a.device); yb0 = yb0.to(a.device)
        opt.zero_grad(set_to_none=False)
        out0, info0 = ext.forward_bits(rb0, eb0, yb0, use_persistent=False, materialize_scalars=False)
        sw0 = _curriculum_weights(rb0, yb0, a)
        loss0, _ = self_training_loss(out0, rb0, yb0, info0, aux_weight=a.aux_weight,
                                      anchor_weight=a.anchor_weight, expert_bits=eb0,
                                      ortho_weight=a.ortho_weight, sample_weights=sw0,
                                      materialize_scalars=False)
        loss0.backward()
        del out0, info0, loss0, sw0
        import gc
        gc.collect()
        st = {"rb": rb0.clone().detach(), "eb": eb0.clone().detach(), "yb": yb0.clone().detach()}
        del rb0, eb0, yb0
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for p in params:
                if p.grad is not None:
                    p.grad.zero_()
            out_g, info_g = ext.forward_bits(st["rb"], st["eb"], st["yb"], use_persistent=False,
                                             materialize_scalars=False)
            sw_g = _curriculum_weights(st["rb"], st["yb"], a)
            graph_loss, graph_parts = self_training_loss(
                out_g, st["rb"], st["yb"], info_g, aux_weight=a.aux_weight,
                anchor_weight=a.anchor_weight, expert_bits=st["eb"],
                ortho_weight=a.ortho_weight, sample_weights=sw_g, materialize_scalars=False)
            graph_loss.backward()
        print("CUDA_GRAPH_CAPTURED", flush=True)
    t0 = time.monotonic(); hist = []; steps_done = 0
    for step in range(a.steps):
        if a.time_limit and time.monotonic() - t0 > a.time_limit:
            break
        rb, eb, yb = sample_windows(shards, a.batch_windows, a.window_bytes, rng)
        rb = rb.to(a.device); eb = eb.to(a.device); yb = yb.to(a.device)
        if use_graph:
            st["rb"].copy_(rb); st["eb"].copy_(eb); st["yb"].copy_(yb)
            graph.replay()
            loss = graph_loss; parts = {k: float(v.detach()) for k, v in graph_parts.items()}
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        else:
            out, info = ext.forward_bits(rb, eb, yb, use_persistent=False)
            sw = _curriculum_weights(rb, yb, a)
            loss, parts = self_training_loss(out, rb, yb, info, aux_weight=a.aux_weight,
                                             anchor_weight=a.anchor_weight, expert_bits=eb,
                                             ortho_weight=a.ortho_weight, sample_weights=sw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ext.parameters(), 1.0)
            opt.step()
        steps_done = step + 1
        if step % 10 == 0 or step == 0:
            rec = {"step": steps_done, "loss": float(loss.detach()), "gate": float(ext.self_gate.detach()), **parts}
            hist.append(rec)
            print("STEP", steps_done, json.dumps(rec), "sec", round(time.monotonic() - t0, 1), flush=True)
    if a.sync_persistent:
        ext.sync_persistent_memory_from_parameters()
    payload = ext.extension_payload()
    torch.save(payload, out_dir / "sscf_self_v6_extension.pt")
    unified_out = None
    if a.out_checkpoint is not None:
        if raw_ckpt is None:
            if not a.checkpoint:
                raise SystemExit("--out-checkpoint requires --checkpoint (unified base checkpoint)")
            raw_ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        unified = attach_self_extension(raw_ckpt, ext, meta_update={
            "v6_self_training": {"steps": steps_done, "gate": float(ext.self_gate.detach()),
                                 "shards": [s[3] for s in shards]}})
        out_ck = Path(a.out_checkpoint); out_ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save(unified, out_ck)
        unified_out = str(out_ck)
    report = {
        "status": "SELF_V6_TRAIN_DONE",
        "steps": steps_done,
        "gate": float(ext.self_gate.detach()),
        "shards": [s[3] for s in shards],
        "history": hist,
        "elapsed": time.monotonic() - t0,
        "config": ext.cfg,
        "unified_checkpoint": unified_out,
    }
    (out_dir / "sscf_self_v6_train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DONE", json.dumps({k: report[k] for k in ("status", "steps", "gate")}), flush=True)


if __name__ == "__main__":
    main()
