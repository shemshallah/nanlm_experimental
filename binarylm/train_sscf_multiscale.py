"""Train SSCF's byte-derived autoregressive bit predictor on Wiki-train only.

Example:
  python binarylm/train_sscf_multiscale.py \
    --checkpoint binarylm/sscf_unified.pt \
    --base-ckpt /path/bytectx50m_v3c.pt \
    --wiki-train /path/wiki.train.raw \
    --out /path/sscf_multiscale.pt --steps 10000

The final --holdout-bytes of Wiki-train are reserved for train-domain early
stopping. Wiki-valid and Dev are never opened by this script.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sscf_unified import SSCFUnifiedSystem, _sha256_file
from sscf_bitfirst_expert import BitFirstPredictiveExpert, byte_logits_to_conditional_bits


def autocast_context(device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    from contextlib import nullcontext
    return nullcontext()


@torch.no_grad()
def evaluate_train_holdout(system, expert, data, start, end, batch, length, warmup, batches, rng):
    expert.eval()
    losses = []
    for _ in range(batches):
        offsets = rng.integers(start, max(start + 1, end - (length + warmup + 1) + 1), size=batch)
        seq = np.stack([
            np.asarray(data[int(o):int(o) + length + warmup + 1]) for o in offsets
        ])
        x = torch.from_numpy(seq[:, :-1].astype(np.int64)).to(system.device)
        y = torch.from_numpy(seq[:, 1:].astype(np.int64)).to(system.device)
        with autocast_context(system.device):
            base_logits, hidden, _ = system.base.forward_hidden(x)
        with torch.no_grad():
            incumbent_logits = (
                base_logits.float()
                + system.wiki_shared(hidden.float())
                + system.wiki_delta(hidden.float())
            )
        base_bits = byte_logits_to_conditional_bits(incumbent_logits, y)
        delta = expert(hidden.float(), y)
        bit_logits = base_bits + delta
        target_bits = ((y.unsqueeze(-1) >> torch.arange(7, -1, -1, device=y.device)) & 1).float()
        loss = F.binary_cross_entropy_with_logits(
            bit_logits[:, warmup:, :], target_bits[:, warmup:, :]
        ) * (8.0 / math.log(2.0))
        losses.append(float(loss.item()) / math.log(2.0))
    expert.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--sequence-length", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=73421)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    system = SSCFUnifiedSystem(a.checkpoint, base_checkpoint=a.base_ckpt,
                               device=a.device, verbose=True)
    expected_sha = system.config.get("base_model", {}).get("sha256")
    actual_sha = _sha256_file(a.base_ckpt)
    if expected_sha and expected_sha != actual_sha:
        raise ValueError("base checkpoint fingerprint differs from canonical SSCF metadata")

    data = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    split = len(data) - a.holdout_bytes
    required = a.sequence_length + a.warmup + 2
    if split <= required or a.holdout_bytes <= required:
        raise ValueError("Wiki-train file is too small for the requested train/holdout split")

    expert = BitFirstPredictiveExpert().to(system.device)
    optimizer = torch.optim.AdamW(expert.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    step0 = 0
    resume_rng_state = None
    best_val = float("inf")
    best_model = None
    best_step = -1
    if a.resume:
        saved = torch.load(a.resume, map_location=system.device, weights_only=False)
        if saved.get("format") != BitFirstPredictiveExpert.FORMAT:
            raise ValueError("resume checkpoint format mismatch")
        if saved.get("base_sha256") != actual_sha:
            raise ValueError("resume checkpoint belongs to a different frozen trunk")
        expert.load_state_dict(saved["model"], strict=True)
        if "optimizer" in saved:
            optimizer.load_state_dict(saved["optimizer"])
        step0 = int(saved.get("step", 0))
        best_val = float(saved.get("best_train_holdout_bpb", float("inf")))
        best_model = saved.get("best_model")
        best_step = int(saved.get("best_step", -1))
        resume_rng_state = saved.get("rng_state")

    rng = np.random.default_rng(a.seed + step0)
    if resume_rng_state is not None:
        rng.bit_generator.state = resume_rng_state
    expert.train()
    for step in range(step0 + 1, step0 + a.steps + 1):
        starts = rng.integers(0, split - required, size=a.batch_size)
        seq = np.stack([
            np.asarray(data[int(s):int(s) + a.sequence_length + a.warmup + 1])
            for s in starts
        ])
        x = torch.from_numpy(seq[:, :-1].astype(np.int64)).to(system.device)
        y = torch.from_numpy(seq[:, 1:].astype(np.int64)).to(system.device)

        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            with autocast_context(system.device):
                base_logits, hidden, _ = system.base.forward_hidden(x)
        with torch.no_grad():
            incumbent_logits = (
                base_logits.float()
                + system.wiki_shared(hidden.float())
                + system.wiki_delta(hidden.float())
            )
        base_bits = byte_logits_to_conditional_bits(incumbent_logits, y)
        delta = expert(hidden.float(), y)
        bit_logits = base_bits + delta
        target_bits = ((y.unsqueeze(-1) >> torch.arange(7, -1, -1, device=y.device)) & 1).float()
        ce = F.binary_cross_entropy_with_logits(
            bit_logits[:, a.warmup:, :], target_bits[:, a.warmup:, :]
        ) * (8.0 / math.log(2.0))
        penalty = delta[:, a.warmup:, :].square().mean()
        loss = ce + 1e-5 * penalty
        loss.backward()
        torch.nn.utils.clip_grad_norm_(expert.parameters(), 1.0)
        optimizer.step()

        if step % a.eval_every == 0 or step == step0 + a.steps:
            val_bpb = evaluate_train_holdout(
                system, expert, data, split, len(data), a.batch_size,
                a.sequence_length, a.warmup, a.eval_batches, rng
            )
            improved = val_bpb < best_val
            if improved:
                best_val = val_bpb
                best_model = {k: v.detach().cpu().clone() for k, v in expert.state_dict().items()}
                best_step = step
            payload = {
                "format": BitFirstPredictiveExpert.FORMAT,
                "model_config": {"input_dim": 608, "width": 384, "temporal_hidden": 384, "bit_hidden": 256},
                "model": {k: v.detach().cpu() for k, v in expert.state_dict().items()},
                "best_model": best_model,
                "best_step": best_step,
                "optimizer": optimizer.state_dict(),
                "step": step,
                "best_train_holdout_bpb": best_val,
                "latest_train_holdout_bpb": val_bpb,
                "base_sha256": actual_sha,
                "train_file": Path(a.wiki_train).name,
                "train_bytes": int(len(data)),
                "holdout_bytes": int(a.holdout_bytes),
                "seed": int(a.seed),
                "rng_state": rng.bit_generator.state,
            }
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, a.out)
            print(json.dumps({
                "step": step, "train_holdout_bpb": round(val_bpb, 6),
                "best_train_holdout_bpb": round(best_val, 6),
                "gain": float(torch.nn.functional.softplus(expert.raw_gain).item()),
                "saved": a.out,
            }), flush=True)
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
