"""Train SSCF's byte-derived autoregressive bit predictor on Wiki-train only.

Example:
  python binarylm/train_sscf_multiscale.py \
    --checkpoint binarylm/sscf_unified.pt \
    --base-ckpt /path/bytectx50m_v3c.pt \
    --wiki-train /path/wiki.train.raw \
    --out /path/sscf_multiscale.pt --steps 10000

The final --holdout-bytes of Wiki-train are reserved for fixed-window,
train-domain early checkpoint selection. Wiki-valid and Dev are never opened
by this script. The canonical calibration span is excluded from training
windows. The training holdout is fixed across evaluations so checkpoint
selection compares identical windows step to step.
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
from sscf_bitfirst_expert import (BitFirstPredictiveExpert, byte_logits_to_conditional_bits,
                                  combine_prior_and_innovation)


def autocast_context(device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    from contextlib import nullcontext
    return nullcontext()


def fixed_holdout_windows(start, end, batch, length, warmup, batches):
    """Deterministic windows inside the Wiki-train holdout for selection."""
    max_start = max(start + 1, end - (length + warmup + 1) + 1)
    count = int(batch) * int(batches)
    offsets = np.linspace(start, max_start - 1, count, dtype=np.int64)
    return [offsets[i:i + batch] for i in range(0, count, batch)]


@torch.no_grad()
def evaluate_train_holdout(system, expert, data, window_batches, length, warmup):
    expert.eval()
    base_losses, cand_losses = [], []
    for offsets in window_batches:
        seq = np.stack([
            np.asarray(data[int(o):int(o) + length + warmup + 1]) for o in offsets
        ])
        x = torch.from_numpy(seq[:, :-1].astype(np.int64)).to(system.device)
        y = torch.from_numpy(seq[:, 1:].astype(np.int64)).to(system.device)
        with autocast_context(system.device):
            base_logits, hidden, _ = system.base.forward_hidden(x)
        hidden = hidden.float()
        incumbent_logits = (
            base_logits.float()
            + system.wiki_shared(hidden)
            + system.wiki_delta(hidden)
        )
        base_bits = byte_logits_to_conditional_bits(incumbent_logits, y)
        delta = expert(hidden, y, base_bits)
        target_bits = ((y.unsqueeze(-1) >> torch.arange(7, -1, -1, device=y.device)) & 1).float()
        clean_logits = combine_prior_and_innovation(base_bits, delta)
        base_ce = F.binary_cross_entropy_with_logits(
            base_bits[:, warmup:, :], target_bits[:, warmup:, :]
        )
        cand_ce = F.binary_cross_entropy_with_logits(
            clean_logits[:, warmup:, :], target_bits[:, warmup:, :]
        )
        scale = 8.0 / math.log(2.0)
        base_losses.append(float(base_ce.item()) * scale)
        cand_losses.append(float(cand_ce.item()) * scale)
    expert.train()
    base_bpb = float(np.mean(base_losses))
    cand_bpb = float(np.mean(cand_losses))
    return base_bpb, cand_bpb, base_bpb - cand_bpb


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
    ap.add_argument("--prior-corruption-prob", type=float, default=0.15)
    ap.add_argument("--prior-corruption-noise", type=float, default=1.5)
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
    # Keep the four canonical calibration blocks out of random training windows.
    cal_lo, cal_hi = 17_500_000, 17_508_192
    val_windows = fixed_holdout_windows(
        split, len(data), a.batch_size, a.sequence_length, a.warmup, a.eval_batches
    )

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
        # Re-select best state on the fixed holdout after a protocol change or resume.
        best_val = float("inf")
        best_model = None
        best_step = -1
        resume_rng_state = saved.get("rng_state")

    rng = np.random.default_rng(a.seed + step0)
    if resume_rng_state is not None:
        rng.bit_generator.state = resume_rng_state
    expert.train()
    for step in range(step0 + 1, step0 + a.steps + 1):
        starts = rng.integers(0, split - required, size=a.batch_size)
        bad = (starts < cal_hi) & (starts + required > cal_lo)
        while bad.any():
            starts[bad] = rng.integers(0, split - required, size=int(bad.sum()))
            bad = (starts < cal_hi) & (starts + required > cal_lo)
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
        # Prior-shift augmentation: on a minority of sequences, perturb the
        # incumbent conditional prior while keeping the true next bits fixed.
        # The gated decoder must learn when its byte-context evidence can
        # repair a degraded prior, rather than memorizing one calibration.
        if a.prior_corruption_prob > 0.0:
            corrupt = (torch.rand((base_bits.shape[0], 1, 1), device=base_bits.device)
                       < a.prior_corruption_prob)
            temperature = torch.empty((base_bits.shape[0], 1, 1), device=base_bits.device)
            temperature.uniform_(0.5, 1.5)
            noise = torch.randn_like(base_bits) * a.prior_corruption_noise
            training_prior = torch.where(corrupt, base_bits * temperature + noise, base_bits)
        else:
            training_prior = base_bits
        # Clean path: the expert always learns the uncorrupted incumbent task.
        # Corrupted path: score against the *same corrupted prior it received*.
        # A paired consistency term teaches recovery instead of teaching the
        # decoder to ignore prior inputs or relying on the evaluator to restore them.
        delta_clean = expert(hidden.float(), y, base_bits)
        clean_logits = combine_prior_and_innovation(base_bits, delta_clean)
        target_bits = ((y.unsqueeze(-1) >> torch.arange(7, -1, -1, device=y.device)) & 1).float()
        clean_ce = F.binary_cross_entropy_with_logits(
            clean_logits[:, a.warmup:, :], target_bits[:, a.warmup:, :]
        )
        corrupt_mask = (torch.rand((base_bits.shape[0],), device=base_bits.device)
                        < a.prior_corruption_prob)
        corrupt_ce = clean_ce.new_zeros(())
        consistency = clean_ce.new_zeros(())
        corruption_rate = float(corrupt_mask.float().mean().item())
        if corrupt_mask.any():
            temperature = torch.empty((int(corrupt_mask.sum()), 1, 1),
                                      device=base_bits.device).uniform_(0.5, 1.5)
            noise = torch.randn_like(base_bits[corrupt_mask]) * a.prior_corruption_noise
            corrupted_prior = base_bits[corrupt_mask] * temperature + noise
            delta_corrupt = expert(hidden.float()[corrupt_mask], y[corrupt_mask],
                                   corrupted_prior)
            corrupted_logits = combine_prior_and_innovation(corrupted_prior, delta_corrupt)
            corrupt_ce = F.binary_cross_entropy_with_logits(
                corrupted_logits[:, a.warmup:, :],
                target_bits[corrupt_mask, a.warmup:, :]
            )
            # Clean and perturbed views describe the same next-byte event.
            # Match their final predictive distributions while both remain
            # supervised by the true bits.
            consistency = F.smooth_l1_loss(
                corrupted_logits[:, a.warmup:, :],
                clean_logits[corrupt_mask, a.warmup:, :].detach()
            )
        scale = 8.0 / math.log(2.0)
        clean_bpb_loss = clean_ce * scale
        corrupt_bpb_loss = corrupt_ce * scale
        penalty = delta_clean[:, a.warmup:, :].square().mean()
        if corrupt_mask.any():
            penalty = penalty + delta_corrupt[:, a.warmup:, :].square().mean()
        loss = clean_bpb_loss + 0.25 * corrupt_bpb_loss + 0.05 * consistency + 1e-5 * penalty
        loss.backward()
        torch.nn.utils.clip_grad_norm_(expert.parameters(), 1.0)
        optimizer.step()

        if step % a.eval_every == 0 or step == step0 + a.steps:
            base_bpb, val_bpb, holdout_gain = evaluate_train_holdout(
                system, expert, data, val_windows, a.sequence_length, a.warmup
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
                "incumbent_train_holdout_bpb": base_bpb,
                "best_train_holdout_bpb": best_val,
                "latest_train_holdout_bpb": val_bpb,
                "latest_holdout_gain_bpb": holdout_gain,
                "validation_protocol": "fixed_holdout_windows_v1",
                "training_objective": "clean_plus_corrupt_supervision_consistency_v2",
                "prior_shift_augmentation": {
                    "objective": "paired_clean_corrupt_supervision_plus_prediction_consistency_v2",
                    "sequence_probability": float(a.prior_corruption_prob),
                    "gaussian_logit_noise": float(a.prior_corruption_noise),
                    "temperature_range": [0.5, 1.5],
                },
                "calibration_span_excluded": [cal_lo, cal_hi],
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
                "step": step, "incumbent_train_holdout_bpb": round(base_bpb, 6),
                "train_holdout_bpb": round(val_bpb, 6),
                "holdout_gain_bpb": round(holdout_gain, 6),
                "best_train_holdout_bpb": round(best_val, 6),
                "gain": float(torch.nn.functional.softplus(expert.raw_gain).item()),
                "last_corruption_rate": corruption_rate,
                "saved": a.out,
            }), flush=True)
    print("TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
