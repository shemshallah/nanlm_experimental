"""Train the existing NaNGenesis trunk with an auxiliary causal JEPA loss.

Run from the repository root, e.g.:
  python -u jepa/train.py --scale 50 --device cuda --parent parent.pt \
    --train wiki.train.raw --valid wiki.valid.raw --steps 4096 --batch 2 \
    --chunk 256 --checkpoint jepa50.pt --out jepa50.json

The native model, its AR objective, state contract and checkpoint parameter
keys are preserved. JEPA has its own optimizer and checkpoint namespace.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "binarylm" / "research" / "v3.22"
sys.path.insert(0, str(RESEARCH))
sys.path.insert(1, str(ROOT))

from train342_native import (  # noqa: E402
    Stream, cpu, dense_bf16, evaluate, sha, sync, verify,
)
from nangenesis341 import NaNGenesis, PARAMETERS, VERSION  # noqa: E402
from model import detach  # noqa: E402
from backend342 import configure  # noqa: E402
from jepa.ar_forecast import build_jepa, ema_update  # noqa: E402


def _move(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move(v, device) for v in value)
    if isinstance(value, list):
        return [_move(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    return value


def _context_prefix_check(model, bits, context_len):
    model.eval()
    with torch.no_grad():
        _, _, _, k0, _ = model(bits, None)
        altered = bits.clone()
        altered[:, context_len:] ^= 1
        _, _, _, k1, _ = model(altered, None)
        delta = float((k0[:, :context_len] - k1[:, :context_len]).abs().max())
        if delta > 5e-5:
            raise AssertionError(f"future bits leaked into context latents: {delta}")
    return delta


def _ema_decay(base, step, total_steps):
    # Smoothly increase target stability over the run without a discontinuity.
    progress = min(1.0, max(0.0, step / max(1, total_steps)))
    return min(0.9995, base + (0.9995 - base) * progress)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", type=int, choices=(50, 128), default=50)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--precision", choices=("fp32", "bf16-linear"), default="fp32")
    p.add_argument("--parent")
    p.add_argument("--resume")
    p.add_argument("--backend", choices=("reference", "cached"), default="reference")
    p.add_argument("--recompute-ff", action="store_true")
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--start-byte", type=int, default=0)
    p.add_argument("--eval-steps", type=int, default=64)
    p.add_argument("--save-every", type=int, default=512)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=37901)
    p.add_argument("--jepa-weight", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--predictor-dim", type=int, default=64)
    p.add_argument("--context-mask-prob", type=float, default=0.15)
    p.add_argument("--context-fraction", type=float, default=0.5)
    p.add_argument("--horizons", default="8,16,32,64,128")
    a = p.parse_args()

    if a.parent and a.resume:
        raise ValueError("use --parent or --resume, not both")
    if a.steps <= 0 or a.batch <= 0 or a.chunk < 64 or a.chunk % 8:
        raise ValueError("invalid training dimensions")
    if a.save_every <= 0 or a.eval_steps <= 0 or a.start_byte < 0:
        raise ValueError("invalid save/evaluation coordinates")
    if a.jepa_weight < 0 or not 0.0 <= a.ema_decay < 1.0:
        raise ValueError("invalid JEPA weight or EMA decay")
    if not 0.25 <= a.context_fraction <= 0.75:
        raise ValueError("context fraction must be between .25 and .75")
    if not 0.0 <= a.context_mask_prob < 1.0:
        raise ValueError("context mask probability must be in [0,1)")
    horizons = tuple(sorted(set(int(v) for v in a.horizons.split(",") if v.strip())))
    context_len = int(a.chunk * a.context_fraction)
    context_len = max(4, min(a.chunk - 4, context_len))
    future_len = a.chunk - context_len
    if len(horizons) < 2 or min(horizons) < 4 or max(horizons) > future_len:
        raise ValueError(f"horizons must contain >=2 values in [4,{future_len}]")

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if a.precision == "bf16-linear":
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16-linear requires CUDA BF16 support")

    train_sha, valid_sha = sha(a.train), sha(a.valid)
    if train_sha == valid_sha:
        raise ValueError("train and validation files must differ")
    stream = Stream(a.train, a.batch, a.chunk, a.steps, a.start_byte)
    valid = Stream(a.valid, 1, a.chunk, a.eval_steps, 0)
    meta = dict(
        version="NaNLM-SP-ARF-JEPA-1", trunk_version=VERSION, scale=a.scale,
        train_sha256=train_sha, valid_sha256=valid_sha, steps=a.steps,
        batch=a.batch, chunk=a.chunk, offsets=stream.offsets,
        precision=a.precision, device=a.device, seed=a.seed,
        backend=a.backend, recompute_ff=a.recompute_ff,
        jepa_weight=a.jepa_weight, ema_decay=a.ema_decay,
        predictor_dim=a.predictor_dim, context_mask_prob=a.context_mask_prob,
        context_fraction=a.context_fraction,
        context_len=context_len, horizons=horizons,
    )

    model = NaNGenesis(a.scale)
    payload = None
    if a.parent or a.resume:
        payload = torch.load(a.resume or a.parent, map_location="cpu", weights_only=True)
        weights = payload.get("weights", payload.get("state_dict"))
        if weights is None:
            raise ValueError("parent checkpoint has no weights/state_dict")
        model.load_state_dict(weights, strict=True)
        saved_scale = payload.get("metadata", {}).get("scale")
        if saved_scale is not None and saved_scale != a.scale:
            raise ValueError(f"parent scale {saved_scale} does not match {a.scale}")

    probe = stream.block(0, torch.device("cpu"))[:1]
    native_ref, native_checks = verify(model, probe)
    model.to(device)
    # Configure the selected solve backend before probing/copying, but delay
    # FF recompute wrappers until after the target trunk has been deep-copied.
    configure(model, a.backend, False)
    fp, fp_checks = verify(model, probe.to(device))
    fp_delta = float((fp - native_ref).abs().max())
    if fp_delta >= 0.005:
        raise AssertionError(f"CPU/device FP32 parity failed: {fp_delta}")

    # Copy the target trunk while every Linear still has its native forward.
    # The online BF16 precision wrapper is intentionally applied only after
    # this copy, so its closures can never capture the online model. The EMA
    # target remains FP32 for stable latent targets.
    with torch.no_grad():
        _, _, _, latent_probe, _ = model(probe.to(device), None)
    latent_dim = int(latent_probe.shape[-1])
    target_model, jepa = build_jepa(
        model, latent_dim, a.predictor_dim, horizons, a.context_mask_prob
    )
    target_model.to(device).eval().requires_grad_(False)
    jepa.to(device).train()
    # Install recompute closures independently so the EMA target's wrappers
    # capture target modules, never the online trunk's FF modules.
    configure(model, a.backend, a.recompute_ff)
    configure(target_model, a.backend, a.recompute_ff)

    if a.precision == "bf16-linear":
        dense_bf16(model)
    active, active_checks = verify(model, probe.to(device))
    active_delta = float((active - native_ref).abs().max())
    if active_delta >= (0.25 if a.precision == "bf16-linear" else 0.005):
        raise AssertionError(f"active precision parity failed: {active_delta}")
    causal_delta = _context_prefix_check(model, probe.to(device), context_len)

    native_optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, foreach=False)
    projector_parameters = list(jepa.online_projector.parameters())
    predictor_parameters = (list(jepa.predictor.parameters())
                            + [jepa.horizon_embed, jepa.offset_embed])
    # Separate clipping prevents predictor-fit gradients from shrinking the
    # representation projector's trunk-shaping update.
    jepa_optimizer = torch.optim.AdamW([
        {"params": projector_parameters},
        {"params": predictor_parameters},
    ], lr=0.0003, weight_decay=0.01, foreach=False)
    bank_parameter = next((p for name, p in model.named_parameters()
                           if "banks.0.qkv.weight" in name), None)
    if bank_parameter is None:
        raise RuntimeError("cannot locate native first-bank QKV parameter for JEPA gradient gate")
    state = target_state = None
    cursor = 0
    history = []
    ar_history = []
    jepa_history = []
    parent_bits = 0
    if payload is not None:
        if "optimizer" in payload:
            native_optimizer.load_state_dict(payload["optimizer"])
        pm = payload.get("metadata", {})
        parent_bits = int(pm.get("cumulative_training_bits",
                                 pm.get("training_bits", 0) + pm.get("parent", {}).get("training_bits", 0)))
        if a.resume:
            if pm != meta:
                raise ValueError("resume metadata does not match this JEPA run configuration")
            if "jepa" not in payload or "target_encoder" not in payload:
                raise ValueError("resume checkpoint lacks JEPA state")
            jepa.load_state_dict(payload["jepa"], strict=True)
            target_model.load_state_dict(payload["target_encoder"], strict=True)
            if "jepa_optimizer" in payload:
                jepa_optimizer.load_state_dict(payload["jepa_optimizer"])
            state = _move(payload["state"], device)
            target_state = _move(payload["target_state"], device)
            cursor = int(payload["step"])
            history = payload.get("history", [])
            ar_history = payload.get("ar_history", history.copy())
            jepa_history = payload.get("jepa_history", [])
            parent_bits = int(payload.get("parent_bits", parent_bits))
            torch.set_rng_state(payload["rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(payload["cuda_rng"])
        del payload

    before = evaluate(model, valid, device)
    model.train()
    sync(device)
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def checkpoint():
        path = Path(a.checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(dict(
            weights=cpu(model.state_dict()),
            optimizer=cpu(native_optimizer.state_dict()),
            jepa=cpu(jepa.state_dict()),
            target_encoder=cpu(target_model.state_dict()),
            jepa_optimizer=cpu(jepa_optimizer.state_dict()),
            state=cpu(state), target_state=cpu(target_state),
            metadata=meta, step=cursor, history=history,
            ar_history=ar_history, jepa_history=jepa_history,
            parent_bits=parent_bits,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        ), tmp)
        os.replace(tmp, path)

    model.train()
    target_model.eval()
    jepa.train()
    last_metrics = {}
    while cursor < a.steps:
        bits = stream.block(cursor, device)
        # Online trunk: unchanged native AR path and original auxiliary law.
        native_logp, state, extra, online_k, _ = model(bits, state)
        bit_nll = -native_logp.gather(-1, bits[..., None]).mean()
        aux = extra[1].gather(
            -1, bits[:, None, :, None].expand(-1, extra[1].shape[1], -1, -1)
        ).mean()
        ar_loss = 2.0 * bit_nll - 0.25 * aux

        # Auxiliary targets are the actual future bits, never a learned
        # representation. The context ends strictly before these labels.
        context_k = online_k[:, :context_len]
        future_bits = bits[:, context_len:]
        jepa_loss, jepa_metrics = jepa(context_k, future_bits, context_len)
        if not torch.isfinite(jepa_loss):
            raise FloatingPointError("non-finite JEPA objective")
        total_loss = ar_loss + a.jepa_weight * jepa_loss

        # Isolate gradients at the shared latent tap on diagnostic steps.
        # Predictor fitting is detached from online_k by construction.
        jepa_k_grad_norm = ar_k_grad_norm = jepa_ar_cosine = bank_grad_norm = 0.0
        if cursor % 16 == 0:
            if not online_k.requires_grad:
                raise AssertionError("AR-forecast latent tap is detached from the trunk")
            gj = torch.autograd.grad(jepa_loss, online_k, retain_graph=True,
                                     allow_unused=True)[0]
            ga = torch.autograd.grad(ar_loss, online_k, retain_graph=True,
                                     allow_unused=True)[0]
            gb = torch.autograd.grad(jepa_loss, bank_parameter, retain_graph=True,
                                     allow_unused=True)[0]
            if gj is None or float(gj.norm()) == 0.0:
                raise AssertionError("future-bit objective has no gradient at online k")
            if gb is None or not torch.isfinite(gb).all() or float(gb.norm()) == 0.0:
                raise AssertionError("future-bit objective does not reach native bank QKV weights")
            jepa_k_grad_norm = float(gj.norm())
            bank_grad_norm = float(gb.norm())
            ar_k_grad_norm = 0.0 if ga is None else float(ga.norm())
            if ga is not None and jepa_k_grad_norm > 0 and ar_k_grad_norm > 0:
                jepa_ar_cosine = float((gj * ga).sum() /
                                       (gj.norm() * ga.norm()).clamp_min(1e-12))

        native_optimizer.zero_grad(set_to_none=True)
        jepa_optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        native_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        projector_norm = torch.nn.utils.clip_grad_norm_(
            projector_parameters, 1.0, error_if_nonfinite=True
        )
        predictor_norm = torch.nn.utils.clip_grad_norm_(
            predictor_parameters, 1.0, error_if_nonfinite=True
        )
        jepa_norm = max(float(projector_norm), float(predictor_norm))
        native_optimizer.step()
        jepa_optimizer.step()
        decay = _ema_decay(a.ema_decay, cursor + 1, a.steps)
        ema_update(target_model, model, decay)
        state = detach(state)
        target_state = detach(target_state)
        cursor += 1

        ar_bpb = float(bit_nll.detach() * (8.0 / math.log(2.0)))
        jepa_value = float(jepa_loss.detach())
        history.append(ar_bpb)
        ar_history.append(ar_bpb)
        jepa_history.append(jepa_value)
        last_metrics = {k: float(v) for k, v in jepa_metrics.items()
                        if torch.is_tensor(v) and v.numel() == 1}
        if cursor % 16 == 0 or cursor == 1:
            print("TRAIN", cursor, "AR_BPB", ar_bpb,
                  "JEPA", jepa_value, "TRUNK_JEPA", last_metrics.get("trunk_loss"),
                  "PRED_FIT", last_metrics.get("predictor_loss"),
                  "FORECAST_ACC", last_metrics.get("forecast_accuracy"),
                  "FORECAST_BRIER", last_metrics.get("forecast_brier"),
                  "K_GRAD", jepa_k_grad_norm, "BANK_QKV_GRAD", bank_grad_norm,
                  "AR_K_GRAD", ar_k_grad_norm,
                  "JEPA_AR_COS", jepa_ar_cosine,
                  "MODEL_GRAD", float(native_norm),
                  "PROJECTOR_GRAD", float(projector_norm),
                  "PREDICTOR_GRAD", float(predictor_norm),
                  flush=True)
        if cursor % a.save_every == 0 or cursor == a.steps:
            checkpoint()

    sync(device)
    elapsed = time.monotonic() - started
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    after = evaluate(model, valid, device)
    _, post_checks = verify(model, probe.to(device))
    report = dict(
        args=vars(a), metadata=meta, parameters=PARAMETERS[a.scale],
        jepa_trainable_parameters=sum(p.numel() for p in jepa.trainable_parameters()),
        target_encoder_parameters=sum(p.numel() for p in target_model.parameters()),
        latent_dim=latent_dim, parent_bits=parent_bits,
        lifetime_bits=parent_bits + cursor * a.batch * a.chunk,
        steps=cursor, native_reference=native_checks,
        fp32_device_checks=fp_checks, fp32_max_logp_delta=fp_delta,
        active_checks=active_checks, active_max_logp_delta=active_delta,
        context_future_leak_max_delta=causal_delta,
        post_training_checks=post_checks,
        before=before, after=after, seconds=elapsed,
        bits_per_second=cursor * a.batch * a.chunk / max(elapsed, 1e-9),
        cuda_peak_allocated_bytes=peak,
        ema_final_decay=_ema_decay(a.ema_decay, cursor, a.steps),
        final_jepa_metrics=last_metrics,
        mean_jepa_loss=sum(jepa_history) / max(1, len(jepa_history)),
        final_jepa_projector_grad_norm=float(projector_norm),
        final_jepa_predictor_grad_norm=float(predictor_norm),
        final_jepa_k_grad_norm=jepa_k_grad_norm,
        final_jepa_bank_qkv_grad_norm=bank_grad_norm,
        final_ar_k_grad_norm=ar_k_grad_norm,
        final_jepa_ar_gradient_cosine=jepa_ar_cosine,
        mean_ar_bpb=sum(ar_history) / max(1, len(ar_history)),
        torch_version=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        checkpoint_bytes=Path(a.checkpoint).stat().st_size,
        history=history, jepa_history=jepa_history,
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, allow_nan=False))
    print("DONE", json.dumps({k: v for k, v in report.items()
                              if k not in ("history", "jepa_history")}), flush=True)


if __name__ == "__main__":
    main()
