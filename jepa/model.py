"""Causal, multi-scale JEPA modules for the NaNLM binary predictor.

The NaNLM trunk remains the online autoregressive model. Its existing causal
latent 'k' is the shared representation. A frozen EMA copy of the trunk
encodes future target spans; a small online projector/predictor learns to
forecast those target embeddings at several scales. No target-side operation
is connected to the autoregressive probability path.
"""
from __future__ import annotations

import copy
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


def _summary(x: torch.Tensor) -> torch.Tensor:
    """Four-scale summary: whole, recent half, recent quarter, final state."""
    if x.ndim != 3 or x.shape[1] < 4:
        raise ValueError("latent segment must be [batch,time,dim] with time >= 4")
    t = x.shape[1]
    return torch.cat((
        x.mean(dim=1),
        x[:, t // 2 :].mean(dim=1),
        x[:, (3 * t) // 4 :].mean(dim=1),
        x[:, -1],
    ), dim=-1)


class MultiScaleJEPA(nn.Module):
    """Predict future NaNLM latent summaries, not future bits.

    Targets are nested temporal scales at both the beginning and end of the
    future region. The target projector is an EMA copy of the online projector.
    A cross-scale relation loss preserves geometry between predicted futures;
    VICReg-style variance/covariance terms discourage latent collapse.
    """

    def __init__(self, latent_dim: int, predictor_dim: int = 256,
                 horizons: Iterable[int] = (8, 16, 32, 64, 128)):
        super().__init__()
        horizons = tuple(sorted(set(int(h) for h in horizons)))
        if latent_dim <= 0 or predictor_dim < 32:
            raise ValueError("invalid JEPA dimensions")
        if len(horizons) < 2 or horizons[0] < 4 or any(h <= 0 for h in horizons):
            raise ValueError("JEPA needs at least two horizons, each >= 4")
        self.latent_dim = int(latent_dim)
        self.predictor_dim = int(predictor_dim)
        self.horizons = horizons
        self.online_projector = nn.Sequential(
            nn.LayerNorm(4 * latent_dim),
            nn.Linear(4 * latent_dim, predictor_dim),
            nn.GELU(),
            nn.Linear(predictor_dim, predictor_dim),
            nn.LayerNorm(predictor_dim),
        )
        self.target_projector = copy.deepcopy(self.online_projector)
        self.target_projector.requires_grad_(False)
        self.horizon_embed = nn.Parameter(torch.randn(len(horizons), predictor_dim) * 0.02)
        self.offset_embed = nn.Parameter(torch.randn(2, predictor_dim) * 0.02)
        self.predictor = nn.Sequential(
            nn.LayerNorm(3 * predictor_dim),
            nn.Linear(3 * predictor_dim, 2 * predictor_dim),
            nn.GELU(),
            nn.Linear(2 * predictor_dim, predictor_dim),
            nn.LayerNorm(predictor_dim),
        )

    def trainable_parameters(self):
        return [p for name, p in self.named_parameters()
                if p.requires_grad and not name.startswith("target_projector.")]

    def forward(self, context_latents: torch.Tensor,
                target_latents: torch.Tensor, context_len: int | None = None):
        if context_latents.ndim != 3 or target_latents.ndim != 3:
            raise ValueError("context and target latents must be [B,T,D]")
        if context_latents.shape[0] != target_latents.shape[0]:
            raise ValueError("context/target batch mismatch")
        if context_latents.shape[-1] != self.latent_dim or target_latents.shape[-1] != self.latent_dim:
            raise ValueError("latent width does not match JEPA configuration")
        if context_len is None:
            context_len = context_latents.shape[1]
        if context_len != context_latents.shape[1] or context_len < 4:
            raise ValueError("context_len must match the supplied context segment")
        future_len = target_latents.shape[1]
        if future_len < max(self.horizons):
            raise ValueError("future region is shorter than the largest JEPA horizon")

        context = self.online_projector(_summary(context_latents.float()))
        predictions, targets = [], []
        task_ids = []
        for hi, horizon in enumerate(self.horizons):
            starts = (0,) if horizon == future_len else (0, future_len - horizon)
            for oi, start in enumerate(starts):
                segment = target_latents[:, start : start + horizon].float()
                if segment.shape[1] != horizon:
                    raise RuntimeError("invalid JEPA target slice")
                with torch.no_grad():
                    target = self.target_projector(_summary(segment))
                cond = torch.cat((context,
                                  self.horizon_embed[hi].expand_as(context),
                                  self.offset_embed[oi].expand_as(context)), dim=-1)
                pred = self.predictor(cond)
                predictions.append(pred)
                targets.append(target)
                task_ids.append((horizon, start))

        pred_raw = torch.stack(predictions, dim=1)  # [B,tasks,D]
        target_raw = torch.stack(targets, dim=1)
        pred = F.normalize(pred_raw.float(), dim=-1, eps=1e-6)
        target = F.normalize(target_raw.float(), dim=-1, eps=1e-6)
        invariance = (2.0 - 2.0 * (pred * target).sum(-1)).mean()

        # Preserve the geometry between scales/offsets, not merely each
        # individual target direction.
        pred_rel = pred @ pred.transpose(1, 2)
        target_rel = target @ target.transpose(1, 2)
        n_tasks = pred_rel.shape[-1]
        offdiag = ~torch.eye(n_tasks, dtype=torch.bool, device=pred.device)
        relation = (pred_rel[:, offdiag] - target_rel[:, offdiag]).square().mean()

        # Apply the anti-collapse regularizer to the online predictions so it
        # has gradients. Target embeddings are stop-gradient by design; their
        # variance is reported separately as a diagnostic. With batch=1 the
        # multiple horizon/offset tasks still provide independent samples.
        samples = pred_raw.reshape(-1, self.predictor_dim)
        if samples.shape[0] > 1:
            std = torch.sqrt(samples.var(dim=0, unbiased=False) + 1e-4)
            variance = F.relu(1.0 - std).mean()
            centered = samples - samples.mean(dim=0, keepdim=True)
            cov = centered.T @ centered / max(1, samples.shape[0] - 1)
            cov = cov - torch.diag(torch.diagonal(cov))
            covariance = cov.square().sum() / self.predictor_dim
        else:
            variance = invariance.new_zeros(())
            covariance = invariance.new_zeros(())

        total = invariance + 0.25 * relation + 0.02 * variance + 0.001 * covariance
        metrics = {
            "loss": total,
            "invariance": invariance.detach(),
            "relation": relation.detach(),
            "variance": variance.detach(),
            "covariance": covariance.detach(),
            "tasks": len(task_ids),
            "target_std": target_raw.detach().std(unbiased=False),
        }
        return total, metrics


def build_jepa(online_encoder: nn.Module, latent_dim: int,
               predictor_dim: int = 256,
               horizons: Iterable[int] = (8, 16, 32, 64, 128)):
    """Create frozen EMA target trunk plus trainable JEPA predictor modules."""
    target_encoder = copy.deepcopy(online_encoder).eval()
    target_encoder.requires_grad_(False)
    jepa = MultiScaleJEPA(latent_dim, predictor_dim, horizons)
    return target_encoder, jepa


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, decay: float) -> None:
    """EMA floating parameters/buffers; copy discrete buffers exactly."""
    if not 0.0 <= decay < 1.0:
        raise ValueError("EMA decay must be in [0,1)")
    online_params = dict(online.named_parameters())
    for name, target_param in target.named_parameters():
        source = online_params[name]
        target_param.mul_(decay).add_(source.detach(), alpha=1.0 - decay)
    online_buffers = dict(online.named_buffers())
    for name, target_buffer in target.named_buffers():
        source = online_buffers[name].detach()
        if target_buffer.is_floating_point():
            target_buffer.mul_(decay).add_(source, alpha=1.0 - decay)
        else:
            target_buffer.copy_(source)
