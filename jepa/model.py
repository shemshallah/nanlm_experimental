"""Alternating, contrastive multi-scale JEPA for the existing NaNLM trunk.

The predictor is fitted on detached online features. The trunk is then shaped
through the same predictor with predictor parameters held constant for that
gradient path. Per-example cross-batch contrast prevents a horizon-only or
constant predictor from satisfying the objective.
"""
from __future__ import annotations

import copy
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


def _summary(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3 or x.shape[1] < 4:
        raise ValueError("latent segment must be [batch,time,dim] with time >= 4")
    t = x.shape[1]
    return torch.cat((x.mean(1), x[:, t // 2:].mean(1),
                      x[:, (3 * t) // 4:].mean(1), x[:, -1]), -1)


def _mask_context(x: torch.Tensor, probability: float) -> torch.Tensor:
    if probability <= 0:
        return x
    keep = torch.rand(x.shape[0], x.shape[1], 1, device=x.device) >= probability
    empty = ~keep.any(dim=1, keepdim=True)
    if empty.any():
        keep.scatter_(1, torch.randint(x.shape[1], (x.shape[0], 1, 1),
                                      device=x.device), True)
    return x * keep.to(x.dtype) / (1.0 - probability)


def _relation_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred @ pred.transpose(1, 2)
    t = target @ target.transpose(1, 2)
    n = p.shape[-1]
    mask = ~torch.eye(n, dtype=torch.bool, device=p.device)
    return (p[:, mask] - t[:, mask]).square().mean()


def _cross_batch_loss(pred: torch.Tensor, target: torch.Tensor,
                      temperature: float) -> torch.Tensor:
    """Each sequence must identify its own future, not a shared horizon mean."""
    batch, tasks, _ = pred.shape
    if batch < 2:
        return pred.new_zeros(())
    losses = []
    labels = torch.arange(batch, device=pred.device)
    for task in range(tasks):
        logits = pred[:, task] @ target[:, task].T / temperature
        losses.append(F.cross_entropy(logits, labels))
    return torch.stack(losses).mean()


class MultiScaleJEPA(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        predictor_dim: int = 64,
        horizons: Iterable[int] = (8, 16, 32, 64, 128),
        context_mask_prob: float = 0.15,
        contrastive_temperature: float = 0.07,
    ):
        super().__init__()
        horizons = tuple(sorted(set(int(h) for h in horizons)))
        if latent_dim <= 0 or predictor_dim < 32:
            raise ValueError("invalid JEPA dimensions")
        if len(horizons) < 2 or horizons[0] < 4:
            raise ValueError("JEPA needs at least two horizons, each >= 4")
        if not 0 <= context_mask_prob < 1 or contrastive_temperature <= 0:
            raise ValueError("invalid masking probability or contrastive temperature")
        self.latent_dim = int(latent_dim)
        self.predictor_dim = int(predictor_dim)
        self.horizons = horizons
        self.context_mask_prob = float(context_mask_prob)
        self.contrastive_temperature = float(contrastive_temperature)

        self.online_projector = nn.Sequential(
            nn.LayerNorm(4 * latent_dim),
            nn.Linear(4 * latent_dim, predictor_dim),
            nn.LayerNorm(predictor_dim),
        )
        self.target_projector = copy.deepcopy(self.online_projector)
        self.target_projector.requires_grad_(False)

        self.horizon_embed = nn.Parameter(torch.randn(len(horizons), predictor_dim) * 0.02)
        self.offset_embed = nn.Parameter(torch.randn(2, predictor_dim) * 0.02)
        rank = max(8, predictor_dim // 4)
        self.predictor = nn.Sequential(
            nn.LayerNorm(predictor_dim),
            nn.Linear(predictor_dim, rank),
            nn.GELU(),
            nn.Linear(rank, predictor_dim),
        )

    def trainable_parameters(self):
        return [p for n, p in self.named_parameters()
                if p.requires_grad and not n.startswith("target_projector.")]

    def _predict_fixed(self, x: torch.Tensor) -> torch.Tensor:
        """Predictor forward with constant weights but full input derivatives."""
        ln, fc1, gelu, fc2 = self.predictor
        h = F.layer_norm(x, ln.normalized_shape, ln.weight.detach(),
                         ln.bias.detach(), ln.eps)
        h = F.linear(h, fc1.weight.detach(), fc1.bias.detach())
        h = F.gelu(h)
        return F.linear(h, fc2.weight.detach(), fc2.bias.detach())

    def forward(self, context_latents: torch.Tensor, target_latents: torch.Tensor,
                context_len: int | None = None):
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

        ctx = context_latents.float()
        if self.training:
            ctx = _mask_context(ctx, self.context_mask_prob)
        context = self.online_projector(_summary(ctx))

        targets, task_ids = [], []
        for hi, horizon in enumerate(self.horizons):
            starts = (0,) if horizon == future_len else (0, future_len - horizon)
            for start in starts:
                with torch.no_grad():
                    target = self.target_projector(
                        _summary(target_latents[:, start:start + horizon].float()))
                targets.append(target)
                task_ids.append((hi, start))
        target_raw = torch.stack(targets, 1)
        target = F.normalize(target_raw.float(), dim=-1, eps=1e-6)

        # Predictor update: detached trunk representation, trainable predictor.
        fit_conditioned = torch.stack([
            context.detach() + self.horizon_embed[hi] + self.offset_embed[oi]
            for (hi, _), oi in zip(task_ids, [0 if j % 2 == 0 else 1
                                               for j in range(len(task_ids))])
        ], dim=1)
        fit_raw = fit_conditioned + self.predictor(fit_conditioned)

        # Trunk update: predictor and task embeddings are constants. Gradients
        # must pass through its input and online projector into the live trunk.
        fixed_conditioned = torch.stack([
            context + self.horizon_embed[hi].detach() + self.offset_embed[oi].detach()
            for (hi, _), oi in zip(task_ids, [0 if j % 2 == 0 else 1
                                               for j in range(len(task_ids))])
        ], dim=1)
        trunk_raw = fixed_conditioned + self._predict_fixed(fixed_conditioned)

        fit = F.normalize(fit_raw.float(), dim=-1, eps=1e-6)
        pred = F.normalize(trunk_raw.float(), dim=-1, eps=1e-6)
        fit_inv = (2.0 - 2.0 * (fit * target).sum(-1)).mean()
        trunk_inv = (2.0 - 2.0 * (pred * target).sum(-1)).mean()
        fit_rel = _relation_loss(fit, target)
        trunk_rel = _relation_loss(pred, target)
        fit_nce = _cross_batch_loss(fit, target, self.contrastive_temperature)
        trunk_nce = _cross_batch_loss(pred, target, self.contrastive_temperature)

        predictor_loss = fit_inv + 0.25 * fit_rel + 0.20 * fit_nce
        trunk_loss = trunk_inv + 0.25 * trunk_rel + 0.20 * trunk_nce
        total = predictor_loss + trunk_loss
        metrics = {
            "loss": total.detach(),
            "predictor_loss": predictor_loss.detach(),
            "trunk_loss": trunk_loss.detach(),
            "invariance": trunk_inv.detach(),
            "relation": trunk_rel.detach(),
            "contrastive": trunk_nce.detach(),
            "predictor_invariance": fit_inv.detach(),
            "predictor_contrastive": fit_nce.detach(),
            "tasks": len(task_ids),
            "contrastive_active": int(context.shape[0] >= 2),
            "target_std": target_raw.detach().std(unbiased=False),
            "online_context_std": context.detach().std(unbiased=False),
        }
        return total, metrics


def build_jepa(online_encoder: nn.Module, latent_dim: int,
               predictor_dim: int = 64,
               horizons: Iterable[int] = (8, 16, 32, 64, 128),
               context_mask_prob: float = 0.15):
    target_encoder = copy.deepcopy(online_encoder).eval()
    target_encoder.requires_grad_(False)
    jepa = MultiScaleJEPA(latent_dim, predictor_dim, horizons,
                          context_mask_prob=context_mask_prob)
    return target_encoder, jepa


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, decay: float) -> None:
    if not 0 <= decay < 1:
        raise ValueError("EMA decay must be in [0,1)")
    online_params = dict(online.named_parameters())
    for name, tp in target.named_parameters():
        tp.mul_(decay).add_(online_params[name].detach(), alpha=1 - decay)
    online_buffers = dict(online.named_buffers())
    for name, tb in target.named_buffers():
        src = online_buffers[name].detach()
        if tb.is_floating_point():
            tb.mul_(decay).add_(src, alpha=1 - decay)
        else:
            tb.copy_(src)
