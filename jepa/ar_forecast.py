"""AR-grounded dense multi-horizon predictive objective for NaNLM.

A context representation forecasts the entire future bit trajectory. Prefix
losses at multiple horizons make the supervision dense and task-aligned.
Predictor fitting and trunk shaping use independent gradient routes.
"""
from __future__ import annotations
from typing import Iterable
import torch
from torch import nn
from torch.nn import functional as F


def _summary(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3 or x.shape[1] < 4:
        raise ValueError("context latents must be [B,T,D], T >= 4")
    t=x.shape[1]
    return torch.cat((x.mean(1), x[:,t//2:].mean(1),
                      x[:,(3*t)//4:].mean(1), x[:,-1]),-1)


class ARForecastJEPA(nn.Module):
    """Forecast every future bit from the strictly-past NaNLM latent state."""
    def __init__(self, latent_dim: int, predictor_dim: int=64,
                 horizons: Iterable[int]=(8,16,32,64,128)):
        super().__init__()
        hs=tuple(sorted(set(int(h) for h in horizons)))
        if latent_dim<=0 or predictor_dim<16 or len(hs)<2 or hs[0]<1:
            raise ValueError("invalid AR-forecast dimensions/horizons")
        self.latent_dim=int(latent_dim); self.predictor_dim=int(predictor_dim)
        self.horizons=hs
        self.online_projector=nn.Sequential(
            nn.LayerNorm(4*latent_dim),
            nn.Linear(4*latent_dim,predictor_dim),
            nn.GELU(),
            nn.LayerNorm(predictor_dim),
        )
        self.position_embed=nn.Parameter(torch.randn(max(hs),predictor_dim)*.02)
        rank=max(8,predictor_dim//4)
        self.predictor=nn.Sequential(
            nn.LayerNorm(predictor_dim),
            nn.Linear(predictor_dim,rank),nn.GELU(),
            nn.Linear(rank,1),
        )

    def trainable_parameters(self):
        return list(self.parameters())

    def _predict_fixed(self,x):
        ln,fc1,gelu,fc2=self.predictor
        h=F.layer_norm(x,ln.normalized_shape,ln.weight.detach(),ln.bias.detach(),ln.eps)
        h=F.linear(h,fc1.weight.detach(),fc1.bias.detach())
        h=F.gelu(h)
        return F.linear(h,fc2.weight.detach(),fc2.bias.detach()).squeeze(-1)

    def _multiscale_loss(self,logits,labels):
        per_bit=F.binary_cross_entropy_with_logits(logits,labels,reduction="none")
        losses=[per_bit[:,:h].mean() for h in self.horizons]
        return torch.stack(losses).mean(),per_bit

    def forward(self, context_latents: torch.Tensor, future_bits: torch.Tensor,
                context_len: int|None=None):
        if context_latents.ndim!=3 or context_latents.shape[-1]!=self.latent_dim:
            raise ValueError("context latents must be [B,T,latent_dim]")
        if future_bits.ndim!=2 or future_bits.shape[0]!=context_latents.shape[0]:
            raise ValueError("future_bits must be [B,F]")
        if context_len is not None and context_len!=context_latents.shape[1]:
            raise ValueError("context_len must match context_latents")
        horizon=max(self.horizons)
        if future_bits.shape[1]<horizon:
            raise ValueError("future region shorter than largest forecast horizon")
        if not torch.all((future_bits==0)|(future_bits==1)):
            raise ValueError("future targets must be binary")
        labels=future_bits[:,:horizon].float()
        context=self.online_projector(_summary(context_latents.float()))
        conditioned=context[:,None,:]+self.position_embed[None,:,:]
        # Predictor fitting sees detached trunk features.
        fit_logits=self.predictor(conditioned.detach()).squeeze(-1)
        # Frozen predictor weights still transmit gradients through context.
        trunk_logits=self._predict_fixed(conditioned)
        fit_loss,_=self._multiscale_loss(fit_logits,labels)
        trunk_loss,per_bit=self._multiscale_loss(trunk_logits,labels)
        total=fit_loss+trunk_loss
        metrics={
            "loss":total.detach(),"predictor_loss":fit_loss.detach(),
            "trunk_loss":trunk_loss.detach(),
            "forecast_accuracy":((trunk_logits.detach()>0)==labels.bool()).float().mean(),
            "forecast_brier":(torch.sigmoid(trunk_logits.detach())-labels).square().mean(),
            "tasks":horizon,
        }
        for h in self.horizons:
            metrics[f"forecast_loss_{h}"]=per_bit[:,:h].mean().detach()
        return total,metrics


def build_jepa(online_encoder: nn.Module, latent_dim: int,
               predictor_dim: int=64,
               horizons: Iterable[int]=(8,16,32,64,128),
               context_mask_prob: float=0.0):
    # Compatibility factory: actual future bits replace learned EMA targets.
    return nn.Identity(), ARForecastJEPA(latent_dim,predictor_dim,horizons)
