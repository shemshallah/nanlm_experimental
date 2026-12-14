"""AR-grounded predictive JEPA for NaNLM.

The auxiliary task predicts actual future bits from the live causal trunk
representation. It does not regress one learned latent against another.
Predictor fitting and trunk shaping use separate gradient routes.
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
    """Multi-horizon next-bit forecasting from a strictly-past latent context."""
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
        self.horizon_embed=nn.Parameter(torch.randn(len(hs),predictor_dim)*.02)
        self.offset_embed=nn.Parameter(torch.randn(2,predictor_dim)*.02)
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

    def forward(self, context_latents: torch.Tensor, future_bits: torch.Tensor,
                context_len: int|None=None):
        if context_latents.ndim!=3 or context_latents.shape[-1]!=self.latent_dim:
            raise ValueError("context latents must be [B,T,latent_dim]")
        if future_bits.ndim!=2 or future_bits.shape[0]!=context_latents.shape[0]:
            raise ValueError("future_bits must be [B,F]")
        if context_len is not None and context_len!=context_latents.shape[1]:
            raise ValueError("context_len must match context_latents")
        if future_bits.shape[1]<max(self.horizons):
            raise ValueError("future region shorter than largest forecast horizon")
        if not torch.all((future_bits==0)|(future_bits==1)):
            raise ValueError("future targets must be binary")
        context=self.online_projector(_summary(context_latents.float()))
        tasks=[]
        for hi,h in enumerate(self.horizons):
            # Two distinct future anchors per scale: near and far.
            positions=(h-1, future_bits.shape[1]-h)
            for oi,pos in enumerate(positions):
                tasks.append((hi,oi,pos))
        cond=torch.stack([context+self.horizon_embed[hi]+self.offset_embed[oi]
                          for hi,oi,_ in tasks],1)
        labels=torch.stack([future_bits[:,pos] for _,_,pos in tasks],1).float()
        # Predictor fitting cannot update the trunk/projector.
        fit_logits=self.predictor(cond.detach()).squeeze(-1)
        # Trunk shaping sees fixed predictor weights, but gradients flow through
        # its input and the online projector into the native bank activations.
        trunk_logits=self._predict_fixed(cond)
        fit_loss=F.binary_cross_entropy_with_logits(fit_logits,labels)
        trunk_loss=F.binary_cross_entropy_with_logits(trunk_logits,labels)
        total=fit_loss+trunk_loss
        metrics={
            "loss":total.detach(),"predictor_loss":fit_loss.detach(),
            "trunk_loss":trunk_loss.detach(),
            "forecast_accuracy":((trunk_logits.detach()>0)==labels.bool()).float().mean(),
            "forecast_brier":(torch.sigmoid(trunk_logits.detach())-labels).square().mean(),
            "tasks":len(tasks),
        }
        return total,metrics


def build_jepa(online_encoder: nn.Module, latent_dim: int,
               predictor_dim: int=64,
               horizons: Iterable[int]=(8,16,32,64,128),
               context_mask_prob: float=0.0):
    # Kept as a compatibility factory for the trainer; there is no EMA latent
    # target encoder because the supervision is the observed future bit stream.
    return nn.Identity(), ARForecastJEPA(latent_dim,predictor_dim,horizons)


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, decay: float) -> None:
    # Compatibility helper retained for old imports/checkpoints.
    if not 0<=decay<1: raise ValueError("EMA decay must be in [0,1)")
    if not dict(target.named_parameters()) and not dict(online.named_parameters()):
        return
    online_params=dict(online.named_parameters())
    for name,tp in target.named_parameters():
        tp.mul_(decay).add_(online_params[name].detach(),alpha=1-decay)
