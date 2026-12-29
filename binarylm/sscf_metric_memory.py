"""Learned query/key metric for causal hidden-state kNN retrieval memory.

The raw 608-D canonical-base hidden state is projected to a compact normalized
key space by a small MLP trained with a differentiable in-batch kNN byte
prediction loss.  No transformer modules are used.  A compact key dimension
also allows much larger training-corpus datastores to fit in GPU memory.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MetricEncoder(nn.Module):
    def __init__(self, in_dim: int = 608, hidden: int = 512, out_dim: int = 128):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.out_dim = int(out_dim)
        self.fc1 = nn.Linear(self.in_dim, self.hidden)
        self.fc2 = nn.Linear(self.hidden, self.out_dim)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Normalize the raw hidden state first so the projection acts on the
        # same cosine geometry used by retrieval.
        x = F.normalize(h.float(), dim=-1)
        x = F.silu(self.fc1(x))
        z = self.fc2(x)
        return F.normalize(z.float(), dim=-1)


def inbatch_knn_loss(z: torch.Tensor, targets: torch.Tensor,
                     temperature: float = 0.07) -> torch.Tensor:
    """Differentiable in-batch kNN next-byte cross-entropy.

    z: [N, d] L2-normalized keys/queries from the same encoder.
    targets: [N] long next-byte labels.
    Each query retrieves all other batch entries with cosine softmax weights and
    predicts its target from the aggregated neighbor byte distribution.
    Queries whose target byte occurs nowhere else in the batch have zero
    gradient and are excluded from the mean.
    """
    z = F.normalize(z.float(), dim=-1)
    targets = targets.long()
    n = z.shape[0]
    if n < 2:
        return z.sum() * 0.0
    counts = torch.bincount(targets, minlength=256)
    has_pos = counts[targets] >= 2
    if not bool(has_pos.any()):
        return z.sum() * 0.0
    sims = (z @ z.t()) / max(float(temperature), 1e-4)
    sims = sims.masked_fill(torch.eye(n, dtype=torch.bool, device=z.device), -1e9)
    w = torch.softmax(sims, dim=-1)
    onehot = F.one_hot(targets, num_classes=256).float()
    probs = w @ onehot  # [N,256]
    p_true = probs[torch.arange(n, device=z.device), targets].clamp_min(1e-12)
    loss = -torch.log(p_true[has_pos])
    return loss.mean()


def project_hidden(encoder: MetricEncoder, hf: torch.Tensor, chunk: int = 131072):
    """Project flattened hidden states [N,608] -> [N,d] normalized float32."""
    outs = []
    n = hf.shape[0]
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        outs.append(encoder(hf[i:j]))
    return torch.cat(outs, 0) if outs else hf.new_zeros((0, encoder.out_dim))
