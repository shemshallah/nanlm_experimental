"""Transport-only bounded native-logit fusion.

This module contains no JEPA code or latent-state dependencies. It learns a
small, bounded correction from the three repaired causal transport shells.
The exact-zero initialization leaves the native law unchanged until trained.
"""
import torch
from torch import nn
from torch.nn import functional as F


class TransportByteFusion(nn.Module):
    """Bounded native-logit fusion over repaired disjoint transport laws."""

    def __init__(self, max_gain: float = 0.25):
        super().__init__()
        if not 0.0 < max_gain <= 1.0:
            raise ValueError("max_gain must be in (0,1]")
        self.max_gain = float(max_gain)
        self.shell_logits = nn.Parameter(torch.zeros(3))
        self.gain_logit = nn.Parameter(torch.zeros(()))

    def forward(self, native_logp: torch.Tensor, transport_features: torch.Tensor):
        if native_logp.shape[-1] != 2 or transport_features.shape != native_logp.shape[:-1] + (3, 3):
            raise ValueError("expected native [B,T,2] and transport [B,T,3,3]")
        native_logit = native_logp[..., 1] - native_logp[..., 0]
        retrieved_logits = transport_features[..., 0]
        support = torch.expm1((transport_features[..., 1] * 16.0).clamp(0.0, 20.0))
        weights = torch.softmax(
            self.shell_logits.view(*([1] * (support.ndim - 1)), 3)
            + torch.log1p(support), dim=-1
        )
        retrieved = (weights * retrieved_logits).sum(-1)
        confidence = 1.0 - torch.exp(-support.sum(-1) / 4.0)
        gain = self.max_gain * self.gain_logit.tanh()
        corrected = native_logit + gain * confidence * torch.tanh(retrieved - native_logit)
        out = native_logp + torch.stack((
            F.logsigmoid(-corrected) - F.logsigmoid(-native_logit),
            F.logsigmoid(corrected) - F.logsigmoid(native_logit),
        ), -1)
        return out, {
            "gain": gain.detach(),
            "mean_confidence": confidence.detach().mean(),
            "shell_weights": weights.detach().mean(tuple(range(weights.ndim - 1))),
        }


def self_test():
    torch.manual_seed(7)
    fusion = TransportByteFusion()
    native = torch.log_softmax(torch.randn(2, 17, 2), dim=-1)
    features = torch.randn(2, 17, 3, 3)
    features[..., 1] = torch.rand(2, 17, 3)
    out, stats = fusion(native, features)
    assert torch.equal(out, native), "zero-gain transport fusion must be exact identity"
    loss = -out[..., 1].mean()
    loss.backward()
    assert fusion.gain_logit.grad is not None and torch.isfinite(fusion.gain_logit.grad)
    with torch.no_grad():
        fusion.gain_logit.fill_(0.5)
    changed, stats = fusion(native, features)
    assert torch.isfinite(changed).all()
    assert torch.allclose(changed.exp().sum(-1), torch.ones_like(changed[..., 0]), atol=1e-6)
    print("TRANSPORT_BYTE_FUSION_SELF_TEST_PASS", float(stats["gain"]))


if __name__ == "__main__":
    self_test()
