"""Symbiotic v3.68 transport-integrity signals for robust arbitration.

Uses only transport features available at prediction time: retrieval
support and agreement among the three retrieval horizons.
It emits bounded per-expert logit adjustments. No target labels or
validation outcomes enter this gate.
"""
from __future__ import annotations
import torch


def transport_integrity_bias(features, expert_names, strength=0.35):
    """Return [B,T,E] bounded logit biases for transport experts.

    The features tensor is the v3.65 [B,T,3,3] tensor:
    horizon x (retrieval log-odds, normalized log-support, reserved feature). The
    third channel is currently zero because the distribution is normalized;
    do not treat it as a count or coverage signal.
    """
    if features.ndim != 4 or features.shape[-2:] != (3, 3):
        raise ValueError("transport features must have shape [B,T,3,3]")
    if strength < 0 or strength > 2:
        raise ValueError("strength must be in [0,2]")
    f = features.detach().float()
    odds, support = f[..., 0], f[..., 1]
    center = odds.mean(dim=-1, keepdim=True)
    dispersion = (odds - center).abs().mean(dim=-1)
    agreement = torch.exp(-dispersion / 4.0).clamp(0.0, 1.0)
    horizon_support = torch.sigmoid(3.0 * support)
    quality = horizon_support * agreement.unsqueeze(-1)
    aggregate = quality.mean(dim=-1)
    out = torch.zeros((*features.shape[:2], len(expert_names)),
                      dtype=torch.float32, device=features.device)
    for i, name in enumerate(expert_names):
        if name == "transport_short":
            score = quality[..., 0]
        elif name == "transport_mid":
            score = quality[..., 1]
        elif name == "transport_long":
            score = quality[..., 2]
        elif name == "transport365":
            score = aggregate
        else:
            continue
        out[..., i] = strength * (score - 0.5)
    return out


def operator_check():
    names = ("contextual3", "transport_short", "transport_mid",
             "transport_long", "transport365")
    clean = torch.zeros(2, 64, 3, 3)
    clean[..., 0] = 0.1
    clean[..., 1] = 0.25  # log1p(match_count) / 16, plausible nonzero support
    clean[..., 2] = 0.0   # normalized distribution mass: log(1) / 16
    noisy = clean.clone()
    noisy[..., 1] = 0.0   # no exact suffix matches
    a = transport_integrity_bias(clean, names)
    b = transport_integrity_bias(noisy, names)
    assert a.shape == b.shape == (2, 64, len(names))
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert a.abs().max() <= 0.175001
    assert (a[..., 1:] > b[..., 1:]).all()
    # No-support retrieval should receive neutral rather than positive evidence.
    assert torch.allclose(b[..., 1:], torch.zeros_like(b[..., 1:]), atol=1e-7)
    # Disagreement between retrieval horizons must also reduce transport trust.
    disagree = clean.clone()
    disagree[..., 0, 0] = 8.0
    disagree[..., 2, 0] = -8.0
    d = transport_integrity_bias(disagree, names)
    assert (a[..., 1:] > d[..., 1:]).all()
    assert torch.equal(a[..., 0], torch.zeros_like(a[..., 0]))
    print("SYMBIOTIC368_INTEGRITY_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    operator_check()
