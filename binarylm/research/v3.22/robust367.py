"""v3.67: prequential, shift-aware evidence arbitration.

Numba CPU kernel keeps the per-bit causal update out of Python. The
router consumes expert laws, owns only compact context reliability state,
and never copies or owns retrieval tables. Intended for T4 trunk + CPU
outer-evidence execution.
"""
from __future__ import annotations
import argparse
import math
import numpy as np
import torch
from numba import njit
from extended363 import ExtendedEvidence
from symbiotic368 import transport_integrity_bias
from symbiotic370 import integrity_features


@njit(cache=True)
def _kernel(p, y, g, c, n, code, clock, trusted, dynamic_bias,
            decay, context_strength, temperature, floor):
    B, T, E, _ = p.shape
    out = np.empty((B, T, 2), dtype=np.float32)
    weight_sum = np.zeros(E, dtype=np.float64)
    context_used = 0
    for t in range(T):
        for b in range(B):
            idx = code[b] & 255
            seen = n[b, idx]
            if seen > 0:
                context_used += 1
            shrink = seen / (seen + 16.0)
            mx = -1e30
            logits = np.empty(E, dtype=np.float64)
            for e in range(E):
                z = (g[b, e] + context_strength * shrink * c[b, idx, e]) / temperature + dynamic_bias[b, t, e]
                logits[e] = z
                if z > mx:
                    mx = z
            den = 0.0
            for e in range(E):
                logits[e] = math.exp(logits[e] - mx)
                den += logits[e]
            p0 = 0.0
            p1 = 0.0
            for e in range(E):
                w = (1.0 - floor) * logits[e] / den + floor / E
                weight_sum[e] += w
                p0 += w * p[b, t, e, 0]
                p1 += w * p[b, t, e, 1]
            p0 = min(1.0 - 1e-7, max(1e-7, p0))
            p1 = min(1.0 - 1e-7, max(1e-7, p1))
            norm = p0 + p1
            out[b, t, 0] = math.log(p0 / norm)
            out[b, t, 1] = math.log(p1 / norm)
            if trusted:
                target = y[b, t]
                scores = np.empty(E, dtype=np.float64)
                mean = 0.0
                for e in range(E):
                    prob = p[b, t, e, target]
                    score = math.log(max(1e-7, prob))
                    scores[e] = score
                    mean += score
                mean /= E
                for e in range(E):
                    rel = max(-4.0, min(4.0, scores[e] - mean))
                    g[b, e] = decay * g[b, e] + (1.0 - decay) * rel
                    c[b, idx, e] = decay * c[b, idx, e] + (1.0 - decay) * rel
                n[b, idx] += 1.0
                code[b] = ((code[b] << 1) | target) & 255
                clock[b] += 1
    return out, weight_sum, context_used


def initial_state(batch, experts):
    return {
        "global": np.zeros((batch, experts), dtype=np.float32),
        "context": np.zeros((batch, 256, experts), dtype=np.float32),
        "counts": np.zeros((batch, 256), dtype=np.float32),
        "code": np.zeros(batch, dtype=np.int64),
        "clock": np.zeros(batch, dtype=np.int64),
    }


@torch.no_grad()
def route(laws, targets, state=None, trusted=True, decay=0.97,
          context_strength=0.70, temperature=0.7, floor=0.01,
          prior_logits=None, dynamic_bias=None):
    """Fuse [B,T,E,2] log laws using causal prequential reliability."""
    if laws.ndim != 4 or laws.shape[-1] != 2:
        raise ValueError("laws must have shape [batch,time,experts,2]")
    bsz, steps, experts, _ = laws.shape
    if targets.shape != (bsz, steps):
        raise ValueError("targets must have shape [batch,time]")
    if not 0.0 < decay < 1.0 or temperature <= 0 or not 0 <= floor < 1:
        raise ValueError("invalid router hyperparameters")
    # Promoted defaults from the matched four-panel sweep:
    # temperature=0.7 + decay=0.97 beat temperature=0.7 alone
    # on all four panels; keep explicit overrides available for ablations.
    p = laws.float().softmax(-1).detach().cpu().numpy().astype(np.float32, copy=False)
    y = targets.detach().cpu().numpy().astype(np.int64, copy=False)
    fresh = state is None
    state = initial_state(bsz, experts) if fresh else state
    g = np.asarray(state["global"], dtype=np.float32).copy()
    if fresh and prior_logits is not None:
        prior = np.asarray(prior_logits, dtype=np.float32)
        if prior.shape != (experts,) or not np.isfinite(prior).all():
            raise ValueError("prior_logits must be a finite vector with one value per expert")
        g[:] = prior[None, :]
    c = np.asarray(state["context"], dtype=np.float32).copy()
    n = np.asarray(state["counts"], dtype=np.float32).copy()
    code = np.asarray(state["code"], dtype=np.int64).copy()
    clock = np.asarray(state["clock"], dtype=np.int64).copy()
    if g.shape != (bsz, experts) or c.shape != (bsz, 256, experts):
        raise ValueError("router state shape does not match batch/experts")
    if dynamic_bias is None:
        bias = np.zeros((bsz, steps, experts), dtype=np.float32)
    else:
        bias = np.asarray(dynamic_bias, dtype=np.float32)
        if bias.shape != (bsz, steps, experts) or not np.isfinite(bias).all():
            raise ValueError("dynamic_bias must be finite [batch,time,experts]")
    out, weight_sum, context_used = _kernel(
        p, y, g, c, n, code, clock, trusted, bias,
        decay, context_strength, temperature, floor)
    new_state = {"global": g, "context": c, "counts": n,
                 "code": code, "clock": clock}
    diag = {"mean_weights": (weight_sum / max(1, bsz * steps)).tolist(),
            "context_seen_fraction": context_used / max(1, bsz * steps),
            "positions": int(bsz * steps)}
    return torch.from_numpy(out).to(laws.device), new_state, diag


def operator_check():
    torch.manual_seed(36701)
    b, t, e = 2, 517, 4
    laws = torch.randn(b, t, e, 2).log_softmax(-1)
    x = torch.randint(0, 2, (b, t))
    whole, sw, _ = route(laws, x)
    a, s, _ = route(laws[:, :173], x[:, :173])
    z, sz, _ = route(laws[:, 173:], x[:, 173:], s)
    assert torch.equal(whole, torch.cat((a, z), 1))
    assert np.array_equal(sw["global"], sz["global"])
    assert np.array_equal(sw["context"], sz["context"])
    changed = x.clone(); changed[:, 200:] ^= 1
    other, _, _ = route(laws, changed)
    assert torch.equal(whole[:, :201], other[:, :201])
    _, sf, _ = route(laws, x, sw, trusted=False)
    assert np.array_equal(sf["global"], sw["global"])
    assert np.array_equal(sf["context"], sw["context"])
    assert np.array_equal(sf["counts"], sw["counts"])
    assert torch.allclose(whole.exp().sum(-1), torch.ones(b, t), atol=2e-6)
    clean = torch.zeros(1, 512, 3, 2)
    target = torch.zeros(1, 512, dtype=torch.long)
    clean[..., 0] = math.log(0.97); clean[..., 1] = math.log(0.03)
    clean[:, :, 1, 0] = math.log(0.995); clean[:, :, 1, 1] = math.log(0.005)
    clean[:, :, 2, 0] = math.log(0.60); clean[:, :, 2, 1] = math.log(0.40)
    shifted = clean.clone()
    shifted[:, 256:, 1, 0] = math.log(0.005)
    shifted[:, 256:, 1, 1] = math.log(0.995)
    _, st, _ = route(clean[:, :256], target[:, :256])
    _, _, diag = route(shifted[:, 256:], target[:, 256:], st)
    assert diag["mean_weights"][1] < 0.40, diag

    # Dynamic transport-integrity biases must preserve causal and chunked parity.
    bias = torch.randn(b, t, e) * 0.08
    biased, sb, _ = route(laws, x, dynamic_bias=bias)
    ba, sba, _ = route(laws[:, :173], x[:, :173], dynamic_bias=bias[:, :173])
    bz, sbz, _ = route(laws[:, 173:], x[:, 173:], sba,
                       dynamic_bias=bias[:, 173:])
    assert torch.equal(biased, torch.cat((ba, bz), 1))
    assert np.array_equal(sb["global"], sbz["global"])
    altered_bias = bias.clone()
    altered_bias[:, 200:] += 0.5
    changed_prefix, _, _ = route(laws, x, dynamic_bias=altered_bias)
    assert torch.equal(biased[:, :200], changed_prefix[:, :200])
    _, frozen_bias_state, _ = route(laws, x, sb, trusted=False,
                                    dynamic_bias=bias)
    assert np.array_equal(frozen_bias_state["global"], sb["global"])
    assert torch.allclose(biased.exp().sum(-1), torch.ones(b, t), atol=2e-6)
    print("ROUTER367_PREFLIGHT_PASS", diag, flush=True)
    print("ROUTER367_DYNAMIC_BIAS_CAUSAL_SPLIT_PASS", flush=True)
    return True

class RobustEvidence(torch.nn.Module):
    """Wrap any v3.63/v3.65 evidence stack without changing its experts."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.names = tuple(base.names) + ("robust367",)
        self.mode = "robust367"
        self.generated = False
        self.last_laws = {}
        self.last_router = None
        self.integrity_prior = None
        self.last_integrity_bad_probability = None
        self.integrity_enabled = True

    @torch.no_grad()
    def forward(self, x, s=None):
        base_state = None if s is None else s[:-1]
        router_state = None if s is None else s[-1]
        requested = self.mode
        self.base.generated = self.generated
        # Integrated transport sets its own underlying base to contextual3.
        if hasattr(self.base, "mode") and not hasattr(self.base, "transport"):
            self.base.mode = "contextual3"
        _, next_base = self.base(x, base_state)
        laws = dict(self.base.last_laws)
        keys = [k for k in self.base.names if k in laws]
        if not keys:
            raise RuntimeError("no expert laws were published by evidence stack")
        stacked = torch.stack([laws[k] for k in keys], dim=-2)
        prior = []
        for name in keys:
            if name == "contextual3":
                prior.append(1.0)
            elif name == "native":
                prior.append(0.30)
            elif name == "calibrated_large":
                prior.append(0.20)
            elif name.startswith("transport_"):
                prior.append(-0.25)
            else:
                prior.append(0.0)
        dynamic_bias = None
        transport_features = getattr(self.base, "last_transport_features", None)
        if transport_features is not None:
            dynamic_bias = transport_integrity_bias(
                transport_features, keys, strength=0.35
            )
            # Learned v3.72-integrity prior: trained on clean and synthetic
            # corrupted calibration spans, evaluated strictly pre-target.
            integrity_prior = getattr(self, "integrity_prior", None)
            required = ("native", "contextual3", "transport365")
            if self.integrity_enabled and integrity_prior is not None and all(name in laws for name in required):
                integrity_laws = torch.stack([laws[name] for name in required], dim=-2)
                evidence = integrity_features(integrity_laws, transport_features)
                learned_bias = integrity_prior(evidence)
                if "transport365" in keys:
                    idx = keys.index("transport365")
                    dynamic_bias[..., idx] = dynamic_bias[..., idx] + learned_bias
                self.last_integrity_bad_probability = integrity_prior.last_bad_probability
            else:
                self.last_integrity_bad_probability = None
        fused, next_router, diag = route(
            stacked, x, router_state, trusted=not self.generated,
            prior_logits=prior, dynamic_bias=dynamic_bias)
        self.last_laws = dict(laws)
        self.last_laws["robust367"] = fused
        self.last_router = {"experts": keys, **diag}
        if requested == "robust367":
            selected = fused
        elif requested in laws:
            selected = laws[requested]
        else:
            raise KeyError("unknown evidence mode: " + str(requested))
        return selected, (*next_base, next_router)


# Backward-compatible name for callers using the original adapter.
RobustExtendedEvidence = RobustEvidence


def wrapper_check():
    class ProbeBase(torch.nn.Module):
        names = ("native", "expert")
        def __init__(self):
            super().__init__()
            self.generated = False
            self.mode = "native"
            self.last_laws = {}
        def forward(self, x, state=None):
            count = 0 if state is None else state[0]
            logits = torch.zeros((*x.shape, 2), dtype=torch.float32)
            logits[..., 0] = 0.8
            logits[..., 1] = -0.8
            native = logits.log_softmax(-1)
            other = logits.flip(-1).log_softmax(-1)
            self.last_laws = {"native": native, "expert": other}
            return native, (count + 1,)
    base = ProbeBase()
    model = RobustEvidence(base)
    x = torch.randint(0, 2, (1, 64))
    first, state = model(x, None)
    assert len(state) == 2 and state[0] == 1
    second, state2 = model(x, state)
    assert len(state2) == 2 and state2[0] == 2
    frozen = state2[-1]
    model.generated = True
    _, state3 = model(x, state2)
    for key in ("global", "context", "counts", "code", "clock"):
        assert np.array_equal(frozen[key], state3[-1][key])
    assert torch.allclose(first.exp().sum(-1), torch.ones_like(x, dtype=torch.float32), atol=2e-6)
    assert torch.allclose(second.exp().sum(-1), torch.ones_like(x, dtype=torch.float32), atol=2e-6)
    print("ROUTER367_WRAPPER_STATE_PASS", flush=True)

    # Exercise the exact v3.65 Integrated -> v3.67 wrapper state contract.
    from transport365 import BASE, Fusion, Integrated, Transport
    raw = np.tile(np.frombuffer(b"causal transport memory ", dtype=np.uint8), 40)
    transport = Transport(raw)
    class TransportProbe(torch.nn.Module):
        names = BASE
        def __init__(self):
            super().__init__()
            self.generated = False
            self.mode = "contextual3"
            self.last_laws = {}
        def forward(self, bits, state=None):
            count = 0 if state is None else state[0]
            base_laws = {}
            for i, name in enumerate(self.names):
                logits = torch.zeros((*bits.shape, 2), dtype=torch.float32)
                logits[..., 0] = 0.3 + 0.03 * i
                logits[..., 1] = -logits[..., 0]
                base_laws[name] = logits.log_softmax(-1)
            self.last_laws = base_laws
            return base_laws["contextual3"], (count + 1,)
    integrated = Integrated(TransportProbe(), transport, Fusion())
    wrapped = RobustEvidence(integrated)
    bits = torch.randint(0, 2, (1, 96))
    law, state = wrapped(bits, None)
    assert len(state) == 3 and state[0] == 1
    names = wrapped.last_router["experts"]
    weights = wrapped.last_router["mean_weights"]
    assert weights[names.index("contextual3")] > weights[names.index("transport365")]
    law2, state2 = wrapped(bits, state)
    assert len(state2) == 3 and state2[0] == 2
    assert torch.isfinite(law).all() and torch.isfinite(law2).all()
    assert torch.allclose(law.exp().sum(-1), torch.ones_like(bits, dtype=torch.float32), atol=2e-6)
    print("ROUTER367_TRANSPORT_INTEGRATION_PASS", flush=True)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    if p.parse_args().self_test:
        operator_check()
        wrapper_check()
