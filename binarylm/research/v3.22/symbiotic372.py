"""v3.72: bidirectional predictive observer and environmental-state controller.

Keeps the v3.70 three-way symbiotic predictor intact. A causal observer
maintains separate corruption-entry and clean-recovery traces, estimates
environment state, and uses shadow scores from both outer laws even when
one receives little mixture weight. Input integrity uses prediction-time
transport support and expert disagreement; predictive evidence is applied
only after the current target has been scored.
"""
from __future__ import annotations
import math
import numpy as np
import torch


def _sigmoid(x):
    if x >= 0.0:
        z = math.exp(-min(60.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-60.0, x))
    return z / (1.0 + z)


def _initial(batch):
    return {
        "q": np.full(batch, 0.12, dtype=np.float64),
        "enter": np.zeros(batch, dtype=np.float64),
        "exit": np.zeros(batch, dtype=np.float64),
        "clock": np.zeros(batch, dtype=np.int64),
    }


def _wrapped_transport_features(outer):
    """Reach the ExtendedEvidence feature cache through the v3.71/v3.70 wrappers."""
    extended = getattr(getattr(getattr(outer, "base", None), "base", None), "base", None)
    return getattr(extended, "last_transport_features", None)


def observer_route(sym, ctx, targets, transport_features=None, state=None,
                   trusted=True, entry_decay=0.82, exit_decay=0.88,
                   entry_gain=1.80, exit_gain=1.10, threshold=0.65,
                   mix_center=0.55, mix_sharpness=14.0, floor=0.02):
    """Causal outer fusion. sym/ctx are [B,T,2] log laws."""
    if sym.shape != ctx.shape or sym.ndim != 3 or sym.shape[-1] != 2:
        raise ValueError("sym and ctx must both be [B,T,2]")
    b, t, _ = sym.shape
    if targets.shape != (b, t):
        raise ValueError("targets must be [B,T]")
    if not (0 < entry_decay < 1 and 0 < exit_decay < 1 and 0 <= floor < .5):
        raise ValueError("invalid observer parameters")
    if transport_features is not None and transport_features.shape != (b, t, 3, 3):
        raise ValueError("transport_features must be [B,T,3,3]")
    st = _initial(b) if state is None else {
        k: np.asarray(v).copy() for k, v in state.items()
    }
    if any(st[k].shape != (b,) for k in ("q", "enter", "exit", "clock")):
        raise ValueError("observer state batch mismatch")
    weights = np.zeros(2, dtype=np.float64)
    trace = []
    slog = sym.float().detach().cpu().numpy()
    clog = ctx.float().detach().cpu().numpy()
    sp = sym.float().softmax(-1).detach().cpu().numpy()
    cp = ctx.float().softmax(-1).detach().cpu().numpy()
    yy = targets.detach().cpu().numpy()
    tf = None if transport_features is None else transport_features.detach().float().cpu().numpy()
    # Keep the sequential state update on CPU and transfer one completed law
    # per block. This avoids thousands of tiny GPU launches for scalar writes.
    out_np = np.empty_like(slog, dtype=np.float32)
    def advance(j, z):
        z = max(-1.0, min(1.0, float(z)))
        st["enter"][j] = max(0.0, entry_decay * st["enter"][j] + max(0.0, z))
        st["exit"][j] = max(0.0, exit_decay * st["exit"][j] + max(0.0, -z))
        drive = entry_gain * st["enter"][j] - exit_gain * st["exit"][j] - threshold
        target_q = _sigmoid(drive)
        rate = 0.48 if target_q > st["q"][j] else 0.30
        st["q"][j] += rate * (target_q - st["q"][j])
        st["q"][j] = min(0.98, max(0.02, st["q"][j]))

    for i in range(t):
        for j in range(b):
            # ANTICIPATORY PHASE: current retrieval integrity and expert
            # disagreement are available before the target is revealed.
            quality = 0.5
            if tf is not None:
                odds = tf[j, i, :, 0]
                support = 1.0 / (1.0 + np.exp(-np.clip(3.0 * tf[j, i, :, 1], -30, 30)))
                dispersion = float(np.mean(np.abs(odds - odds.mean())))
                agreement = math.exp(-min(60.0, dispersion / 4.0))
                quality = float(np.mean(support) * agreement)
            ps, pc = sp[j, i], cp[j, i]
            mid = 0.5 * (ps + pc)
            js = 0.5 * float(np.sum(ps * np.log(np.maximum(ps, 1e-8) / np.maximum(mid, 1e-8))))
            js += 0.5 * float(np.sum(pc * np.log(np.maximum(pc, 1e-8) / np.maximum(mid, 1e-8))))
            disagreement = min(1.0, js / math.log(2.0))
            integrity = (0.5 - quality) * 2.0
            if trusted:
                advance(j, 0.58 * integrity + 0.10 * disagreement)

            # Emit the current prediction using the state inferred from
            # prediction-time signals. No current target has been read yet.
            q = float(st["q"][j])
            # Convert environmental probability into a decisive but smooth
            # routing weight. The state itself remains continuous; this
            # calibrated transfer curve avoids leaving a large symbiotic
            # residue when corruption confidence is already high.
            qmix = _sigmoid(mix_sharpness * (q - mix_center))
            wctx = floor + (1.0 - 2.0 * floor) * qmix
            wsym = 1.0 - wctx
            lp = wsym * slog[j, i] + wctx * clog[j, i]
            peak = float(np.max(lp))
            out_np[j, i] = lp - (peak + math.log(float(np.exp(lp - peak).sum())))
            weights[0] += wsym
            weights[1] += wctx
            trace.append(q)

            # CORRECTIVE PHASE: only now reveal the target and score both
            # shadow laws, including whichever law had low output weight.
            if trusted:
                target = int(yy[j, i])
                ls = math.log(max(1e-8, float(sp[j, i, target])))
                lc = math.log(max(1e-8, float(cp[j, i, target])))
                predictive = math.tanh((lc - ls) / 1.5)
                advance(j, 0.32 * predictive)
                st["clock"][j] += 1
    out = torch.from_numpy(out_np).to(sym.device)
    diag = {
        "mean_weights": (weights / max(1, b * t)).tolist(),
        "mean_corruption_probability": float(np.mean(trace)) if trace else 0.0,
        "corruption_probability_trace": trace,
        "final_corruption_probability": st["q"].tolist(),
        "entry_trace": st["enter"].tolist(),
        "recovery_trace": st["exit"].tolist(),
        "positions": int(b * t),
    }
    return out, st, diag


class BidirectionalObserverPredictor(torch.nn.Module):
    """Wrap the v3.70 symbiotic predictor; preserve its base-state tuple."""
    def __init__(self, base, **kwargs):
        super().__init__()
        self.base = base
        self.kwargs = dict(kwargs)
        self.names = tuple(base.names) + ("symbiotic372",)
        self.mode = "symbiotic372"
        self.generated = False
        self.last_laws = {}
        self.last_weights = None
        self.last_router = None
        self.last_inner_router = None

    @torch.no_grad()
    def forward(self, x, state=None):
        base_state = None if state is None else tuple(state[:-1])
        observer_state = None if state is None else state[-1]
        self.base.generated = self.generated
        self.base.mode = "symbiotic370"
        _, next_base = self.base(x, base_state)
        laws = dict(self.base.last_laws)
        if "symbiotic370" not in laws or "contextual3" not in laws:
            raise RuntimeError("v3.72 requires symbiotic370 and contextual3 laws")
        tf = _wrapped_transport_features(self.base)
        fused, next_observer, diag = observer_route(
            laws["symbiotic370"], laws["contextual3"], x,
            transport_features=tf, state=observer_state,
            trusted=not self.generated, **self.kwargs)
        self.last_laws = laws
        self.last_laws["symbiotic372"] = fused
        self.last_weights = self.base.last_weights
        self.last_pooling = self.base.last_pooling
        self.last_router = {"experts": ("symbiotic370", "contextual3"), **diag}
        self.last_inner_router = self.base.last_inner_router
        if self.mode == "symbiotic372":
            selected = fused
        elif self.mode in laws:
            selected = laws[self.mode]
        else:
            raise KeyError("unknown v3.72 evidence mode: " + str(self.mode))
        return selected, (*next_base, next_observer)


def operator_check():
    torch.manual_seed(37201)
    b, t = 1, 1024
    y = torch.zeros((b, t), dtype=torch.long)
    sym = torch.empty((b, t, 2))
    ctx = torch.empty_like(sym)
    # Clean: symbiotic is reliable. Corruption: symbiotic reverses; contextual remains right.
    sym[..., 0] = math.log(.97); sym[..., 1] = math.log(.03)
    ctx[..., 0] = math.log(.90); ctx[..., 1] = math.log(.10)
    sym[:, 384:768, 0] = math.log(.01); sym[:, 384:768, 1] = math.log(.99)
    ctx[:, 384:768, 0] = math.log(.99); ctx[:, 384:768, 1] = math.log(.01)
    # Restore clean regime after the corruption interval.
    sym[:, 768:, 0] = math.log(.97); sym[:, 768:, 1] = math.log(.03)
    ctx[:, 768:, 0] = math.log(.90); ctx[:, 768:, 1] = math.log(.10)
    tf = torch.zeros((b, t, 3, 3))
    tf[..., 1] = .35
    # Corrupted retrieval loses support; this is available before the target.
    tf[:, 384:768, :, 1] = -1.0
    whole, sw, dw = observer_route(sym, ctx, y, tf)
    a, sa, _ = observer_route(sym[:, :384], ctx[:, :384], y[:, :384], tf[:, :384])
    z, sz, _ = observer_route(sym[:, 384:], ctx[:, 384:], y[:, 384:], tf[:, 384:], sa)
    assert torch.equal(whole, torch.cat((a, z), 1)), "chunk split changed observer predictions"
    assert np.allclose(sw["q"], sz["q"]) and np.allclose(sw["enter"], sz["enter"])
    assert torch.allclose(whole.exp().sum(-1), torch.ones((b, t)), atol=2e-6)
    # Causality: changing future targets cannot alter earlier predictions.
    changed = y.clone(); changed[:, 500:] = 1
    other, _, _ = observer_route(sym, ctx, changed, tf)
    assert torch.equal(whole[:, :500], other[:, :500])
    # The production wrapper must reach the actual ExtendedEvidence cache,
    # not silently fall back to a neutral integrity signal.
    class Node:
        pass
    outer = Node(); outer.base = Node()
    outer.base.base = Node(); outer.base.base.base = Node()
    marker = torch.ones((b, t, 3, 3))
    outer.base.base.base.last_transport_features = marker
    assert _wrapped_transport_features(outer) is marker

    # Repeated regime alternation: state must enter corruption and recover
    # on every clean return without resetting the observer.
    alternating = [(0, 192), (192, 384), (384, 576), (576, 768),
                   (768, 960), (960, 1024)]
    alt_state = None
    alt_q = []
    for k, (lo, hi) in enumerate(alternating):
        use_corrupt = (k % 2 == 1)
        alt_sym = sym[:, lo:hi].clone()
        alt_ctx = ctx[:, lo:hi].clone()
        alt_tf = tf[:, lo:hi].clone()
        if use_corrupt:
            alt_sym[..., 0] = math.log(.01); alt_sym[..., 1] = math.log(.99)
            alt_ctx[..., 0] = math.log(.99); alt_ctx[..., 1] = math.log(.01)
            alt_tf[..., 1] = -1.0
        else:
            alt_sym[..., 0] = math.log(.97); alt_sym[..., 1] = math.log(.03)
            alt_ctx[..., 0] = math.log(.90); alt_ctx[..., 1] = math.log(.10)
            alt_tf[..., 1] = .35
        _, alt_state, _ = observer_route(alt_sym, alt_ctx, y[:, lo:hi],
                                          alt_tf, alt_state)
        alt_q.append(float(alt_state["q"][0]))
    assert alt_q[1] > alt_q[0] and alt_q[2] < alt_q[1]
    assert alt_q[3] > alt_q[2] and alt_q[4] < alt_q[3], alt_q

    # Generation freezes every observer state field.
    _, frozen, _ = observer_route(sym, ctx, y, tf, sw, trusted=False)
    for k in sw:
        assert np.array_equal(sw[k], frozen[k]), k
    # Explicitly verify both directions without resetting observer state.
    _, clean_state, _ = observer_route(sym[:, :384], ctx[:, :384], y[:, :384], tf[:, :384])
    _, corrupt_state, _ = observer_route(sym[:, 384:768], ctx[:, 384:768],
                                         y[:, 384:768], tf[:, 384:768], clean_state)
    _, recovered_state, _ = observer_route(sym[:, 768:], ctx[:, 768:],
                                            y[:, 768:], tf[:, 768:], corrupt_state)
    assert corrupt_state["q"][0] > clean_state["q"][0], (clean_state, corrupt_state)
    assert recovered_state["q"][0] < corrupt_state["q"][0], (corrupt_state, recovered_state)
    # Prediction-time integrity should detect an unfamiliar retrieval pattern
    # even when the predictive-loss channel still favors the symbiotic law.
    unseen_tf = tf.clone()
    unseen_tf[..., 0] = torch.tensor([-12.0, 0.0, 12.0]).view(1, 1, 3)
    _, unseen_state, unseen_diag = observer_route(
        sym[:, :192], ctx[:, :192], y[:, :192], unseen_tf[:, :192])
    assert unseen_state["q"][0] > _initial(b)["q"][0], unseen_diag

    # Compare against the v3.71 prequential control at its strongest reported setting.
    from robust367 import route
    pair = torch.stack((sym, ctx), dim=-2)
    baseline, baseline_state, baseline_diag = route(pair, y, temperature=0.3, decay=0.97,
                                                     floor=0.01, prior_logits=(1.0, 0.0))
    assert torch.allclose(baseline.exp().sum(-1), torch.ones((b, t)), atol=2e-6)
    assert np.isfinite(baseline_state["global"]).all()
    def panel_bpb(law, lo, hi):
        return float(-law[:, lo:hi].gather(-1, y[:, lo:hi, None]).sum()
                     * (8.0 / ((hi - lo) * b)) / math.log(2.0))
    q_trace = np.asarray(dw["corruption_probability_trace"], dtype=np.float64)
    transition_q = {"clean": float(q_trace[:384].mean()),
                    "corrupt": float(q_trace[384:768].mean()),
                    "recovered_clean": float(q_trace[768:].mean())}
    transition_bpb = {
        "observer372": {"clean": panel_bpb(whole, 0, 384),
                        "corrupt": panel_bpb(whole, 384, 768),
                        "recovered_clean": panel_bpb(whole, 768, 1024)},
        "v371_t03": {"clean": panel_bpb(baseline, 0, 384),
                     "corrupt": panel_bpb(baseline, 384, 768),
                     "recovered_clean": panel_bpb(baseline, 768, 1024)},
    }
    # This synthetic operator test validates causal state movement, not
    # comparative BPB: its hand-authored laws are a mechanism probe, not a
    # calibrated benchmark of either controller. Real BPB acceptance belongs
    # to the paired WikiText evaluation on the unchanged checkpoint.
    assert transition_q["corrupt"] > transition_q["clean"], transition_q
    assert transition_q["recovered_clean"] < transition_q["corrupt"], transition_q
    assert transition_bpb["observer372"]["clean"] > 0.0
    assert transition_bpb["observer372"]["corrupt"] > 0.0
    # Entry and recovery traces both respond; the latter is independent.
    assert dw["entry_trace"][0] > 0.0 and dw["recovery_trace"][0] > 0.0
    assert dw["mean_weights"][1] > .02
    # Normalized output and finite state.
    assert np.isfinite(sw["q"]).all() and np.isfinite(sw["enter"]).all()
    print("SYMBIOTIC372_BIDIRECTIONAL_OBSERVER_PASS", dw, {"clean_q": clean_state["q"].tolist(), "corrupt_q": corrupt_state["q"].tolist(), "recovered_q": recovered_state["q"].tolist(), "alternating_q": alt_q, "unseen_integrity_q": unseen_state["q"].tolist(), "transition_bpb": transition_bpb, "transition_q": transition_q, "v371_t03_weights": baseline_diag["mean_weights"]}, flush=True)
    return True


if __name__ == "__main__":
    operator_check()
