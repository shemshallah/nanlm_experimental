"""v3.71: prequential reliability wrapper around the transport-primary symbiotic law.

The v3.70 learned pool remains intact. A second, causal reliability layer
compares that fused law against contextual3 and can rapidly reduce the
symbiotic law's influence after distribution shift. It updates only after
the current target is scored and freezes during generation.
"""
from __future__ import annotations
import torch
from robust367 import route


class RobustSymbioticPredictor(torch.nn.Module):
    """Wrap v3.70 without altering its three-way learned fusion or base state."""
    def __init__(self, base, decay=0.97, temperature=0.025, floor=0.01):
        super().__init__()
        self.base = base
        self.decay = float(decay)
        self.temperature = float(temperature)
        self.floor = float(floor)
        self.names = tuple(base.names) + ("symbiotic371",)
        self.mode = "symbiotic371"
        self.generated = False
        self.last_laws = {}
        self.last_weights = None
        self.last_router = None
        self.last_inner_router = None

    @torch.no_grad()
    def forward(self, x, state=None):
        # Keep the established flat evidence-state tuple intact and append
        # the outer router state as its final element. Existing verification
        # and generation helpers rely on the original state indices.
        base_state = None if state is None else tuple(state[:-1])
        router_state = None if state is None else state[-1]
        self.base.generated = self.generated
        self.base.mode = "symbiotic370"
        _, next_base = self.base(x, base_state)
        laws = dict(self.base.last_laws)
        if "symbiotic370" not in laws or "contextual3" not in laws:
            raise RuntimeError("v3.71 requires symbiotic370 and contextual3 laws")
        pair = torch.stack((laws["symbiotic370"], laws["contextual3"]), dim=-2)
        # Start transport-primary, but give contextual3 a meaningful escape
        # route. The prequential update uses only already-scored targets.
        fused, next_router, diag = route(
            pair, x, router_state, trusted=not self.generated,
            decay=self.decay, temperature=self.temperature, floor=self.floor,
            prior_logits=(1.0, 0.0))
        self.last_laws = laws
        self.last_laws["symbiotic371"] = fused
        self.last_weights = self.base.last_weights
        self.last_pooling = self.base.last_pooling
        self.last_router = {"experts": ("symbiotic370", "contextual3"), **diag}
        self.last_inner_router = self.base.last_router
        if self.mode == "symbiotic371":
            selected = fused
        elif self.mode in laws:
            selected = laws[self.mode]
        else:
            raise KeyError("unknown v3.71 evidence mode: " + str(self.mode))
        return selected, (*next_base, next_router)


def operator_check():
    torch.manual_seed(37101)
    b, t = 1, 1024
    target = torch.randint(0, 2, (b, t))
    # The fused expert is better in the clean prefix; contextual3 becomes
    # decisively better after the shift. Router must adapt without hindsight.
    sym = torch.empty(b, t, 2)
    ctx = torch.empty_like(sym)
    sym[:, :, 0] = torch.log(torch.tensor(0.97))
    sym[:, :, 1] = torch.log(torch.tensor(0.03))
    ctx[:, :, 0] = torch.log(torch.tensor(0.80))
    ctx[:, :, 1] = torch.log(torch.tensor(0.20))
    # Make the first half's laws agree with zero targets and second half
    # deliberately wrong for symbiotic while contextual remains correct.
    target.zero_()
    sym[:, t//2:, 0] = torch.log(torch.tensor(0.01))
    sym[:, t//2:, 1] = torch.log(torch.tensor(0.99))
    ctx[:, t//2:, 0] = torch.log(torch.tensor(0.99))
    ctx[:, t//2:, 1] = torch.log(torch.tensor(0.01))
    laws = torch.stack((sym, ctx), -2)
    fused, state, diag = route(laws, target, prior_logits=(1.0, 0.0))
    first, s1, _ = route(laws[:, :t//2], target[:, :t//2],
                         prior_logits=(1.0, 0.0))
    second, s2, d2 = route(laws[:, t//2:], target[:, t//2:], s1)
    assert torch.allclose(fused, torch.cat((first, second), 1), atol=0, rtol=0)
    assert d2["mean_weights"][0] < 0.35, d2
    assert torch.allclose(fused.exp().sum(-1), torch.ones(b, t), atol=2e-6)
    # Future target edits cannot affect earlier predictions.
    changed = target.clone()
    changed[:, t//2:] = 1
    other, _, _ = route(laws, changed, prior_logits=(1.0, 0.0))
    assert torch.equal(fused[:, :t//2], other[:, :t//2])
    # Generation mode freezes all reliability state.
    _, frozen, _ = route(laws, target, state, trusted=False)
    for key in ("global", "context", "counts", "code", "clock"):
        import numpy as np
        assert np.array_equal(state[key], frozen[key])
    print("SYMBIOTIC371_PREQUENTIAL_OUTER_ROUTER_PASS", diag, d2, flush=True)


if __name__ == "__main__":
    operator_check()
