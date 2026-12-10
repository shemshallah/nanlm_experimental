"""v3.23: parameter-matched recursive factor transport inside six banks.

Only completed sensory-group activations are shared, at the same time index.
No new recurrent state, output expert, target access, or per-bit Python loop.
"""
import torch
from torch import nn
from field320 import GrowthField
from differentiate321 import expand_field
from associative322 import expand_addresses


class FactorBus:
    def __init__(self, mode):
        self.mode = mode
        self.previous = None


class FactorActivation(nn.Module):
    def __init__(self, parent, bus, index):
        super().__init__()
        self.parent = parent
        self.bus = bus
        self.index = index
        self.gate = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        a = self.parent(x)
        if self.bus.mode == "parent":
            return a
        assert a.shape[-1] % 4 == 0
        u = a.unflatten(-1, (4, -1))
        old = self.bus.previous
        if self.bus.mode == "cross" and self.index > 0:
            assert old is not None and old.shape == u.shape
            v = old
        else:
            v = u
        # Two nonlinear factors, including a recursively composed previous-bank
        # value in the cross arm. Equal parameter count and local arithmetic.
        interaction = torch.tanh(u.roll(1, -2)) * torch.tanh(v.roll(2, -2))
        out = u + self.gate.tanh().to(u.dtype)[:, None] * interaction
        self.bus.previous = out
        return out.flatten(-2)


class FactorField(GrowthField):
    def __init__(self, scale, mode="parent"):
        super().__init__(1052, mode="resonance_local", kind="base")
        assert scale in (50, 128)
        if scale == 128:
            # Fixed-wide, same initialization in all three arms.
            expand_addresses(self, None, 1056, policy="fixed")
            expand_field(self, 8000, policy="random")
        self.bus = FactorBus(mode)
        for i, bank in enumerate(self.core.banks):
            bank.ff[2] = FactorActivation(bank.ff[2], self.bus, i)

    def forward(self, x, s=None):
        self.bus.previous = None
        try:
            return super().forward(x, s)
        finally:
            self.bus.previous = None

    def factor_gates(self):
        return [b.ff[2].gate for b in self.core.banks]
