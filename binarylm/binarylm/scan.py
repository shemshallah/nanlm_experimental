"""Numerically stable, GPU-friendly linear scans.

The five memory banks in NaNGenesis are first-order linear recurrences:

    s_t = (1 - a_t) * s_{t-1} + a_t * w_t

Only the GRU is genuinely sequential.  Everything downstream of the GRU is a
linear scan and can be computed in parallel along time.  This module provides
a blockwise parallel forward pass and an exact reverse-time backward pass.

The block formulation avoids the float32 underflow that a naive global
cumprod would suffer when a_t is close to its maximum (0.25):

    c_t = 1 - a_t
    P_t = prod_{i<=t} c_i
    s_t = P_t * (s_0 + sum_{i<=t} a_i w_i / P_i)

Blocks of 32 steps keep 0.75**32 ~= 1e-4, which is well inside float32.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _pad_time(x: Tensor, block: int, fill: float = 0.0) -> tuple[Tensor, int]:
    t = x.shape[1]
    remainder = t % block
    if remainder == 0:
        return x, 0
    pad = block - remainder
    return torch.nn.functional.pad(x, (0, 0, 0, pad), value=fill), pad


class LinearScan(torch.autograd.Function):
    """Exact forward/backward for s_t = (1-a_t) s_{t-1} + a_t w_t."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        w: Tensor,
        a: Tensor,
        s0: Tensor,
        block: int = 32,
    ) -> tuple[Tensor, Tensor]:
        if w.shape != a.shape:
            raise ValueError("w and a must have the same shape")
        if w.ndim != 3:
            raise ValueError("w and a must be (batch, time, dim)")
        batch, time, dim = w.shape
        if s0.shape != (batch, dim):
            raise ValueError("s0 must be (batch, dim)")
        if time == 0:
            return w.new_empty(batch, 0, dim), s0

        wb, _ = _pad_time(w, block)
        ab, _ = _pad_time(a, block)
        padded_time = wb.shape[1]
        nblocks = padded_time // block

        wb = wb.reshape(batch, nblocks, block, dim)
        ab = ab.reshape(batch, nblocks, block, dim)
        cb = 1.0 - ab

        # Local prefix products and local zero-initial-state scans.
        p = torch.cumprod(cb, dim=2)
        safe_p = p.clamp_min(1e-30)
        local = p * torch.cumsum((ab * wb) / safe_p, dim=2)

        p_end = p[:, :, -1, :]  # (batch, blocks, dim)
        local_end = local[:, :, -1, :]

        # Sequential carry across blocks.  There are only time/block
        # iterations (e.g. 32 for a 1024-bit window), so this is cheap.
        starts = w.new_empty(batch, nblocks, dim)
        state = s0
        for j in range(nblocks):
            starts[:, j] = state
            state = p_end[:, j] * state + local_end[:, j]

        out = local + p * starts[:, :, None, :]
        out = out.reshape(batch, padded_time, dim)[:, :time]
        ctx.save_for_backward(w, a, s0, out, p, starts)
        ctx.block = block
        return out, state

    @staticmethod
    def backward(ctx, grad_out: Tensor, grad_final: Tensor | None):  # type: ignore[override]
        w, a, s0, out, p, starts = ctx.saved_tensors
        batch, time, dim = w.shape

        if grad_final is None:
            grad_final = torch.zeros_like(s0)
        # The final state is the last output, so its gradient adds to the
        # last time step.  In training we detach state between windows and
        # this is zero, but keep the exact path for completeness.
        dstate = grad_out.new_empty(batch, time, dim)
        carry = grad_final
        for t in range(time - 1, -1, -1):
            g = grad_out[:, t] + carry
            dstate[:, t] = g
            carry = (1.0 - a[:, t]) * g
        ds0 = carry

        previous = torch.cat((s0[:, None, :], out[:, :-1, :]), dim=1)
        dw = a * dstate
        da = dstate * (w - previous)
        return dw, da, ds0, None


def linear_scan(w: Tensor, a: Tensor, s0: Tensor, block: int = 32) -> tuple[Tensor, Tensor]:
    """Scan helper with a Python-level wrapper (keeps autograd tidy)."""
    return LinearScan.apply(w, a, s0, block)


def naive_scan(w: Tensor, a: Tensor, s0: Tensor) -> tuple[Tensor, Tensor]:
    """Reference implementation used by tests."""
    batch, time, dim = w.shape
    out = w.new_empty(batch, time, dim)
    state = s0
    for t in range(time):
        state = (1.0 - a[:, t]) * state + a[:, t] * w[:, t]
        out[:, t] = state
    return out, state
