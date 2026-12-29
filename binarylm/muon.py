"""Muon optimizer: orthogonalized momentum updates for 2D hidden matrices."""
from __future__ import annotations

import torch


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5,
                                eps: float = 1e-7) -> torch.Tensor:
    orig_dtype = G.dtype
    X = G.to(torch.bfloat16)
    X = X / (X.norm() + eps)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(orig_dtype)


class Muon(torch.optim.Optimizer):
    """Momentum + Newton-Schulz orthogonalization for dense 2D parameters."""

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5,
                 weight_decay: float = 0.0, lr_mult: float = 1.0):
        defaults = dict(lr=float(lr), momentum=float(momentum),
                        nesterov=bool(nesterov), ns_steps=int(ns_steps),
                        weight_decay=float(weight_decay),
                        lr_mult=float(lr_mult))
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            wd = float(group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("Muon does not accept sparse gradients")
                if p.ndim != 2:
                    raise RuntimeError(f"Muon requires 2D params, got {tuple(p.shape)}")
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(p)
                    state["momentum_buffer"] = buf
                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if nesterov else buf
                u = zeropower_via_newtonschulz5(update, steps=ns_steps)
                u = u * (max(1.0, float(p.size(0)) / float(p.size(1))) ** 0.5)
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr)
        return loss
