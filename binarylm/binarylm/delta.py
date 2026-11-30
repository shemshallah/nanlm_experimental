"""Persistent scalar delta memory.

A fixed-size associative vector carried across windows:

    r_t = m · q_t
    m   = m + eta (x_t - m · k_t) k_t

The key `k_t` is the address of the context *before* the stored value `x_t`;
the query `q_t` is the current context.  This lets a value be retrieved after
it has left the raw copy window.  The operator is state, not parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class DeltaConfig:
    dim: int = 128
    window: int = 12
    gain: float = 0.01
    eta: float = 0.1
    address: str = "linear"  # linear | codebook
    familiarity: bool = False

    def normalized(self) -> "DeltaConfig":
        return DeltaConfig(
            dim=max(1, int(self.dim)),
            window=max(1, int(self.window)),
            gain=float(self.gain),
            eta=min(0.999, max(1e-4, float(self.eta))),
            address=self.address if self.address in {"linear", "codebook"} else "linear",
            familiarity=bool(self.familiarity),
        )

    def as_dict(self) -> dict:
        return {
            "dim": self.dim,
            "window": self.window,
            "gain": self.gain,
            "eta": self.eta,
            "address": self.address,
            "familiarity": self.familiarity,
        }


def _orthogonal_(linear: nn.Linear) -> None:
    with torch.no_grad():
        rows, cols = linear.weight.shape
        if cols >= rows:
            q, _ = torch.linalg.qr(torch.randn(cols, rows))
            linear.weight.copy_(q.T)
        else:
            q, _ = torch.linalg.qr(torch.randn(rows, cols))
            linear.weight.copy_(q)


class DeltaMemoryHead(nn.Module):
    def __init__(self, cfg: DeltaConfig, hidden: int):
        super().__init__()
        cfg = cfg.normalized()
        self.cfg = cfg
        self.dim = cfg.dim
        self.window = cfg.window
        self.address = cfg.address
        self.familiarity = bool(cfg.familiarity and cfg.address == "codebook")
        self.n_codes = (1 << cfg.window) if self.familiarity else 0
        if self.address == "codebook":
            if cfg.window > 16:
                raise ValueError("codebook address needs window <= 16")
            n_codes = 1 << cfg.window
            gen = torch.Generator().manual_seed(1234)
            codes = torch.randn(n_codes, cfg.dim, generator=gen)
            codes = torch.sign(codes)
            codes[codes == 0] = 1.0
            codes = F.normalize(codes, dim=-1)
            self.register_buffer("codes", codes)
            self.proj = None
        else:
            self.proj = nn.Linear(cfg.window, cfg.dim, bias=False)
            _orthogonal_(self.proj)
            # The operator is a fixed random-feature associative memory; only
            # the read gate and gain are trained.
            self.proj.requires_grad_(False)
        self.register_buffer("eta", torch.tensor(cfg.eta))
        gate_in = hidden + 1 + (1 if self.familiarity else 0)
        self.gate = nn.Linear(gate_in, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)
        gain = min(0.999, max(1e-4, cfg.gain))
        self.gain_logit = nn.Parameter(
            torch.tensor(math.log(gain / (1.0 - gain)))
        )

    def _windows(self, x: Tensor) -> Tensor:
        return F.pad(x, (self.window - 1, 0)).unfold(1, self.window, 1)

    def forward(
        self,
        x: Tensor,
        z: Tensor,
        state: Tensor | None,
        fam: Tensor | None = None,
    ):
        batch, time = x.shape
        if state is None:
            state = torch.zeros(batch, self.dim, device=x.device, dtype=x.dtype)
        if self.familiarity and fam is None:
            fam = torch.zeros(
                batch, self.n_codes, device=x.device, dtype=torch.uint8
            )
        if self.familiarity:
            fam = fam.clone()
        w = self._windows(x)  # (B,T,window)
        if self.address == "codebook":
            bits = (w > 0).long()
            weights = 1 << torch.arange(
                self.window - 1, -1, -1, device=x.device
            )
            idx = (bits * weights).sum(-1)
            q = None
            k = None
        else:
            q = F.normalize(self.proj(w), dim=-1, eps=1e-4)
            k = torch.cat([torch.zeros_like(q[:, :1]), q[:, :-1]], dim=1)
            idx = None
        eta = self.eta
        m = state
        reads = []
        fam_values = []
        for t in range(time):
            if self.address == "codebook":
                q_t = self.codes[idx[:, t]]
                k_t = (
                    self.codes[idx[:, t - 1]]
                    if t > 0
                    else torch.zeros_like(q_t)
                )
            else:
                q_t = q[:, t]
                k_t = k[:, t]
            r_lin = (m * q_t).sum(-1)
            reads.append(torch.tanh(r_lin))
            if self.familiarity:
                fam_t = fam.gather(1, idx[:, t : t + 1]).squeeze(1).float()
                fam_values.append(fam_t)
            else:
                fam_t = None
            # Local delta update: the operator is a fixed associative state,
            # not a BPTT path.  This keeps the recurrence stable and matches
            # the "state, not parameters" design.
            with torch.no_grad():
                err = torch.clamp(x[:, t] - r_lin, -4.0, 4.0)
                m = m + eta * err.unsqueeze(-1) * k_t
                norm = m.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                m = m * (norm.clamp_max(32.0) / norm)
                if self.familiarity:
                    fam.scatter_(1, idx[:, t : t + 1], 1)
        read = torch.stack(reads, dim=1)
        if self.familiarity:
            fam_seq = torch.stack(fam_values, dim=1)
            gate_in = torch.cat(
                [z, read.unsqueeze(-1), fam_seq.unsqueeze(-1)], dim=-1
            )
        else:
            gate_in = torch.cat([z, read.unsqueeze(-1)], dim=-1)
        gate = torch.sigmoid(self.gate(gate_in)).squeeze(-1)
        gain = torch.sigmoid(self.gain_logit)
        residual = gain * gate * read
        return residual, m, read, gate, fam
