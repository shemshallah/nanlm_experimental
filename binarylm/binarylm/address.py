"""Shared-address copy head.

The v1.10 copy head uses independent query/key projections and a learned
per-offset position term.  This module implements a shared, normalized address
space with optional views, geometry hygiene, a continuous lag kernel, sparse
expansion, group transforms, iterative retrieval, and a confidence gate.

The head is a residual: it is added to the base logits and is disabled at
initialization (``gain = 0``) so an inherited checkpoint keeps exact parity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class SharedAddressConfig:
    views: tuple[str, ...] = ("h",)
    window_bits: tuple[int, ...] = ()
    dim: int = 8
    independent_qk: bool = False
    lag: str = "none"  # none | fourier | scalar
    fourier_k: int = 6
    gate: str = "state"  # state | confidence
    layernorm: bool = False
    center: bool = False
    whiten: bool = False
    orth_init: bool = True
    expand_dim: int = 0
    topk: int = 0
    transforms: bool = False
    bank_mode: str = "raw"  # raw | per_bank | diff
    scale_space: bool = False
    scale_combine: str = "router"  # router | max
    readout: str = "attention"  # attention | quadratic
    window_dropout: float = 0.0
    view_gate: bool = False
    steps: int = 1
    residual_gain: float = 0.0

    def normalized(self) -> "SharedAddressConfig":
        views = tuple(v for v in self.views if v)
        window_bits = tuple(int(m) for m in self.window_bits if int(m) > 0)
        if "window" in views and not window_bits:
            window_bits = (12,)
        lag = self.lag if self.lag in {"none", "fourier", "scalar"} else "none"
        gate = self.gate if self.gate in {"state", "confidence"} else "state"
        return SharedAddressConfig(
            views=views,
            window_bits=window_bits,
            dim=int(self.dim),
            independent_qk=bool(self.independent_qk),
            lag=lag,
            fourier_k=max(1, int(self.fourier_k)),
            gate=gate,
            layernorm=bool(self.layernorm),
            center=bool(self.center),
            whiten=bool(self.whiten),
            orth_init=bool(self.orth_init),
            expand_dim=max(0, int(self.expand_dim)),
            topk=max(0, int(self.topk)),
            transforms=bool(self.transforms),
            bank_mode=self.bank_mode if self.bank_mode in {"raw", "per_bank", "diff"} else "raw",
            scale_space=bool(self.scale_space),
            scale_combine=self.scale_combine if self.scale_combine in {"router", "max"} else "router",
            readout=self.readout if self.readout in {"attention", "quadratic"} else "attention",
            window_dropout=min(1.0, max(0.0, float(self.window_dropout))),
            view_gate=bool(self.view_gate),
            steps=max(1, int(self.steps)),
            residual_gain=float(self.residual_gain),
        )

    def as_dict(self) -> dict:
        return {
            "views": list(self.views),
            "window_bits": list(self.window_bits),
            "dim": self.dim,
            "independent_qk": self.independent_qk,
            "lag": self.lag,
            "fourier_k": self.fourier_k,
            "gate": self.gate,
            "layernorm": self.layernorm,
            "center": self.center,
            "whiten": self.whiten,
            "orth_init": self.orth_init,
            "expand_dim": self.expand_dim,
            "topk": self.topk,
            "transforms": self.transforms,
            "bank_mode": self.bank_mode,
            "scale_space": self.scale_space,
            "scale_combine": self.scale_combine,
            "readout": self.readout,
            "window_dropout": self.window_dropout,
            "view_gate": self.view_gate,
            "steps": self.steps,
            "residual_gain": self.residual_gain,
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


class SharedAddressHead(nn.Module):
    """Residual content-address head with a shared normalized geometry."""

    def __init__(
        self,
        cfg: SharedAddressConfig,
        hidden: int,
        bank_dim: int,
        n_banks: int,
        window: int,
    ):
        super().__init__()
        cfg = cfg.normalized()
        self.cfg = cfg
        self.hidden = hidden
        self.bank_dim = bank_dim
        self.n_banks = n_banks
        self.window = window
        self.views = cfg.views
        self.window_bits = cfg.window_bits
        self.transforms = cfg.transforms
        self.bank_mode = cfg.bank_mode
        self.scale_space = bool(cfg.scale_space and "window" in self.views)
        self.scale_combine = cfg.scale_combine
        self.readout = cfg.readout
        self.steps = cfg.steps
        self.window_dropout = cfg.window_dropout
        self.view_gate = cfg.view_gate
        self.context_views = (
            tuple(v for v in self.views if v != "window")
            if self.scale_space
            else self.views
        )
        if self.view_gate and len(self.context_views) > 1:
            logits = torch.full((len(self.context_views),), -4.0)
            if "window" in self.context_views:
                logits[self.context_views.index("window")] = 4.0
            self.view_gate_logits = nn.Parameter(logits)
        if "window" in self.views:
            self.register_buffer("window_gate", torch.tensor(1.0))

        self.in_dim = self._view_dim(self.context_views)
        self.input_norm = (
            nn.LayerNorm(self.in_dim)
            if cfg.layernorm and self.in_dim > 0
            else nn.Identity()
        )
        if cfg.center:
            self.register_buffer("key_mean", torch.zeros(cfg.dim))
        if cfg.whiten:
            self.register_buffer("key_var", torch.ones(cfg.dim))
        if cfg.expand_dim:
            gen = torch.Generator().manual_seed(1234)
            r = torch.randn(self.in_dim, cfg.expand_dim, generator=gen)
            r = r / math.sqrt(self.in_dim)
            self.register_buffer("expand", r)
        proj_in = cfg.expand_dim or self.in_dim
        self.q_proj = (
            nn.Linear(proj_in, cfg.dim, bias=False) if self.in_dim > 0 else None
        )
        self.k_proj = (
            nn.Linear(proj_in, cfg.dim, bias=False)
            if self.in_dim > 0 and cfg.independent_qk
            else self.q_proj
        )
        if cfg.orth_init and self.q_proj is not None:
            _orthogonal_(self.q_proj)
            if cfg.independent_qk:
                _orthogonal_(self.k_proj)
        if self.scale_space:
            mult = 4 if self.transforms else 1
            self.scale_projs = nn.ModuleList(
                [
                    nn.Linear(m * mult, cfg.dim, bias=False)
                    for m in self.window_bits
                ]
            )
            if cfg.orth_init:
                for proj in self.scale_projs:
                    _orthogonal_(proj)
            n_comp = len(self.window_bits) + (1 if self.in_dim > 0 else 0)
            self.scale_router = nn.Linear(hidden, n_comp)
            nn.init.zeros_(self.scale_router.weight)
            nn.init.zeros_(self.scale_router.bias)
            if self.in_dim > 0:
                # Protect the canonical scales: the context component starts
                # nearly silent and must earn its weight.
                with torch.no_grad():
                    self.scale_router.bias[0] = -4.0
        if "banks" in self.context_views and self.bank_mode == "per_bank":
            self.bank_projs = nn.ModuleList(
                [nn.Linear(self.bank_dim, cfg.dim, bias=False) for _ in range(self.n_banks)]
            )
            if cfg.orth_init:
                for proj in self.bank_projs:
                    _orthogonal_(proj)
        self.log_tau = nn.Parameter(torch.zeros(1))

        if cfg.lag == "fourier":
            self.lag_amp = nn.Parameter(torch.zeros(cfg.fourier_k))
            omega = torch.linspace(math.pi / 32, math.pi, cfg.fourier_k)
            self.register_buffer("lag_omega", omega)
            self.lag_phase = nn.Parameter(torch.zeros(cfg.fourier_k))
        elif cfg.lag == "scalar":
            self.lag_bias = nn.Parameter(torch.zeros(window))

        gate_in = hidden + (2 if cfg.gate == "confidence" else 0)
        self.gate = nn.Linear(gate_in, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)

        self.step_dir = nn.Parameter(torch.zeros(cfg.dim))
        if self.readout == "quadratic":
            self.quad_out = nn.Linear(cfg.dim, 1, bias=False)
            nn.init.normal_(self.quad_out.weight, std=0.1)
        self.gain = nn.Parameter(torch.tensor(cfg.residual_gain))

    def _view_dim(self, views: tuple[str, ...]) -> int:
        total = 0
        for view in views:
            if view == "h":
                total += self.hidden
            elif view == "banks":
                if self.bank_mode == "per_bank":
                    total += self.n_banks * self.cfg.dim
                elif self.bank_mode == "diff":
                    total += (self.n_banks - 1) * self.bank_dim
                else:
                    total += self.n_banks * self.bank_dim
            elif view == "innovation":
                total += self.hidden
            elif view == "window":
                mult = 4 if self.transforms else 1
                total += mult * sum(self.window_bits)
            else:
                raise ValueError(f"unknown shared-address view: {view}")
        if total == 0 and not getattr(self, "scale_space", False):
            raise ValueError("shared address needs at least one view")
        return total

    def _window_mask(self, x: Tensor) -> Tensor:
        if self.training and self.window_dropout > 0:
            keep = (torch.rand(x.shape[0], 1, 1, device=x.device) >= self.window_dropout)
            return keep.to(x.dtype) * self.window_gate
        return self.window_gate

    def _window_view(self, x: Tensor) -> Tensor:
        parts = []
        for m in self.window_bits:
            w = F.pad(x, (m - 1, 0)).unfold(1, m, 1)  # (B,T,m)
            if self.transforms:
                parts.extend([w, w.flip(-1), -w, -w.flip(-1)])
            else:
                parts.append(w)
        return torch.cat(parts, dim=-1) * self._window_mask(x)

    def _views(
        self,
        x: Tensor,
        z: Tensor,
        banks: Tensor,
        innovation: Tensor | None = None,
    ) -> Tensor:
        parts = []
        if "h" in self.context_views:
            parts.append(z)
        if "window" in self.context_views:
            parts.append(self._window_view(x))
        if "banks" in self.context_views:
            b = banks.permute(1, 2, 0, 3)  # (B,T,n_banks,D)
            if self.bank_mode == "per_bank":
                b = torch.cat(
                    [
                        F.normalize(self.bank_projs[i](b[:, :, i]), dim=-1)
                        for i in range(self.n_banks)
                    ],
                    dim=-1,
                )
            elif self.bank_mode == "diff":
                d = b[:, :, 1:] - b[:, :, :-1]
                b = d.reshape(x.shape[0], x.shape[1], -1)
            else:
                b = b.reshape(x.shape[0], x.shape[1], -1)
            parts.append(b)
        if "innovation" in self.context_views:
            if innovation is None:
                prev = torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], dim=1)
                innovation = z - prev
            parts.append(innovation)
        if self.view_gate and len(parts) > 1:
            gates = torch.sigmoid(self.view_gate_logits)
            parts = [p * gates[i] for i, p in enumerate(parts)]
        return torch.cat(parts, dim=-1)

    @staticmethod
    def _shift_right(v: Tensor) -> Tensor:
        return torch.cat([torch.zeros_like(v[:, :1]), v[:, :-1]], dim=1)

    def _features(self, v: Tensor) -> Tensor:
        v = self.input_norm(v)
        if hasattr(self, "expand"):
            proj = v @ self.expand
            k = self.cfg.topk or max(1, self.cfg.expand_dim // 4)
            k = min(k, proj.shape[-1])
            vals, idx = torch.topk(proj.abs(), k, dim=-1)
            sparse = torch.zeros_like(proj)
            sparse.scatter_(-1, idx, proj.gather(-1, idx))
            v = sparse
        return v

    def _project(self, v: Tensor, *, key: bool) -> Tensor:
        v = self._features(v)
        proj = self.k_proj if key else self.q_proj
        h = proj(v)
        if hasattr(self, "key_mean"):
            if self.training:
                with torch.no_grad():
                    self.key_mean.mul_(0.99).add_(
                        h.detach().mean(dim=(0, 1)), alpha=0.01
                    )
            h = h - self.key_mean
        if hasattr(self, "key_var"):
            if self.training:
                with torch.no_grad():
                    var = h.detach().var(dim=(0, 1), unbiased=False)
                    self.key_var.mul_(0.99).add_(var, alpha=0.01)
            h = h / torch.sqrt(self.key_var.clamp_min(1e-2) + 1e-5)
        return F.normalize(h, dim=-1)

    def _lag_bias(self, device: torch.device, dtype: torch.dtype) -> Tensor | None:
        if self.cfg.lag == "scalar":
            return self.lag_bias
        if self.cfg.lag == "fourier":
            lag = torch.arange(
                self.window - 1, -1, -1, device=device, dtype=dtype
            )
            phase = self.lag_omega[:, None] * lag[None, :] + self.lag_phase[:, None]
            return (self.lag_amp[:, None] * torch.cos(phase)).sum(0)
        return None

    def _window_scale(self, x: Tensor, m: int) -> Tensor:
        w = F.pad(x, (m - 1, 0)).unfold(1, m, 1)
        if self.transforms:
            w = torch.cat([w, w.flip(-1), -w, -w.flip(-1)], dim=-1)
        return w * self._window_mask(x)

    def _key_window(self, k: Tensor) -> Tensor:
        k_pad = F.pad(k, (0, 0, self.window - 1, 0))
        return k_pad.unfold(1, self.window, 1).permute(0, 1, 3, 2)

    def _forward_scale(
        self,
        x: Tensor,
        z: Tensor,
        banks: Tensor,
        innovation: Tensor | None,
    ):
        values = F.pad(x, (self.window - 1, 0)).unfold(1, self.window, 1)
        tau = torch.exp(self.log_tau).clamp(0.1, 20.0)
        scores_list = []
        if self.in_dim > 0:
            ctx = self._views(x, z, banks, innovation)
            q_c = self._project(ctx, key=False)
            k_c = self._project(self._shift_right(ctx), key=True)
            scores_list.append(
                torch.einsum("btd,btwd->btw", q_c, self._key_window(k_c)) * tau
            )
        for m, proj in zip(self.window_bits, self.scale_projs):
            w = self._window_scale(x, m)
            q_m = F.normalize(proj(w), dim=-1)
            k_m = F.normalize(proj(self._shift_right(w)), dim=-1)
            scores_list.append(
                torch.einsum("btd,btwd->btw", q_m, self._key_window(k_m)) * tau
            )
        if self.scale_combine == "max":
            scores = torch.stack(scores_list, dim=0).max(dim=0).values
        else:
            pi = torch.softmax(self.scale_router(z), dim=-1)
            scores = torch.zeros_like(scores_list[0])
            for c, sc in enumerate(scores_list):
                scores = scores + pi[..., c : c + 1] * sc
        lag = self._lag_bias(x.device, x.dtype)
        if lag is not None:
            scores = scores + lag
        attn = torch.softmax(scores, dim=-1)
        copied = (attn * values).sum(-1)
        if self.cfg.gate == "confidence":
            ent = -(attn.clamp_min(1e-9).log() * attn).sum(-1, keepdim=True)
            mx = scores.max(-1, keepdim=True).values
            gate_in = torch.cat([z, mx, ent], dim=-1)
        else:
            gate_in = z
        gate = torch.sigmoid(self.gate(gate_in)).squeeze(-1)
        residual = self.gain * gate * copied
        return residual, attn

    def forward(
        self,
        x: Tensor,
        z: Tensor,
        banks: Tensor,
        innovation: Tensor | None = None,
    ):
        if self.scale_space:
            return self._forward_scale(x, z, banks, innovation)
        views = self._views(x, z, banks, innovation)
        q = self._project(views, key=False)
        k = self._project(self._shift_right(views), key=True)
        values = F.pad(x, (self.window - 1, 0)).unfold(1, self.window, 1)

        k_pad = F.pad(k, (0, 0, self.window - 1, 0))
        k_win = k_pad.unfold(1, self.window, 1).permute(0, 1, 3, 2)
        # (B,T,d,W) -> (B,T,W,d)
        tau = torch.exp(self.log_tau).clamp(0.1, 20.0)
        lag = self._lag_bias(x.device, x.dtype)

        attn = None
        copied = None
        for step in range(self.steps):
            scores = torch.einsum("btd,btwd->btw", q, k_win) * tau
            if lag is not None:
                scores = scores + lag
            attn = torch.softmax(scores, dim=-1)
            if self.readout == "quadratic":
                M = torch.einsum("btw,btwd,btwe->btde", values, k_win, k_win)
                r = torch.einsum("btde,bte->btd", M, q)
                copied = self.quad_out(r).squeeze(-1)
            else:
                copied = (attn * values).sum(-1)
            if step + 1 < self.steps:
                q = F.normalize(
                    q + copied.unsqueeze(-1) * self.step_dir, dim=-1
                )

        if self.cfg.gate == "confidence":
            ent = -(attn.clamp_min(1e-9).log() * attn).sum(-1, keepdim=True)
            mx = scores.max(-1, keepdim=True).values
            gate_in = torch.cat([z, mx, ent], dim=-1)
        else:
            gate_in = z
        gate = torch.sigmoid(self.gate(gate_in)).squeeze(-1)
        residual = self.gain * gate * copied
        return residual, attn
