"""Differentiable torch joint-training utilities for the unified SSCF system.

This module provides GPU-friendly, strictly causal and fully differentiable
replacements for the numpy/C inference pieces used by the unified portable
bit-first architecture:

  * vectorized byte-probability -> conditional-bit conversion
  * differentiable multi-timescale Bayesian bit router (closed-form chunk scan)
  * trainable bit-head parameters (bit temperatures, fusion expert weights,
    static-fusion weights, router alpha/gamma/priors) whose values are written
    back into the unified checkpoint config after training.

All tensors are batch-first and float32 unless noted.  Bit order is MSB-first
within each byte and target bytes are always shifted by one byte relative to
the logits (byte t+1 is predicted from context through byte t).
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from binarylm.sscf_external_unified import (
    _fusion_experts_from_config,
    external_view_specs,
)


# ---------------------------------------------------------------------------
# Conditional byte-to-bit conversion
# ---------------------------------------------------------------------------
def torch_logits_to_bit_logits(logits: torch.Tensor, target_bytes: torch.Tensor,
                               temperature: float = 1.0, clip: float = 8.0) -> torch.Tensor:
    """Differentiable causal conditional-bit conversion.

    Parameters
    ----------
    logits : [B, L, 256] float tensor of next-byte logits aligned with targets
    target_bytes : [B, L] integer tensor of the observed target bytes (0..255)
    temperature : positive logit temperature applied before softmax
    clip : per-bit logit clamp (matches ``probs_to_bit_logits``'s inner clamp)

    Returns
    -------
    bit_logits : [B, L, 8] float32 conditional bit logits, MSB-first.  For bit
        ``b`` the prefix consists of target bits ``0..b-1`` of the same target
        byte, so no future bit can influence an earlier bit.
    """
    if logits.ndim != 3 or logits.shape[-1] != 256:
        raise ValueError(f"expected logits [B,L,256], got {tuple(logits.shape)}")
    B, L, _ = logits.shape
    if target_bytes.shape != (B, L):
        raise ValueError(f"target_bytes shape mismatch: {tuple(target_bytes.shape)}")
    dev = logits.device
    tscale = temperature.float() if torch.is_tensor(temperature) else float(temperature)
    p = torch.softmax(logits.float() * tscale, dim=-1).double()
    c = torch.cat([p.new_zeros((B, L, 1)), p.cumsum(dim=-1)], dim=-1)  # [B,L,257]
    ys = target_bytes.to(device=dev, dtype=torch.long)
    bits = []
    for b in range(8):
        width = 1 << (8 - b)
        prefix = ys >> (8 - b)
        lo = prefix * width
        mid = lo + (width >> 1)
        hi = lo + width
        m0 = c.gather(-1, mid.unsqueeze(-1)).squeeze(-1) - c.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
        m1 = c.gather(-1, hi.unsqueeze(-1)).squeeze(-1) - c.gather(-1, mid.unsqueeze(-1)).squeeze(-1)
        p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9)
        p1 = p1.clamp(1e-7, 1.0 - 1e-7)
        bits.append(torch.log(p1 / (1.0 - p1)).clamp(-clip, clip))
    return torch.stack(bits, dim=-1).float()


def bytes_to_bits(seg: torch.Tensor) -> torch.Tensor:
    """[B,T] uint/long segment -> [B,T,8] float32 MSB-first bit labels."""
    shifts = torch.arange(7, -1, -1, device=seg.device, dtype=torch.long)
    return ((seg.long().unsqueeze(-1) >> shifts) & 1).float()


# ---------------------------------------------------------------------------
# Differentiable Bayesian bit router
# ---------------------------------------------------------------------------
def bayes_router_torch(z: torch.Tensor, y: torch.Tensor,
                       alpha: torch.Tensor, gamma: torch.Tensor,
                       priors: torch.Tensor, chunk: int = 128) -> torch.Tensor:
    """Differentiable exact equivalent of ``bayes_tier_router``.

    Parameters
    ----------
    z : [B, E, N] expert bit logits
    y : [B, N] observed bit labels in {0,1}
    alpha, gamma : scalar tensors (gamma must be > 0; for gamma<1 exponential
        forgetting is exact)
    priors : [E] log2 prior weights (only differences matter)
    chunk : length of numerically-safe parallel chunk for the exponential scan.

    Returns
    -------
    out : [B, N] mixed bit logits.
    """
    if z.ndim != 3:
        raise ValueError(f"expected z [B,E,N], got {tuple(z.shape)}")
    B, E, N = z.shape
    if y.shape != (B, N):
        raise ValueError(f"y shape mismatch: {tuple(y.shape)}")
    dev = z.device
    dtype = torch.float32
    zc = z.float().clamp(-30.0, 30.0)
    yf = y.float()
    # log2 probabilities, numerically stable for large |z|
    inv_ln2 = 1.0 / math.log(2.0)
    logp1 = F.logsigmoid(zc) * inv_ln2
    logp0 = F.logsigmoid(-zc) * inv_ln2
    ll = logp1 * yf[:, None, :] + logp0 * (1.0 - yf[:, None, :])   # [B,E,N]

    C = int(chunk)
    Np = ((N + C - 1) // C) * C
    if Np > N:
        ll = F.pad(ll, (0, Np - N))
    nC = Np // C
    ll = ll.view(B, E, nC, C)

    alpha = alpha.float()
    gamma = gamma.float().clamp(min=0.05, max=0.999999)
    pri = priors.float().view(1, E)
    # raw update at bit t: raw_{t+1} = gamma * (raw_t + alpha * ll_t)
    # Within a chunk starting from raw state r:
    #   raw_k = gamma^k * (r + alpha * sum_{j<k} gamma^{-j} ll_j)
    k = torch.arange(C, device=dev, dtype=dtype)
    # Use exp(k*log(gamma)) so gamma remains differentiable and positive.
    logg = torch.log(gamma)
    gpow_pos = torch.exp(k * logg)              # gamma^k
    gpow_neg = torch.exp(-k * logg)             # gamma^{-k}
    gpow_neg = gpow_neg.clamp(max=1e12)
    gC = torch.exp(float(C) * logg)

    r = pri.expand(B, E).clone()                # raw state at chunk start
    outs = []
    for c in range(nC):
        llc = ll[:, :, c, :]
        scaled = llc * gpow_neg.view(1, 1, C)
        cy = torch.cumsum(scaled, dim=-1)
        excl = cy - scaled                      # sum_{j<k}
        raw_c = gpow_pos.view(1, 1, C) * (r.unsqueeze(-1) + alpha * excl)
        outs.append(raw_c)
        # raw at end of chunk = gamma^C * (r + alpha * sum_j gamma^{-j} ll_j)
        r = gC * (r + alpha * cy[..., -1])

    raw = torch.cat(outs, dim=-1)[:, :, :N]     # [B,E,N]
    m = raw.amax(dim=1, keepdim=True)
    e = torch.exp2(raw - m)
    w = e / e.sum(dim=1, keepdim=True).clamp_min(1e-30)
    p = torch.sigmoid(zc)
    pmix = (w * p).sum(dim=1).clamp(1e-9, 1.0 - 1e-9)
    return torch.log(pmix / (1.0 - pmix))


# ---------------------------------------------------------------------------
# Trainable bit-first head
# ---------------------------------------------------------------------------
class JointBitHead(nn.Module):
    """Trainable parameters of the bit conversion / fusion / router stage.

    Parameterization is initialized exactly from the unified checkpoint config:
      * bit temperatures (canonical, static, each external view) are exp(raw)
      * fusion weights (canonical + each external term) are free scalars
      * optional static-fusion weights/terms are free scalars
      * router alpha = softplus(raw), gamma = 0.75 + 0.249*sigmoid(raw),
        priors are log2 weights updated directly.

    ``export_config_patch`` writes current parameter values back into a deep
    copy of the unified config so the existing portable inference path uses the
    trained bit architecture immediately after reload.
    """

    def __init__(self, external_cfg: Dict[str, Any], portable_cfg: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.external_cfg = external_cfg
        self.portable_cfg = portable_cfg or {}
        self.fusion_specs = copy.deepcopy(_fusion_experts_from_config(external_cfg))
        self.static_fusion_specs = copy.deepcopy(external_cfg.get("static_fusion_experts") or [])
        self.view_specs = copy.deepcopy(external_view_specs(external_cfg))
        self.router_cfg = copy.deepcopy(external_cfg["router"])

        temps: Dict[str, nn.Parameter] = {}
        can_t = float((external_cfg.get("canonical") or {}).get("bit_temperature", 1.0))
        temps["canonical"] = nn.Parameter(torch.tensor(math.log(max(can_t, 1e-6))))
        stat_t = float((portable_cfg or {}).get("bit_temperature", 1.0))
        temps["static"] = nn.Parameter(torch.tensor(math.log(max(stat_t, 1e-6))))
        for v in self.view_specs:
            vid = str(v["id"])
            vt = float(v.get("bit_temperature", 1.0))
            temps[vid] = nn.Parameter(torch.tensor(math.log(max(vt, 1e-6))))
        self.temps = nn.ParameterDict(temps)

        self.fusion_cw = nn.ParameterDict()
        self.fusion_ew = nn.ParameterDict()
        for fe in self.fusion_specs:
            fname = str(fe.get("name", "wb"))
            cw = float(fe.get("canonical_weight", (external_cfg.get("canonical") or {}).get("fusion_weight", 0.0)))
            self.fusion_cw[fname] = nn.Parameter(torch.tensor(cw, dtype=torch.float32))
            for eid, w in (fe.get("external_weights") or {}).items():
                self.fusion_ew[f"{fname}::{eid}"] = nn.Parameter(torch.tensor(float(w), dtype=torch.float32))

        self.static_fusion_sw = nn.ParameterDict()
        self.static_fusion_tw = nn.ParameterDict()
        for sfe in self.static_fusion_specs:
            sname = str(sfe["name"])
            self.static_fusion_sw[sname] = nn.Parameter(torch.tensor(float(sfe.get("static_weight", 0.0))))
            for tname, w in (sfe.get("terms") or {}).items():
                self.static_fusion_tw[f"{sname}::{tname}"] = nn.Parameter(torch.tensor(float(w)))

        alpha0 = float(self.router_cfg.get("alpha", 0.25))
        gamma0 = float(self.router_cfg.get("gamma", 1.0))
        self.router_alpha_raw = nn.Parameter(torch.tensor(self._inv_softplus(max(alpha0 - 1e-4, 1e-6))))
        # gamma in (0.75, 0.999) to keep the closed-form scan numerically safe
        sig = (min(max(gamma0, 0.751), 0.9989) - 0.75) / 0.249
        sig = min(max(sig, 1e-4), 1.0 - 1e-4)
        self.router_gamma_raw = nn.Parameter(torch.tensor(math.log(sig / (1.0 - sig))))
        pri = self.router_cfg.get("priors")
        E = len(self.router_cfg["experts"])
        if pri is None:
            pv = torch.zeros(E, dtype=torch.float32)
            pv[0] = 1.0
        else:
            pv = torch.tensor([float(x) for x in pri], dtype=torch.float32)
        if pv.numel() != E:
            raise ValueError("router priors length mismatch")
        self.router_priors = nn.Parameter(pv)

    @staticmethod
    def _inv_softplus(x: float) -> float:
        return float(math.log(math.expm1(x))) if x > 20 else float(x + math.log1p(math.exp(-x))) if x < -20 else float(math.log(math.expm1(x)))

    # ---- constrained / scalar views ----
    def temp(self, name: str) -> torch.Tensor:
        return torch.exp(self.temps[name])

    def alpha(self) -> torch.Tensor:
        return F.softplus(self.router_alpha_raw) + 1e-4

    def gamma(self) -> torch.Tensor:
        return 0.75 + 0.249 * torch.sigmoid(self.router_gamma_raw)

    def fusion_weights(self, fe: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        fname = str(fe.get("name", "wb"))
        cw = self.fusion_cw[fname]
        ew = {}
        for eid in (fe.get("external_weights") or {}):
            ew[eid] = self.fusion_ew[f"{fname}::{eid}"]
        return cw, ew

    def static_fusion_weights(self, sfe: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        sname = str(sfe["name"])
        sw = self.static_fusion_sw[sname]
        tw = {}
        for tname in (sfe.get("terms") or {}):
            tw[tname] = self.static_fusion_tw[f"{sname}::{tname}"]
        return sw, tw

    # ---- fusion + router assembly ----
    def fusion_from_bits(self, canb: torch.Tensor, ext_bits: Dict[str, torch.Tensor],
                         static_bits: torch.Tensor):
        fusion_bits: Dict[str, torch.Tensor] = {}
        for fe in self.fusion_specs:
            fname = str(fe.get("name", "wb"))
            cw, ew = self.fusion_weights(fe)
            fb = cw * canb
            for eid, w in ew.items():
                if eid not in ext_bits:
                    raise ValueError(f"fusion expert {fname} missing external view {eid}")
                fb = fb + w * ext_bits[eid]
            fusion_bits[fname] = fb
        fusion_default = fusion_bits.get("wb", next(iter(fusion_bits.values())))
        static_fusion_bits: Dict[str, torch.Tensor] = {}
        for sfe in self.static_fusion_specs:
            sname = str(sfe["name"])
            sw, tw = self.static_fusion_weights(sfe)
            fb = sw * static_bits
            for tname, w in tw.items():
                if tname in ext_bits:
                    fb = fb + w * ext_bits[tname]
                elif tname in fusion_bits:
                    fb = fb + w * fusion_bits[tname]
                else:
                    raise ValueError(f"static fusion expert {sname} missing term {tname}")
            static_fusion_bits[sname] = fb
        return fusion_bits, fusion_default, static_fusion_bits

    def router_expert_stack(self, static_bits: torch.Tensor, fusion_bits: Dict[str, torch.Tensor],
                            fusion_default: torch.Tensor, static_fusion_bits: Dict[str, torch.Tensor],
                            ext_bits: Dict[str, torch.Tensor], canb: torch.Tensor) -> torch.Tensor:
        zlist: List[torch.Tensor] = []
        for name in self.router_cfg["experts"]:
            if name in ("static_warm", "st"):
                zlist.append(static_bits)
            elif name in static_fusion_bits:
                zlist.append(static_fusion_bits[name])
            elif name in ("fusion", "wb"):
                if "fusion" in fusion_bits:
                    zlist.append(fusion_bits["fusion"])
                elif "wb" in fusion_bits:
                    zlist.append(fusion_bits["wb"])
                else:
                    zlist.append(fusion_default)
            elif name in fusion_bits:
                zlist.append(fusion_bits[name])
            elif name == "base":
                zlist.append(canb)
            elif name in ext_bits:
                zlist.append(ext_bits[name])
            elif name in ("by", "byb") and "bytelm" in ext_bits:
                zlist.append(ext_bits["bytelm"])
            else:
                raise ValueError(f"unknown router expert: {name}")
        return torch.stack(zlist, dim=1)   # [B,E,L,8]

    def expert_slots_for_extension(self, static_bits: torch.Tensor, canb: torch.Tensor,
                                   ext_bits: Dict[str, torch.Tensor],
                                   fusion_bits: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Assemble [B,E_slot,L,8] in exact pack_expert_bits_for_self order."""
        arrs = [static_bits, canb]
        for k in sorted(ext_bits.keys()):
            arrs.append(ext_bits[k])
        for k in sorted(fusion_bits.keys()):
            arrs.append(fusion_bits[k])
        return torch.stack(arrs, dim=1)

    # ---- config export ----
    def export_config_patch(self) -> Dict[str, Any]:
        ext = copy.deepcopy(self.external_cfg)
        can = ext.setdefault("canonical", {})
        can["bit_temperature"] = float(torch.exp(self.temps["canonical"]).detach().cpu())
        # view bit temperatures (preserve unified backbones schema)
        temp_map = {str(v["id"]): float(torch.exp(self.temps[str(v["id"])]).detach().cpu())
                    for v in self.view_specs}
        if "backbones" in ext:
            for bb in ext["backbones"]:
                for v in bb.get("views", []) or []:
                    vid = str(v.get("id"))
                    if vid in temp_map:
                        v["bit_temperature"] = temp_map[vid]
        # fusion experts
        fmap = {}
        for fe in self.fusion_specs:
            fname = str(fe["name"])
            fmap[fname] = {
                "canonical_weight": float(self.fusion_cw[fname].detach().cpu()),
                "external_weights": {eid: float(self.fusion_ew[f"{fname}::{eid}"].detach().cpu())
                                     for eid in (fe.get("external_weights") or {})},
            }
        for fe in ext.get("fusion_experts") or []:
            fname = str(fe.get("name", "wb"))
            if fname in fmap:
                fe["canonical_weight"] = fmap[fname]["canonical_weight"]
                for eid in (fe.get("external_weights") or {}):
                    fe["external_weights"][eid] = fmap[fname]["external_weights"][eid]
        for sfe in ext.get("static_fusion_experts") or []:
            sname = str(sfe["name"])
            sfe["static_weight"] = float(self.static_fusion_sw[sname].detach().cpu())
            for tname in (sfe.get("terms") or {}):
                sfe["terms"][tname] = float(self.static_fusion_tw[f"{sname}::{tname}"].detach().cpu())
        r = ext.setdefault("router", {})
        r["alpha"] = float(self.alpha().detach().cpu())
        r["gamma"] = float(self.gamma().detach().cpu())
        r["priors"] = [float(x) for x in self.router_priors.detach().cpu().tolist()]

        portable_patch = {
            "bit_temperature": float(torch.exp(self.temps["static"]).detach().cpu()),
        }
        return {"external_hybrid": ext, "portable_static": portable_patch}
