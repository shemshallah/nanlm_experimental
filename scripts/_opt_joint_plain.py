#!/usr/bin/env python3
"""Temporary: differentiable tuning of JointBitHead scalars on plain cached-head objective."""
from __future__ import annotations
import argparse, copy, json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F
from binarylm.sscf_joint_diff import torch_logits_to_bit_logits, bytes_to_bits, bayes_router_configured_torch
from binarylm.sscf_unified import CausalRetrievalFusionHead
from scripts._offline_calib_eval import OfflineCalib, bpb, LN2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--router-lr", type=float, default=0.01)
    ap.add_argument("--out", default="/home/ubuntu/data/joint_overrides.json")
    ap.add_argument("--calib-online", action="store_true")
    ap.add_argument("--cache", default="")
    ap.add_argument("--init-overrides", default="")
    ap.add_argument("--channel-mode", default="old")
    a = ap.parse_args()
    oc = OfflineCalib(**({"cache": a.cache} if a.cache else {}))
    oc._set_channels(a.channel_mode)
    assert oc.align, "tuner expects full_byte_alignment cache"
    dev = oc.device
    init_ov = json.load(open(a.init_overrides)) if a.init_overrides else {}
    head0, cfg, portable0 = oc.build_head(init_ov)
    extra_views_cfg = copy.deepcopy(cfg.get("extra_router_views") or oc.extra_views)
    tgt = oc.tgt
    y_full = oc.y_full.float()
    can_raw = oc.can_logits
    nt_raw = {str(v["id"]): oc.nt_logits[str(v["id"])] for v in oc.nt_views}
    bytm_raw = {}
    for v in oc.bytm_views:
        vid = str(v["id"]); w = str(int(v.get("local_window", oc.static_window)))
        bytm_raw[vid] = oc.dual_logits[w]
    static_raw = oc.dual_logits[str(oc.static_window)]
    extra_raw = {str(v["id"]): oc.extra_logits[str(v["id"])] for v in oc.extra_views}
    # parameter module
    class P(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.log_can = torch.nn.Parameter(torch.tensor(math.log(float(head0.temp("canonical")))))
            self.log_static = torch.nn.Parameter(torch.tensor(math.log(float(head0.temp("static")))))
            self.log_nt = torch.nn.ParameterDict({vid: torch.nn.Parameter(torch.tensor(math.log(float(head0.temp(vid))))) for vid in nt_raw})
            self.log_bytm = torch.nn.ParameterDict({vid: torch.nn.Parameter(torch.tensor(math.log(float(head0.temp(vid))))) for vid in bytm_raw})
            self.log_extra = torch.nn.ParameterDict({str(v["id"]): torch.nn.Parameter(torch.tensor(math.log(float(v["bit_temperature"])))) for v in extra_views_cfg})
            self.fusion_specs = copy.deepcopy(cfg.get("fusion_experts") or [])
            self.fcw = torch.nn.ParameterDict()
            self.few = torch.nn.ParameterDict()
            for fe in self.fusion_specs:
                fname = str(fe.get("name", "wb"))
                self.fcw[fname] = torch.nn.Parameter(torch.tensor(float(fe.get("canonical_weight", 0.0))))
                for eid, w in (fe.get("external_weights") or {}).items():
                    self.few[f"{fname}::{eid}"] = torch.nn.Parameter(torch.tensor(float(w)))
            r = cfg["router"]
            alpha0 = float(r.get("alpha", 1.35)); gamma0 = float(r.get("gamma", 0.949))
            self.alpha_raw = torch.nn.Parameter(torch.tensor(math.log(math.expm1(max(alpha0 - 1e-4, 1e-6)))))
            sig = min(max(((min(max(gamma0, 0.751), 0.9989) - 0.75) / 0.249), 1e-4), 1 - 1e-4)
            self.gamma_raw = torch.nn.Parameter(torch.tensor(math.log(sig / (1 - sig))))
            pri = r.get("priors") or [0.0] * len(r["experts"])
            self.priors = torch.nn.Parameter(torch.tensor([float(x) for x in pri]))
        def alpha(self): return F.softplus(self.alpha_raw) + 1e-4
        def gamma(self): return 0.75 + 0.249 * torch.sigmoid(self.gamma_raw)
    pm = P().to(dev)
    cfh = oc.build_cfh({})
    for p in cfh.parameters(): p.requires_grad_(False)
    head_struct = head0
    ctx_bits = oc.ctx_bits
    ctx_meta = oc.ctx_meta
    word_bits = oc.word_bits
    word_meta = oc.word_meta
    aidx = next((i for i, x in enumerate(cfg["corpus_memory"]["alphas"]) if abs(float(x) - 1.0) < 1e-9), 0)
    router_ext_names = [str(n) for n in cfg["router"]["experts"]]
    fusion_specs = cfg.get("fusion_experts") or []
    view_names_bytm = [str(v["id"]) for v in oc.bytm_views]
    def forward(return_parts=False):
        canb = torch_logits_to_bit_logits(can_raw, tgt, torch.exp(pm.log_can))
        ext_bits = {}
        for v in oc.nt_views:
            vid = str(v["id"]); ext_bits[vid] = torch_logits_to_bit_logits(nt_raw[vid], tgt, torch.exp(pm.log_nt[vid]))
        for v in oc.bytm_views:
            vid = str(v["id"]); ext_bits[vid] = torch_logits_to_bit_logits(bytm_raw[vid], tgt, torch.exp(pm.log_bytm[vid]))
        static_bits = torch_logits_to_bit_logits(static_raw, tgt, torch.exp(pm.log_static))
        router_ext_bits = dict(ext_bits)
        for v in extra_views_cfg:
            vid = str(v["id"]); router_ext_bits[vid] = torch_logits_to_bit_logits(extra_raw[vid], tgt, torch.exp(pm.log_extra[vid]))
        fusion_bits = {}
        for fe in fusion_specs:
            fname = str(fe.get("name", "wb"))
            fb = pm.fcw[fname] * canb
            for eid in (fe.get("external_weights") or {}):
                fb = fb + pm.few[f"{fname}::{eid}"] * ext_bits[eid]
            fusion_bits[fname] = fb
        fusion_default = fusion_bits.get("wb", next(iter(fusion_bits.values())))
        static_fusion_bits = {}
        zlist = []
        for name in router_ext_names:
            if name in ("static_warm", "st"):
                zlist.append(static_bits)
            elif name in static_fusion_bits:
                zlist.append(static_fusion_bits[name])
            elif name in ("fusion", "wb"):
                zlist.append(fusion_bits.get("fusion", fusion_bits.get("wb", fusion_default)))
            elif name in fusion_bits:
                zlist.append(fusion_bits[name])
            elif name == "base":
                zlist.append(canb)
            elif name == "corpus_memory":
                zlist.append(ctx_bits[aidx])
            elif name in router_ext_bits:
                zlist.append(router_ext_bits[name])
            elif name in ("by", "byb") and "bytelm" in router_ext_bits:
                zlist.append(router_ext_bits["bytelm"])
            else:
                raise ValueError(name)
        z = torch.stack(zlist, dim=1)
        E = z.shape[1]
        zstream = z.permute(1, 0, 2, 3).reshape(1, E, oc.B * oc.T * 8)
        ystream = y_full.reshape(1, oc.B * oc.T * 8)
        router_bits = bayes_router_configured_torch(zstream, ystream, pm.alpha(), pm.gamma(), pm.priors).reshape(oc.B, oc.T, 8)
        slots = torch.stack([static_bits, canb] + [ext_bits[k] for k in sorted(ext_bits.keys())] +
                            [fusion_bits[k] for k in sorted(fusion_bits.keys())], dim=1)
        X = CausalRetrievalFusionHead.build_features(
            router_bits.float(), slots.float(), [ctx_bits[i] for i in range(ctx_bits.shape[0])], ctx_meta,
            [word_bits[i] for i in range(word_bits.shape[0])], word_meta, y_full)
        out = cfh(X.reshape(-1, cfh.fin), router_bits.reshape(-1).float()).reshape(oc.B, oc.T, 8)
        loss = F.binary_cross_entropy_with_logits(out, y_full)
        base_loss = F.binary_cross_entropy_with_logits(router_bits, y_full)
        if return_parts:
            return loss, base_loss, X, router_bits, out
        return loss, base_loss
    # first check forward matches OC.eval plain
    with torch.no_grad():
        loss0, base0, _, rb0, out0 = forward(True)
    ev0 = oc.eval({"online": {"enabled": False}}, want_base=True, want_segments=False)
    print("CHECK plain", round(bpb(out0, y_full), 8), "vs OC", round(ev0["score"], 8),
          "base", round(bpb(rb0, y_full), 8), "vs OCbase", round(ev0["base"], 8), flush=True)
    print("START plain_bpb", round(float(loss0.item() / LN2 * 8), 8), "base_bpb", round(float(base0.item() / LN2 * 8), 8), flush=True)
    groups = [
        ("scalar", [pm.log_can, pm.log_static] + list(pm.log_nt.values()) + list(pm.log_bytm.values()) + list(pm.log_extra.values()), a.lr),
        ("fusion", list(pm.fcw.values()) + list(pm.few.values()), a.lr),
        ("router", [pm.alpha_raw, pm.gamma_raw], a.router_lr),
        ("priors", [pm.priors], a.router_lr * 10.0),
    ]
    opt = torch.optim.Adam([{"params": ps, "lr": lr} for _, ps, lr in groups if ps], betas=(0.9, 0.99))
    best = float(loss0.item() / LN2 * 8); best_ov = None
    def export_ov():
        temps = {vid: float(torch.exp(pm.log_nt[vid]).detach().cpu()) for vid in nt_raw}
        temps.update({vid: float(torch.exp(pm.log_bytm[vid]).detach().cpu()) for vid in bytm_raw})
        fusion = {}
        for fe in fusion_specs:
            fname = str(fe.get("name", "wb"))
            fo = {"canonical_weight": float(pm.fcw[fname].detach().cpu()), "external_weights": {}}
            for eid in (fe.get("external_weights") or {}):
                fo["external_weights"][eid] = float(pm.few[f"{fname}::{eid}"].detach().cpu())
            fusion[fname] = fo
        return {
            "canonical_temp": float(torch.exp(pm.log_can).detach().cpu()),
            "static_temp": float(torch.exp(pm.log_static).detach().cpu()),
            "temps": temps,
            "extra_temps": {str(v["id"]): float(torch.exp(pm.log_extra[str(v["id"])]).detach().cpu()) for v in extra_views_cfg},
            "fusion": fusion,
            "router": {"alpha": float(pm.alpha().detach().cpu()), "gamma": float(pm.gamma().detach().cpu()),
                       "priors": [float(x) for x in pm.priors.detach().cpu().tolist()]},
        }
    t0 = time.monotonic()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        loss, base_loss = forward()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pname, pval in pm.named_parameters():
                if pname.startswith("log_"):
                    pval.clamp_(math.log(0.5), math.log(2.0))
                elif pname == "priors":
                    pval.clamp_(-16.0, 32.0)
                elif pname == "alpha_raw":
                    pval.clamp_(-5.0, 3.0)
                elif pname == "gamma_raw":
                    pval.clamp_(-4.0, 2.0)
                elif pname.startswith("fcw") or pname.startswith("few"):
                    pval.clamp_(-0.5, 2.0)
        if (step + 1) % 5 == 0 or step == 0 or step == a.steps - 1:
            with torch.no_grad():
                l, bl = forward()
                sc = float(l.item() / LN2 * 8); bsc = float(bl.item() / LN2 * 8)
            print("STEP", step + 1, "plain", round(sc, 8), "base", round(bsc, 8), "sec", round(time.monotonic() - t0, 1), flush=True)
            if sc < best:
                best = sc; best_ov = export_ov()
                Path(a.out).write_text(json.dumps(best_ov, indent=2) + "\n")
    print("BEST plain", round(best, 8), "saved", a.out, flush=True)
    Path("/home/ubuntu/data/joint_overrides_last.json").write_text(json.dumps(export_ov(), indent=2) + "\n")
    if a.calib_online and best_ov is not None:
        ev = oc.eval(dict(best_ov))
        print("ONLINE_EVAL best_ov", round(ev["score"], 8), "base", round(ev["base"], 8),
              [round(x, 6) for x in ev["segments"]], flush=True)


if __name__ == "__main__":
    main()
