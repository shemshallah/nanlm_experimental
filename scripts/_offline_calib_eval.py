#!/usr/bin/env python3
"""Temporary offline evaluator/tuner over cached raw calib logits + retrieval pack."""
from __future__ import annotations
import argparse, copy, json, math, time
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_external_unified import external_view_specs, _fusion_experts_from_config
from binarylm.sscf_joint_diff import (JointBitHead, torch_logits_to_bit_logits, bytes_to_bits,
                                     bayes_router_torch, bayes_router_configured_torch)
from binarylm.sscf_unified import (CausalRetrievalFusionHead, CausalBitSequenceFusionHead, normalize_online_adaptation_config)

LN2 = math.log(2.0)
CKPT = "/home/ubuntu/data/ckpt/sscf_unified_stream_v2_best/sscf_unified_external_byte_joint_best.pt"
CACHE = "/home/ubuntu/data/calib_raw_align.pt"


def bpb(pred, y):
    return float(F.binary_cross_entropy_with_logits(pred.float(), y.float()).item() / LN2 * 8.0)


class OfflineCalib:
    def __init__(self, ckpt=CKPT, cache=CACHE, device="cuda"):
        self.device = torch.device(device)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.ck = ck
        self.base_cfg = copy.deepcopy(ck["config"]["external_hybrid"])
        self.portable_cfg = copy.deepcopy(ck["config"].get("portable_static") or {})
        self.cf_cfg = copy.deepcopy(self.base_cfg.get("cached_fusion_head") or {})
        self.cfh_sd = {k.replace("_orig_mod.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                       for k, v in ck["weights"]["cached_fusion_head"].items()}
        del ck
        # persistent CPU copy for faster (still exact-BPB) online adaptation sweeps
        self._cfh_cpu = None
        self.cpu_online = False
        z = torch.load(cache, map_location="cpu", weights_only=False)
        self.stream_cfg = z["stream_cfg"]
        self.retrieval_v2 = bool(z.get("retrieval_v2", False))
        self.align = bool(self.stream_cfg.get("full_byte_alignment", False))
        self.static_window = int(z["static_window"])
        self.seg_np = z["seg_np"].numpy()
        self.seg = torch.from_numpy(self.seg_np.astype(np.int64)).to(self.device)
        self.B, self.T = self.seg.shape
        self.L = self.T if self.align else self.T - 1
        self.tgt = self.seg if self.align else self.seg[:, 1:]
        self.y_full = bytes_to_bits(self.seg)
        self.can_logits = z["can_logits"].to(self.device).float()
        self.nt_logits = {k: v.to(self.device).float() for k, v in z["nt_logits"].items()}
        self.dual_logits = {str(k): v.to(self.device).float() for k, v in z["dual_logits"].items()}
        self.extra_logits = {k: v.to(self.device).float() for k, v in z["extra_logits"].items()}
        self.ctx_bits_all = z["ctx_bits"].to(self.device).float()
        self.ctx_meta = z["ctx_meta"].to(self.device).long()
        self.word_bits_all = z["word_bits"].to(self.device).float()
        self.word_meta = z["word_meta"].to(self.device).long()
        self.channel_mode = "all"
        self._set_channels("all")
        # normalized view specs from base cfg
        self.nt_views = [dict(v) for v in external_view_specs(self.base_cfg) if v.get("kind") == "notokenlm"]
        self.bytm_views = [dict(v) for v in external_view_specs(self.base_cfg) if v.get("kind") == "bytelm_local64"]
        self.extra_views = copy.deepcopy(self.base_cfg.get("extra_router_views") or [])
        self.base_online = copy.deepcopy(self.base_cfg.get("online_adaptation") or {})
        self.base_router = copy.deepcopy(self.base_cfg.get("router") or {})
        self._bit_cache = {}

    def _set_channels(self, mode):
        self.channel_mode = mode
        if mode == "old":
            self.ctx_bits = self.ctx_bits_all[:3]
            self.word_bits = self.word_bits_all[:3]
        elif mode == "all":
            self.ctx_bits = self.ctx_bits_all
            self.word_bits = self.word_bits_all
        elif mode == "adaptive_only":
            self.ctx_bits = self.ctx_bits_all
            self.word_bits = self.word_bits_all[:3]
        elif mode == "wordbigram_only":
            self.ctx_bits = self.ctx_bits_all[:3]
            self.word_bits = self.word_bits_all
        else:
            raise ValueError(mode)
        self.pack = (self.ctx_bits, self.ctx_meta, self.word_bits, self.word_meta)

    def set_cfh_state(self, state_or_path, kind=None, hid=None, fin=None, dropout=0.0):
        if isinstance(state_or_path, str):
            st = torch.load(state_or_path, map_location="cpu", weights_only=False)
        else:
            st = state_or_path
        sd = st.get("state_dict", st)
        sd = {str(k).replace("_orig_mod.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
        if kind is None:
            kind = st.get("kind", "mlp") if isinstance(st, dict) else "mlp"
        if hid is None:
            hid = int(st.get("hid", self.cf_cfg.get("hid", 128))) if isinstance(st, dict) else int(self.cf_cfg.get("hid", 128))
        if fin is None:
            if "inp.0.weight" in sd:
                fin = int(sd["inp.0.weight"].shape[1]) - 16
            elif "net.0.weight" in sd:
                fin = int(sd["net.0.weight"].shape[1])
            else:
                fin = int(st.get("fin", self.cf_cfg.get("fin", 39))) if isinstance(st, dict) else int(self.cf_cfg.get("fin", 39))
        kind = str(kind).lower()
        if kind in ("seq", "sequence", "gru", "bit_sequence_gru", "sequence_gru"):
            kind = "bit_sequence_gru"
        self.cf_cfg = {"fin": int(fin), "hid": int(hid), "kind": kind, "dropout": float(dropout)}
        self.cfh_sd = sd
        self._cfh_cpu = None

    def bit_logits(self, name, raw, temp):
        key = (name, round(float(temp), 8))
        if key not in self._bit_cache:
            self._bit_cache[key] = torch_logits_to_bit_logits(raw, self.tgt, float(temp))
        return self._bit_cache[key]

    def build_head(self, ov=None):
        ov = ov or {}
        cfg = copy.deepcopy(self.base_cfg)
        portable = copy.deepcopy(self.portable_cfg)
        if "canonical_temp" in ov:
            cfg["canonical"]["bit_temperature"] = float(ov["canonical_temp"])
        if "static_temp" in ov:
            portable["bit_temperature"] = float(ov["static_temp"])
        temps = ov.get("temps") or {}
        if temps:
            for bb in cfg.get("backbones") or []:
                for v in bb.get("views", []) or []:
                    if str(v.get("id")) in temps:
                        v["bit_temperature"] = float(temps[str(v["id"])])
        if "extra_temps" in ov:
            for v in cfg.get("extra_router_views") or []:
                if str(v.get("id")) in ov["extra_temps"]:
                    v["bit_temperature"] = float(ov["extra_temps"][str(v["id"])])
        fusion_ov = ov.get("fusion") or {}
        if fusion_ov:
            for fe in cfg.get("fusion_experts") or []:
                fname = str(fe.get("name", "wb"))
                if fname in fusion_ov:
                    fo = fusion_ov[fname]
                    if "canonical_weight" in fo:
                        fe["canonical_weight"] = float(fo["canonical_weight"])
                    for eid, w in (fo.get("external_weights") or {}).items():
                        fe["external_weights"][eid] = float(w)
        router_ov = ov.get("router") or {}
        r = cfg.setdefault("router", {})
        for k in ("alpha", "gamma"):
            if k in router_ov:
                r[k] = float(router_ov[k])
        if "priors" in router_ov:
            r["priors"] = [float(x) for x in router_ov["priors"]]
        if "online" in ov:
            cfg["online_adaptation"] = copy.deepcopy(ov["online"])
        head = JointBitHead(cfg, portable).to(self.device).eval()
        return head, cfg, portable

    def build_cfh(self, ov=None):
        fin = int(self.cf_cfg.get("fin", 39)); hid = int(self.cf_cfg.get("hid", 128))
        kind = str(self.cf_cfg.get("kind", "mlp")).lower()
        if kind in ("bit_sequence_gru", "sequence_gru", "seq", "gru", "sequence"):
            cfh = CausalBitSequenceFusionHead(fin, hid, int(self.cf_cfg.get("num_layers", 1)),
                                              float(self.cf_cfg.get("dropout", 0.0))).to(self.device).eval()
        else:
            cfh = CausalRetrievalFusionHead(fin, hid).to(self.device).eval()
        cfh.load_state_dict(self.cfh_sd, strict=True)
        return cfh

    @torch.no_grad()
    def eval(self, ov=None, want_base=True, want_segments=True):
        ov = ov or {}
        head, cfg, portable = self.build_head(ov)
        # expert bits
        canb = self.bit_logits("canonical", self.can_logits, float(head.temp("canonical")))
        ext_bits = {}
        for v in self.nt_views:
            vid = str(v["id"])
            ext_bits[vid] = self.bit_logits(vid, self.nt_logits[vid], float(head.temp(vid)))
        for v in self.bytm_views:
            vid = str(v["id"])
            w = str(int(v.get("local_window", self.static_window)))
            ext_bits[vid] = self.bit_logits("dual_" + w, self.dual_logits[w], float(head.temp(vid)))
        static_bits = self.bit_logits("static", self.dual_logits[str(self.static_window)], float(head.temp("static")))
        router_ext_bits = dict(ext_bits)
        for v in self.extra_views:
            vid = str(v["id"])
            raw = self.extra_logits[vid]
            router_ext_bits[vid] = self.bit_logits("extra_" + vid, raw, float(v.get("bit_temperature", 1.0)))
        fusion_bits, fusion_default, static_fusion_bits = head.fusion_from_bits(canb, ext_bits, static_bits)
        # retrieval experts
        retrieval_bits = {}
        retr_names = [str(n) for n in cfg["router"]["experts"] if str(n).startswith("corpus_memory")]
        if retr_names:
            aidx = 0 if self.retrieval_v2 else next((i for i, a in enumerate(cfg["corpus_memory"]["alphas"]) if abs(float(a) - 1.0) < 1e-9), 0)
            slice_ = slice(None) if self.align else slice(1, None)
            for nm in retr_names:
                if nm == "corpus_memory":
                    arr = self.ctx_bits[aidx]
                else:
                    raise ValueError("unsupported retrieval expert in offline cache: " + nm)
                retrieval_bits[nm] = arr[:, slice_, :] if self.align else arr[:, slice_, :]
            retrieval_arg = retrieval_bits[retr_names[0]] if len(retr_names) == 1 and retr_names[0] == "corpus_memory" else retrieval_bits
        else:
            retrieval_arg = None
        z = head.router_expert_stack(static_bits, fusion_bits, fusion_default, static_fusion_bits,
                                     router_ext_bits, canb, retrieval_bits=retrieval_arg)
        E = z.shape[1]
        z_bits_full = z if self.align else F.pad(z, (0, 0, 1, 0))
        if bool(cfg.get("stream_state_carry", False)):
            zstream = z_bits_full.permute(1, 0, 2, 3).reshape(1, E, self.B * self.T * 8)
            ystream = self.y_full.reshape(1, self.B * self.T * 8)
            router_bits = bayes_router_configured_torch(
                zstream, ystream, head.alpha(), head.gamma(), head.router_priors,
                per_bit_positions=bool(cfg["router"].get("per_bit_positions", False))).reshape(self.B, self.T, 8)
        else:
            zf = z_bits_full.permute(1, 0, 2, 3).reshape(self.B, E, self.T * 8)
            yf = self.y_full.reshape(self.B, self.T * 8)
            router_bits = bayes_router_configured_torch(
                zf, yf, head.alpha(), head.gamma(), head.router_priors,
                per_bit_positions=bool(cfg["router"].get("per_bit_positions", False))).reshape(self.B, self.T, 8)
        base_bpb = bpb(router_bits, self.y_full) if want_base else None
        slots = head.expert_slots_for_extension(static_bits, canb, ext_bits, fusion_bits)
        slots_full = slots if self.align else F.pad(slots, (0, 0, 1, 0))
        cfh = self.build_cfh(ov)
        X = CausalRetrievalFusionHead.build_features(
            router_bits.float(), slots_full.float(), [self.ctx_bits[i] for i in range(self.ctx_bits.shape[0])],
            self.ctx_meta, [self.word_bits[i] for i in range(self.word_bits.shape[0])], self.word_meta,
            self.y_full.float())
        online_cfg = normalize_online_adaptation_config(cfg.get("online_adaptation") or {})
        if getattr(cfh, "is_sequence_head", False):
            out_full = cfh(X, router_bits.float(), self.y_full.float(),
                           stream_carry=bool(cfg.get("stream_state_carry", False)))
            pred = router_bits.clone()
            if self.align:
                pred[:, :, :] = out_full.to(pred.dtype)
            else:
                pred[:, 1:, :] = out_full[:, 1:, :].to(pred.dtype)
        elif online_cfg.get("enabled", False):
            if self.cpu_online:
                if self._cfh_cpu is None:
                    self._cfh_cpu = self.build_cfh(ov).cpu()
                    for p in self._cfh_cpu.parameters():
                        p.requires_grad_(False)
                if bool(cfg.get("stream_state_carry", False)):
                    Xs = X.reshape(1, self.B * self.T, 8, X.shape[-1]).cpu()
                    rs = router_bits.float().reshape(1, self.B * self.T, 8).cpu()
                    ys = self.y_full.float().reshape(1, self.B * self.T, 8).cpu()
                    out_full = self._cfh_cpu.forward_online(Xs, rs, ys, online_cfg).reshape(self.B, self.T, 8).to(self.device)
                else:
                    out_full = torch.stack([
                        self._cfh_cpu.forward_online(X[j:j + 1].cpu(), router_bits[j:j + 1].float().cpu(),
                                                     self.y_full[j:j + 1].float().cpu(), online_cfg)[0]
                        for j in range(self.B)], 0).to(self.device)
            else:
                if bool(cfg.get("stream_state_carry", False)):
                    Xs = X.reshape(1, self.B * self.T, 8, X.shape[-1])
                    rs = router_bits.float().reshape(1, self.B * self.T, 8)
                    ys = self.y_full.float().reshape(1, self.B * self.T, 8)
                    out_full = cfh.forward_online(Xs, rs, ys, online_cfg).reshape(self.B, self.T, 8)
                else:
                    out_full = torch.stack([
                        cfh.forward_online(X[j:j + 1], router_bits[j:j + 1].float(), self.y_full[j:j + 1].float(), online_cfg)[0]
                        for j in range(self.B)], 0)
            pred = router_bits.clone()
            if self.align:
                pred[:, :, :] = out_full.to(pred.dtype)
            else:
                pred[:, 1:, :] = out_full[:, 1:, :].to(pred.dtype)
        else:
            fin = cfh.fin
            pred = router_bits.clone()
            if self.align:
                out = cfh(X.reshape(-1, fin), router_bits.reshape(-1).float()).reshape(self.B, self.T, 8)
                pred[:, :, :] = out
            else:
                out = cfh(X[:, 1:, :, :].reshape(-1, fin), router_bits[:, 1:, :].reshape(-1).float()).reshape(self.B, self.T - 1, 8)
                pred[:, 1:, :] = out
        score = bpb(pred, self.y_full)
        segs = [bpb(pred[j], self.y_full[j]) for j in range(self.B)] if want_segments else None
        return {"score": score, "base": base_bpb, "segments": segs, "pred": pred, "router_bits": router_bits,
                "head": head, "X": X, "slots_full": slots_full, "cfh": cfh, "z": z}

    def solo_experts(self, ov=None):
        ov = ov or {}
        head, cfg, portable = self.build_head(ov)
        canb = self.bit_logits("canonical", self.can_logits, float(head.temp("canonical")))
        ext_bits = {}
        for v in self.nt_views:
            vid = str(v["id"]); ext_bits[vid] = self.bit_logits(vid, self.nt_logits[vid], float(head.temp(vid)))
        for v in self.bytm_views:
            vid = str(v["id"]); w = str(int(v.get("local_window", self.static_window)))
            ext_bits[vid] = self.bit_logits("dual_" + w, self.dual_logits[w], float(head.temp(vid)))
        static_bits = self.bit_logits("static", self.dual_logits[str(self.static_window)], float(head.temp("static")))
        router_ext_bits = dict(ext_bits)
        for v in self.extra_views:
            vid = str(v["id"]); router_ext_bits[vid] = self.bit_logits("extra_" + vid, self.extra_logits[vid], float(v.get("bit_temperature", 1.0)))
        fusion_bits, fusion_default, static_fusion_bits = head.fusion_from_bits(canb, ext_bits, static_bits)
        outs = {"canonical": canb, "static_bits": static_bits}
        outs.update({"ext:" + k: v for k, v in ext_bits.items()})
        outs.update({"router_ext:" + k: v for k, v in router_ext_bits.items()})
        outs.update({"fusion:" + k: v for k, v in fusion_bits.items()})
        aidx = 0 if self.retrieval_v2 else next((i for i, a in enumerate(cfg["corpus_memory"]["alphas"]) if abs(float(a) - 1.0) < 1e-9), 0)
        slice_ = slice(None) if self.align else slice(1, None)
        for i in range(self.ctx_bits.shape[0]):
            arr = self.ctx_bits[i][:, slice_, :]
            if not self.align:
                arr = F.pad(arr, (0, 0, 1, 0))
            outs[f"ctx{i}"] = arr
        for i in range(self.word_bits.shape[0]):
            arr = self.word_bits[i][:, slice_, :]
            if not self.align:
                arr = F.pad(arr, (0, 0, 1, 0))
            outs[f"word{i}"] = arr
        res = {}
        for k, v in outs.items():
            if not self.align:
                v = F.pad(v, (0, 0, 1, 0))
            res[k] = bpb(v, self.y_full)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--candidates", default="[]")
    ap.add_argument("--solo", action="store_true")
    a = ap.parse_args()
    oc = OfflineCalib(cache=a.cache)
    t0 = time.monotonic()
    base = oc.eval({})
    print("BASELINE", round(base["score"], 8), "base_router", round(base["base"], 8),
          [round(x, 6) for x in base["segments"]], "sec", round(time.monotonic() - t0, 2), flush=True)
    if a.solo:
        t1 = time.monotonic()
        solo = oc.solo_experts({})
        for k, v in sorted(solo.items(), key=lambda kv: kv[1]):
            print("SOLO", k, round(v, 6), flush=True)
        print("SOLO_DONE sec", round(time.monotonic() - t1, 2), flush=True)
    for cand in json.loads(a.candidates):
        name = cand.pop("name", "cand")
        t1 = time.monotonic()
        ev = oc.eval(cand)
        print("CAND", name, round(ev["score"], 8), "base_router", round(ev["base"], 8),
              [round(x, 6) for x in ev["segments"]], "sec", round(time.monotonic() - t1, 2), flush=True)


if __name__ == "__main__":
    main()
