"""Unified SSCF external byte-backbone hybrid.

Promotes the external byte-backbone route into the canonical unified SSCF
stack.  The canonical frozen 50M base, wiki experts, M3 static feature expert
and exact conditional-bit converter are retained unchanged.  Frozen external
byte-level models are added as follows:

  1. Each external backbone scores the 2048-byte segment as next-byte logits.
  2. Canonical and external byte logits are temperature-scaled *before* the
     exact canonical conditional-bit conversion.
  3. The selected canonical + NoTokenLM bit logits form a fused bit expert
     ``wb``; the fused expert is repeated in the Bayesian router (selected on
     ``train_calib__0..3``) and bytelm-local64 is added as a separate router
     expert.  The resulting bit logits are scored against the M3 bit labels.

No external weights are stored in the small unified checkpoint.  They are
downloaded lazily from their upstream Apache-2.0 releases and verified by
SHA-256 when configured.  All evaluation/tuning protocol constants remain
under train-calib selection; panel artifacts are only scored after the fixed
configuration is promoted.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from binarylm.sscf_retrieval_unified import probs_to_bit_logits
    from binarylm.sscf_unified import SSCFUnifiedSystem, bayes_tier_router, bpb
except ImportError:  # pragma: no cover
    from sscf_retrieval_unified import probs_to_bit_logits
    from sscf_unified import SSCFUnifiedSystem, bayes_tier_router, bpb


DEFAULT_EXTERNAL_HYBRID_CONFIG = {
    "version": 1,
    "name": "SSCF Unified External Byte Hybrid",
    "protocol": {
        "selection": "train_calib__0..3 only; panels evaluated once after selection",
        "calibration_span": [17_500_000, 17_508_192],
        "holdout_bytes": 2_000_000,
        "segment_bytes": 2048,
    },
    "experts": [
        {
            "id": "notokenlm",
            "kind": "notokenlm",
            "model_id": "VeroLM/NoTokenLM-Gen-5.5",
            "license": "Apache-2.0",
            "params": 168_862_668,
            "bit_temperature": 1.1,
            "fusion_weight": 0.9,
            "note": "custom RWKV-7 + gated-attention hybrid byte LM (tokenizer-free)",
        },
        {
            "id": "bytelm",
            "kind": "bytelm_local64",
            "repo_url": "https://github.com/AsadullahMaliyawala/bytelm-local64/archive/refs/heads/main.tar.gz",
            "checkpoint_url": "https://huggingface.co/Asadullah1569/bytelm-local64-350m/resolve/main/matched350m_local64.pt",
            "checkpoint_sha256": "5080ed9b27bf491465b335f8dff6ceea200ec52d1e7fe4bcbd08a9cb35d0bd0a",
            "license": "Apache-2.0",
            "params": 351_286_528,
            "bit_temperature": 1.2,
            "fusion_weight": 0.0,
            "model_config": {
                "d_model": 1024,
                "n_heads": 16,
                "n_layers": 26,
                "ffn_mult": 4,
                "dropout": 0.0,
                "pool_factor": 4,
                "vocab_size": 256,
                "max_len": 2048,
                "pos_type": "rope",
                "local_window": 64,
            },
            "note": "4-byte patch RoPE transformer + 64-byte sliding local byte decoder",
        },
    ],
    "canonical": {
        "bit_temperature": 0.6,
        "fusion_weight": 0.25,
    },
    "fusion_expert": {
        "name": "wb",
        "canonical_weight": 0.25,
        "external_weights": {"notokenlm": 0.9},
    },
    "router": {
        "type": "bayes_tier_router",
        "experts": ["static_warm", "fusion", "fusion", "fusion", "bytelm"],
        "alpha": 1.75,
        "gamma": 0.95,
        "priors": [16.0, 0.0, 0.0, 0.0, 0.0],
    },
}


def _sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_external_hybrid_config(cfg):
    """Validate and return the external-hybrid configuration."""
    if not isinstance(cfg, dict):
        raise ValueError("external_hybrid config must be a dict")
    experts = cfg.get("experts")
    if not isinstance(experts, list) or not experts:
        raise ValueError("external_hybrid.experts must be a non-empty list")
    ids = set()
    for e in experts:
        if not isinstance(e, dict) or not e.get("id") or not e.get("kind"):
            raise ValueError("each external expert requires id and kind")
        if e["id"] in ids:
            raise ValueError(f"duplicate external expert id: {e['id']}")
        ids.add(e["id"])
        if float(e.get("bit_temperature", 1.0)) <= 0:
            raise ValueError(f"expert {e['id']} bit_temperature must be positive")
        if e["kind"] not in ("notokenlm", "bytelm_local64"):
            raise ValueError(f"unsupported external expert kind: {e['kind']}")
    if float(cfg.get("canonical", {}).get("bit_temperature", 1.0)) <= 0:
        raise ValueError("canonical bit_temperature must be positive")
    router = cfg.get("router") or {}
    experts_route = router.get("experts")
    if not isinstance(experts_route, list) or not experts_route:
        raise ValueError("router.experts must be a non-empty list")
    allowed = {"static_warm", "fusion", "base", "online"} | ids
    aliases = {"st": "static_warm", "wb": "fusion", "by": "bytelm", "byb": "bytelm"}
    bad = [name for name in experts_route if aliases.get(name, name) not in allowed]
    if bad:
        raise ValueError(f"unknown router experts: {bad}")
    priors = router.get("priors")
    if priors is not None and len(priors) != len(experts_route):
        raise ValueError("router.priors length must match router.experts")
    if float(router.get("alpha", 0.0)) <= 0:
        raise ValueError("router.alpha must be positive")
    if not (0.0 < float(router.get("gamma", 1.0)) <= 1.0):
        raise ValueError("router.gamma must be in (0,1]")
    return cfg


def external_hybrid_config_from_report(report):
    """Build the promoted config from a selected train-calib report."""
    sel = report.get("selected_on_train_calib", report)
    cfg = json.loads(json.dumps(DEFAULT_EXTERNAL_HYBRID_CONFIG))
    can = cfg["canonical"]
    can["bit_temperature"] = float(sel.get("can_temp", can["bit_temperature"]))
    can["fusion_weight"] = float(sel.get("can_weight", can["fusion_weight"]))
    for e in cfg["experts"]:
        if e["id"] == "notokenlm":
            e["bit_temperature"] = float(sel.get("nt_temp", e["bit_temperature"]))
            e["fusion_weight"] = float(sel.get("nt_weight", e["fusion_weight"]))
        elif e["id"] == "bytelm":
            e["bit_temperature"] = float(sel.get("bytelm_temp", e["bit_temperature"]))
    fe = cfg["fusion_expert"]
    fe["canonical_weight"] = float(sel.get("can_weight", fe["canonical_weight"]))
    fe["external_weights"] = {"notokenlm": float(sel.get("nt_weight", fe["external_weights"]["notokenlm"]))}
    r = cfg["router"]
    alias = {"st": "static_warm", "wb": "fusion", "by": "bytelm", "byb": "bytelm"}
    r["experts"] = [alias.get(name, name) for name in sel.get("experts", r["experts"])]
    r["alpha"] = float(sel.get("router_alpha", r["alpha"]))
    r["gamma"] = float(sel.get("router_gamma", r["gamma"]))
    r["priors"] = [float(x) for x in sel.get("router_priors", r["priors"])]
    return validate_external_hybrid_config(cfg)


def _normalize_state_dict_keys(state):
    out = {}
    for k, v in state.items():
        name = str(k)
        while True:
            if name.startswith("_orig_mod."):
                name = name[len("_orig_mod."):]
                continue
            if name.startswith("module."):
                name = name[len("module."):]
                continue
            break
        out[name] = v
    return out


class SSCFUnifiedExternalByteSystem(SSCFUnifiedSystem):
    """Canonical unified SSCF + frozen external byte-level router experts."""

    FORMAT = "sscf-unified-external-byte-v1"

    def __init__(self, checkpoint, base_checkpoint=None, device="auto", verbose=False,
                 cache_dir=None, load_external=False):
        raw = torch.load(checkpoint, map_location="cpu", weights_only=False) \
            if not isinstance(checkpoint, dict) else checkpoint
        if not isinstance(raw, dict) or raw.get("format") != self.FORMAT:
            raise ValueError(
                f"Unsupported checkpoint format: {raw.get('format') if isinstance(raw, dict) else type(raw)}")
        cfg_full = json.loads(json.dumps(raw.get("config", {})))
        weights = raw.get("weights", {})
        ext_cfg = cfg_full.pop("external_hybrid", None)
        if ext_cfg is None:
            raise ValueError("external-byte checkpoint lacks config.external_hybrid")
        self.external_config = validate_external_hybrid_config(ext_cfg)
        canonical = {
            "format": SSCFUnifiedSystem.FORMAT,
            "config": cfg_full,
            "weights": weights,
            "meta": raw.get("meta", {}),
        }
        super().__init__(canonical, base_checkpoint=base_checkpoint, device=device, verbose=False)
        self.checkpoint_path = str(checkpoint) if not isinstance(checkpoint, dict) else "<memory>"
        self.checkpoint_meta = raw.get("meta", {})
        if cache_dir is None:
            cache_dir = os.environ.get("SSCF_EXTERNAL_CACHE") or (Path.home() / ".cache" / "sscf_external")
        self.external_cache_dir = Path(cache_dir)
        self._external_models = {}
        self._bytelm_repo_root = None
        if load_external:
            self.load_external_models()
        if verbose:
            print(f"SSCFUnifiedExternalByteSystem loaded on {self.device}; "
                  f"kernels={self._kernels[0]}; total_params={self.param_count()} "
                  f"(canonical={self.canonical_param_count()}, "
                  f"external={self.external_param_count()}); "
                  f"external_loaded={sorted(self._external_models)}", flush=True)

    # -------- parameter accounting --------
    def canonical_param_count(self):
        n = sum(p.numel() for p in self.base.parameters())
        n += sum(p.numel() for p in self.wiki_shared.parameters())
        n += sum(p.numel() for p in self.wiki_delta.parameters())
        n += int(self.m3_warm_w.size)
        return int(n)

    def external_param_count(self):
        total = 0
        for exp in self.external_config["experts"]:
            loaded = self._external_models.get(exp["id"])
            if loaded is not None:
                total += sum(p.numel() for p in loaded[1].parameters())
            else:
                total += int(exp.get("params", 0))
        return int(total)

    def param_count(self):
        return int(self.canonical_param_count() + self.external_param_count())

    # -------- canonical byte logits --------
    @torch.no_grad()
    def canonical_byte_logits_from_segment(self, segment_bytes):
        """Raw canonical base+wiki byte logits [T-1,256] aligned to seg[1:]."""
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        if T <= 1:
            return np.zeros((0, 256), dtype=np.float32)
        x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                bl, hf, _ = self.base.forward_hidden(x[:, :-1])
        else:
            bl, hf, _ = self.base.forward_hidden(x[:, :-1])
        logits = (bl[0].float() + self.wiki_shared(hf.float())[0] + self.wiki_delta(hf.float())[0])
        return logits.detach().cpu().numpy().astype(np.float32)

    # -------- external model loading/download --------
    def _download(self, url, dest, label, min_size=1):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        if tmp.exists():
            tmp.unlink()
        print(f"EXTERNAL_DOWNLOAD_START {label} {url}", flush=True)
        t0 = time.monotonic()
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        if tmp.stat().st_size < min_size:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"downloaded {label} is unexpectedly small")
        os.replace(tmp, dest)
        print(f"EXTERNAL_DOWNLOAD_DONE {label} {dest.stat().st_size} sec={time.monotonic()-t0:.1f}",
              flush=True)
        return dest

    def _ensure_bytelm_repo(self, exp):
        repo = self.external_cache_dir / "bytelm_local64_repo"
        marker = repo / "src" / "lct" / "models" / "continuous_pool4.py"
        if marker.exists():
            return repo
        url = exp["repo_url"]
        tar_path = self.external_cache_dir / "bytelm_local64_main.tar.gz"
        self._download(url, tar_path, "bytelm_repo", min_size=1000)
        tmp_dir = self.external_cache_dir / "_bytelm_extract"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(tmp_dir)
        candidates = [p for p in tmp_dir.iterdir() if p.is_dir()]
        if not candidates:
            raise RuntimeError("bytelm repo archive contained no directory")
        src_root = candidates[0]
        if repo.exists():
            shutil.rmtree(repo)
        shutil.move(str(src_root), str(repo))
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tar_path.unlink(missing_ok=True)
        if not marker.exists():
            raise RuntimeError("bytelm repo layout did not contain expected module")
        return repo

    def _ensure_bytelm_checkpoint(self, exp):
        path = self.external_cache_dir / "matched350m_local64.pt"
        want_sha = exp.get("checkpoint_sha256")
        if path.exists():
            if not want_sha or _sha256_file(path) == want_sha:
                return path
            raise ValueError(f"cached bytelm checkpoint SHA256 mismatch: {path}")
        self._download(exp["checkpoint_url"], path, "bytelm_checkpoint", min_size=4_000_000_000)
        if want_sha:
            got = _sha256_file(path)
            if got != want_sha:
                path.unlink(missing_ok=True)
                raise ValueError(f"bytelm checkpoint SHA256 mismatch: got {got}, want {want_sha}")
        return path

    def load_external_models(self):
        for exp in self.external_config["experts"]:
            if exp["id"] in self._external_models:
                continue
            if exp["kind"] == "notokenlm":
                from transformers import AutoModelForCausalLM
                model = AutoModelForCausalLM.from_pretrained(
                    exp["model_id"], trust_remote_code=True, torch_dtype=torch.float32)
                model.to(self.device).eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                self._external_models[exp["id"]] = ("notokenlm", model)
            elif exp["kind"] == "bytelm_local64":
                repo = self._ensure_bytelm_repo(exp)
                if str(repo / "src") not in sys.path:
                    sys.path.insert(0, str(repo / "src"))
                from lct.models.continuous_pool4 import ContinuousPool4LM
                ckpt_path = self._ensure_bytelm_checkpoint(exp)
                blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
                model = ContinuousPool4LM(dict(exp["model_config"]))
                model.load_state_dict(_normalize_state_dict_keys(sd), strict=True)
                model.to(self.device).eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                del blob
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self._external_models[exp["id"]] = ("bytelm_local64", model)
            else:  # pragma: no cover - validated earlier
                raise ValueError(f"unsupported external expert kind: {exp['kind']}")
        return self

    # -------- external byte logits --------
    @torch.no_grad()
    def external_logits_for_segment(self, segment_bytes):
        """Return {expert_id: [T-1,256] float32} aligned to seg[1:]."""
        if not self._external_models:
            self.load_external_models()
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        out = {}
        for exp in self.external_config["experts"]:
            kind, model = self._external_models[exp["id"]]
            if T <= 1:
                out[exp["id"]] = np.zeros((0, 256), dtype=np.float32)
                continue
            if kind == "notokenlm":
                ids = torch.from_numpy(seg[:-1].astype(np.int64))[None].to(self.device)
                logits = model(input_ids=ids).logits[0].float()
                out[exp["id"]] = logits.detach().cpu().numpy().astype(np.float32)
            elif kind == "bytelm_local64":
                x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
                logits = model._byte_logits(x)[0].float()
                # model logits[t] predicts seg[t]; canonical alignment starts at seg[1:].
                out[exp["id"]] = logits[1:].detach().cpu().numpy().astype(np.float32)
            else:  # pragma: no cover
                raise ValueError(kind)
        return out

    # -------- bit fusion + router --------
    def compute_bits_and_pred(self, segment_bytes, X, y, zbase, rawn=None,
                              canonical_logits=None, external_logits=None):
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        y = np.ascontiguousarray(np.asarray(y, dtype=np.float32))
        if len(y) != T * 8:
            raise ValueError(f"expected {T * 8} bit labels for segment, got {len(y)}")
        if canonical_logits is None:
            canonical_logits = self.canonical_byte_logits_from_segment(seg)
        if external_logits is None:
            external_logits = self.external_logits_for_segment(seg)
        can_logits = np.asarray(canonical_logits, dtype=np.float32)
        if can_logits.shape != (max(T - 1, 0), 256):
            raise ValueError(f"canonical_logits shape mismatch: {can_logits.shape}")
        can_cfg = self.external_config["canonical"]
        canb = probs_to_bit_logits(
            torch.softmax(float(can_cfg["bit_temperature"]) * torch.from_numpy(can_logits), -1), seg)
        ext_bits = {}
        for exp in self.external_config["experts"]:
            eid = exp["id"]
            arr = np.asarray(external_logits[eid], dtype=np.float32)
            if arr.shape != (max(T - 1, 0), 256):
                raise ValueError(f"external logits shape mismatch for {eid}: {arr.shape}")
            ext_bits[eid] = probs_to_bit_logits(
                torch.softmax(float(exp["bit_temperature"]) * torch.from_numpy(arr), -1), seg)
        fe = self.external_config["fusion_expert"]
        wb = float(fe.get("canonical_weight", can_cfg["fusion_weight"])) * canb
        for eid, weight in (fe.get("external_weights") or {}).items():
            if eid not in ext_bits:
                raise ValueError(f"fusion refers to missing external expert: {eid}")
            wb = wb + float(weight) * ext_bits[eid]
        wb = np.ascontiguousarray(wb, dtype=np.float32)
        Xf = self._feature_matrix(X, rawn)
        if Xf.shape[0] != T * 8:
            raise ValueError(f"expected {T * 8} feature rows, got {Xf.shape[0]}")
        zbase = np.ascontiguousarray(np.asarray(zbase, dtype=np.float32))
        if zbase.shape != (T * 8,):
            raise ValueError(f"zbase shape mismatch: {zbase.shape}")
        st = (zbase + Xf @ self.m3_warm_w).astype(np.float32)
        router = self.external_config["router"]
        zlist = []
        for name in router["experts"]:
            if name in ("static_warm", "st"):
                zlist.append(st)
            elif name in ("fusion", "wb"):
                zlist.append(wb)
            elif name == "base":
                zlist.append(zbase)
            elif name == "online":
                mask = np.ones(T * 8, dtype=np.float32)
                from binarylm.sscf_unified import online_mix_adapt
                zlist.append(online_mix_adapt(Xf, y, zbase, mask, self.m3_warm_w, lr=self.online_lr))
            elif name in ext_bits:
                zlist.append(ext_bits[name])
            else:  # pragma: no cover
                raise ValueError(f"unknown router expert: {name}")
        z = np.ascontiguousarray(np.stack(zlist, 0), dtype=np.float32)
        priors = router.get("priors")
        pred = bayes_tier_router(
            z, y, alpha=float(router["alpha"]), gamma=float(router["gamma"]),
            priors=np.asarray(priors, dtype=np.float32) if priors is not None else None)
        return pred, {"static_warm": st, "fusion": wb, "external_bits": ext_bits, "canonical_bits": canb}

    def score_segment(self, segment_bytes, X, y, zbase, rawn=None, ex=None, rss=None,
                      canonical_logits=None, external_logits=None):
        pred, extras = self.compute_bits_and_pred(
            segment_bytes, X, y, zbase, rawn=rawn,
            canonical_logits=canonical_logits, external_logits=external_logits)
        return {"bit_logits": pred, "bpb": bpb(pred, np.asarray(y, dtype=np.float32)), "extras": extras}

    @torch.no_grad()
    def wiki_bit_logits_from_segment(self, segment_bytes, clip=12.0):
        """Canonical temp-scaled conditional-bit wiki expert (legacy-compatible hook)."""
        can_logits = self.canonical_byte_logits_from_segment(segment_bytes)
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        temp = float(self.external_config["canonical"]["bit_temperature"])
        bits = probs_to_bit_logits(
            torch.softmax(temp * torch.from_numpy(can_logits), -1), seg)
        return np.clip(bits, -clip, clip)

    def score_m2_bundle(self, m2_path, segment_bytes=None, prefixes=None,
                        canonical_logits_bundle=None, external_logits_bundle=None):
        """Score cached M3 features; use supplied logit bundles or run external models."""
        Z = np.load(m2_path, allow_pickle=False)
        if prefixes is None:
            prefixes = [k[:-len("__y")] for k in Z.files if k.endswith("__y")]
        out = {}
        for pref in prefixes:
            seg = segment_bytes[pref] if segment_bytes is not None and pref in segment_bytes else None
            if seg is None:
                raise ValueError(f"segment bytes required for prefix {pref}")
            X = np.asarray(Z[pref + "__X"], dtype=np.float32)
            rawn = np.asarray(Z[pref + "__rawn"], dtype=np.float32)
            y = np.asarray(Z[pref + "__y"], dtype=np.float32)
            zb = np.asarray(Z[pref + "__zbase"], dtype=np.float32)
            can_log = canonical_logits_bundle[pref] if canonical_logits_bundle is not None else None
            ext_log = external_logits_bundle[pref] if external_logits_bundle is not None else None
            res = self.score_segment(seg, X, y, zb, rawn=rawn,
                                     canonical_logits=can_log, external_logits=ext_log)
            out[pref] = float(res["bpb"])
        return out


def make_unified_external_checkpoint(source_unified_checkpoint, out_path,
                                     external_config=None, metrics=None, meta=None):
    """Pack canonical sscf-unified-v1 plus selected external-byte hybrid config."""
    base_ck = torch.load(source_unified_checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(base_ck, dict) or base_ck.get("format") != SSCFUnifiedSystem.FORMAT:
        raise ValueError("source_unified_checkpoint must be canonical sscf-unified-v1")
    cfg = json.loads(json.dumps(base_ck["config"]))
    ext_cfg = validate_external_hybrid_config(
        json.loads(json.dumps(external_config or DEFAULT_EXTERNAL_HYBRID_CONFIG)))
    cfg["name"] = ext_cfg.get("name", DEFAULT_EXTERNAL_HYBRID_CONFIG["name"])
    cfg["external_hybrid"] = ext_cfg
    weights = {}
    for k, v in base_ck["weights"].items():
        if torch.is_tensor(v):
            weights[k] = v.detach().cpu().clone()
        elif isinstance(v, dict):
            weights[k] = {kk: (vv.detach().cpu().clone() if torch.is_tensor(vv) else vv)
                          for kk, vv in v.items()}
        else:
            weights[k] = v
    canonical_params = 50_673_080
    external_params = sum(int(e.get("params", 0)) for e in ext_cfg["experts"])
    ckpt = {
        "format": SSCFUnifiedExternalByteSystem.FORMAT,
        "config": cfg,
        "weights": weights,
        "meta": {
            "created_unix": int(time.time()),
            "source_unified_checkpoint": str(source_unified_checkpoint),
            "external_hybrid": ext_cfg,
            "parameter_accounting": {
                "canonical_unified": canonical_params,
                "external_byte_backbones": external_params,
                "combined": canonical_params + external_params,
                "note": "external weights are frozen upstream artifacts downloaded lazily, not stored in this checkpoint",
            },
            "metrics": metrics or {},
            **(meta or {}),
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    return ckpt
