#!/usr/bin/env python3
"""Fast GPU evaluation of a unified external-byte checkpoint on train_calib__0..3 only.

Uses all configured NoTokenLM views, both bytelm decoder windows, the trained
bit-head values stored in checkpoint config, and a CUDA-graphed stateful
self-extension pass over the full 2048-byte calibration segments.
"""
from __future__ import annotations
import argparse, json, time, os
from pathlib import Path
import numpy as np
import torch
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead
import scripts.train_unified_joint_1h as JT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--wiki-train", default="/home/ubuntu/data/v3data/wiki.train.raw")
    ap.add_argument("--cal-offset", type=int, default=17_500_000)
    ap.add_argument("--segment-bytes", type=int, default=2048)
    ap.add_argument("--out", default="")
    ap.add_argument("--online-adapt", action="store_true", help="enable causal online fusion-head adaptation")
    ap.add_argument("--online-adapt-config", default="", help="JSON config for online adaptation")
    ap.add_argument("--per-bit-router", action="store_true", help="enable independent per-bit-position Bayesian router")
    ap.add_argument("--context-router", action="store_true", help="enable hierarchical bit-position x previous-byte-class router")
    ap.add_argument("--context-router-config", default="", help="JSON config for context router")
    ap.add_argument("--expert-temp", action="store_true", help="enable online per-expert temperature/Platt calibration")
    ap.add_argument("--expert-temp-config", default="", help="JSON config for expert temperature calibration")
    ap.add_argument("--dynamic-eval", action="store_true", help="enable causal blockwise dynamic evaluation of backbones")
    ap.add_argument("--dynamic-eval-config", default="", help="JSON config for dynamic evaluation")
    ap.add_argument("--stream-carry", action="store_true", help="carry router/online-head/extension state across contiguous segments")
    ap.add_argument("--extra-views", default="", help="JSON list of extra inference-only router views")
    ap.add_argument("--ext-reasoning-steps", type=int, default=-1, help="override self-extension latent reasoning steps")
    ap.add_argument("--ext-override", default="", help="JSON runtime overrides for self-extension plasticity")
    ap.add_argument("--corpus-memory-config", default="", help="JSON override for corpus_memory config")
    ap.add_argument("--extra-retrieval-experts", default="", help="comma-separated extra named retrieval router experts")
    ap.add_argument("--bytm-state", default="", help="optional bytelm state dict override")
    ap.add_argument("--nt-state", default="", help="optional NoTokenLM state dict override")
    ap.add_argument("--backbone-ctx-config", default="", help="JSON config for causal stream backbone context")
    ap.add_argument("--retrieval-v2", action="store_true", help="enable improved v2 corpus retrieval scanner")
    ap.add_argument("--retrieval-v2-config", default="", help="JSON config for v2 retrieval params")
    ap.add_argument("--head-state", default="", help="optional cached fusion head state dict override")
    ap.add_argument("--head-config", default="", help="JSON config for cached fusion head (fin/hid)")
    ap.add_argument("--add-router-experts", default="", help="comma-separated extra router expert names")
    a = ap.parse_args()
    if a.backbone_ctx_config:
        os.environ["SSCF_BACKBONE_CTX_CONFIG"] = a.backbone_ctx_config
    if a.online_adapt:
        os.environ["SSCF_ONLINE_ADAPT"] = "1"
    if a.online_adapt_config:
        os.environ["SSCF_ONLINE_ADAPT_CONFIG"] = a.online_adapt_config
    if a.per_bit_router:
        os.environ["SSCF_PER_BIT_ROUTER"] = "1"
    if a.context_router:
        os.environ["SSCF_CONTEXT_ROUTER"] = "1"
    if a.context_router_config:
        os.environ["SSCF_CONTEXT_ROUTER_CONFIG"] = a.context_router_config
    if a.expert_temp:
        os.environ["SSCF_EXPERT_TEMP"] = "1"
    if a.expert_temp_config:
        os.environ["SSCF_EXPERT_TEMP_CONFIG"] = a.expert_temp_config
    if a.dynamic_eval:
        os.environ["SSCF_DYNAMIC_EVAL"] = "1"
    if a.dynamic_eval_config:
        os.environ["SSCF_DYNAMIC_EVAL_CONFIG"] = a.dynamic_eval_config
    if a.stream_carry:
        os.environ["SSCF_STREAM_CARRY"] = "1"
    if a.extra_views:
        os.environ["SSCF_EXTRA_VIEWS"] = a.extra_views
    if a.ext_reasoning_steps >= 0:
        os.environ["SSCF_EXT_REASONING_STEPS"] = str(a.ext_reasoning_steps)
    if a.ext_override:
        os.environ["SSCF_EXT_OVERRIDE"] = a.ext_override
    if a.corpus_memory_config:
        os.environ["SSCF_CORPUS_MEMORY_CONFIG"] = a.corpus_memory_config
    if a.extra_retrieval_experts:
        os.environ["SSCF_EXTRA_RETRIEVAL_EXPERTS"] = a.extra_retrieval_experts
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(a.checkpoint, device="cuda", verbose=True, load_external=True)
    if a.bytm_state:
        st = torch.load(a.bytm_state, map_location="cpu", weights_only=False)
        sd = st.get("state_dict", st)
        sd = {k.replace("_orig_mod.", ""): (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        system._backbones["bytelm"][1].load_state_dict(sd, strict=True)
        print("LOADED_BYTM_STATE", a.bytm_state, flush=True)
    if a.nt_state:
        st = torch.load(a.nt_state, map_location="cpu", weights_only=False)
        sd = st.get("state_dict", st.get("model_state_dict", st))
        sd = {str(k).replace("_orig_mod.", "").replace("module.", ""): (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        system._backbones["notokenlm"][1].load_state_dict(sd, strict=True)
        print("LOADED_NT_STATE", a.nt_state, flush=True)
    if a.retrieval_v2:
        from binarylm.sscf_unified import CausalCorpusMemory
        old = system.corpus_memory
        if old is None:
            raise RuntimeError("checkpoint has no corpus_memory to upgrade")
        v2cfg = {}
        if a.retrieval_v2_config:
            import json
            v2cfg = json.loads(a.retrieval_v2_config)
        cm = CausalCorpusMemory(
            old.corpus_path, orders=old.orders, alphas=old.alphas, word_K=old.word_K,
            word_betas=old.word_betas, exclude_span=old.exclude_span, holdout_bytes=old.holdout_bytes,
            cache_dir=str(old.cache_dir) if old.cache_dir else None,
            extra_corpus_paths=old.extra_corpus_paths, long_orders=old.long_orders,
            long_alpha=old.long_alpha, word_bigram_betas=old.word_bigram_betas,
            v2_orders=v2cfg.get("v2_orders", old.v2_orders),
            v2_ctx_alphas=v2cfg.get("v2_ctx_alphas", old.v2_ctx_alphas),
            v2_word_models=v2cfg.get("v2_word_models", old.v2_word_models),
            retrieval_v2=True)
        system.corpus_memory = cm
        system.external_config.setdefault("corpus_memory", {})["retrieval_v2"] = True
        print("RETRIEVAL_V2_ENABLED", cm.v2_orders, cm.v2_ctx_alphas, cm.v2_word_models, flush=True)
    if a.head_state:
        import json
        from binarylm.sscf_unified import CausalRetrievalFusionHead, CausalRetrievalFusionHeadV2
        hcfg = json.loads(a.head_config) if a.head_config else {}
        st = torch.load(a.head_state, map_location="cpu", weights_only=False)
        meta_in = st if isinstance(st, dict) else {}
        sd = st.get("state_dict", st)
        ver = int(hcfg.get("version", meta_in.get("version", 1)))
        fin = int(hcfg.get("fin", meta_in.get("fin", 109 if ver >= 2 else 39)))
        hid = int(hcfg.get("hid", meta_in.get("hid", 256 if ver >= 2 else 128)))
        drop = float(hcfg.get("dropout", meta_in.get("dropout", 0.1)))
        sd = {str(k).replace("_orig_mod.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
        cfh = CausalRetrievalFusionHeadV2(fin=fin, hid=hid, dropout=drop) if ver >= 2 else CausalRetrievalFusionHead(fin=fin, hid=hid)
        cfh.load_state_dict(sd, strict=True)
        system.cached_fusion_head = cfh.to(system.device).eval()
        system.external_config["cached_fusion_head"] = {"enabled": True, "version": ver, "fin": fin, "hid": hid, "dropout": drop}
        print("LOADED_HEAD_STATE", a.head_state, ver, fin, hid, flush=True)
    if a.add_router_experts:
        rcfg = system.external_config.setdefault("router", {})
        ex = list(rcfg.get("experts") or [])
        pr = list(rcfg.get("priors") or [0.0] * len(ex))
        if len(pr) != len(ex):
            pr = [0.0] * len(ex)
        for nm in [x.strip() for x in a.add_router_experts.split(",") if x.strip()]:
            if nm not in ex:
                ex.append(nm); pr.append(0.0)
        rcfg["experts"] = ex; rcfg["priors"] = pr
        print("ADDED_ROUTER_EXPERTS", ex, pr, flush=True)
    head = JointBitHead(system.external_config, system.portable_static_config).cuda().eval()
    cfg = system.external_config
    nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    bytm_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
    static_window = int(system.portable_static_config.get("local_window", 64))
    ext_keys = sorted([str(v["id"]) for v in external_view_specs(cfg)])
    fusion_keys = sorted([str(fe.get("name", "wb")) for fe in (cfg.get("fusion_experts") or [])])
    if not fusion_keys:
        from binarylm.sscf_external_unified import _fusion_experts_from_config
        fusion_keys = sorted([str(fe.get("name", "wb")) for fe in _fusion_experts_from_config(cfg)])
    n_slots = 2 + len(ext_keys) + len(fusion_keys)
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    T = int(a.segment_bytes)
    calib = np.stack([np.asarray(raw[a.cal_offset + j * T:a.cal_offset + (j + 1) * T], dtype=np.uint8).copy()
                      for j in range(4)])
    calib_seg = torch.from_numpy(calib.astype(np.int64)).cuda()
    ext_graph = JT.ExtEvalStatefulGraph(system.self_extension, batch=4, n_experts=n_slots, chunk=256)
    print("EVAL_GRAPH_READY", round(time.monotonic() - t0, 2), flush=True)
    ev = JT.evaluate_unified(system, head, ext_graph, calib_seg, nt_views, bytm_views, static_window, n_slots)
    ev["checkpoint"] = a.checkpoint
    ev["elapsed_sec"] = time.monotonic() - t0
    print("EVAL", json.dumps(ev), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(ev, indent=2) + "\n")


if __name__ == "__main__":
    main()
