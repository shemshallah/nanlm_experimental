"""Matched four-panel evaluation of the trainable SSCF multi-scale byte expert."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sscf_unified import SSCFUnifiedSystem, bpb, build_standard_segments, _sha256_file
from sscf_bitfirst_expert import BitFirstPredictiveExpert, byte_logits_to_conditional_bits


@torch.no_grad()
def candidate_bits(system, expert, segment):
    seg = np.asarray(segment, dtype=np.uint8).reshape(-1)
    out = np.zeros(len(seg) * 8, dtype=np.float32)
    if len(seg) > 1:
        x = torch.from_numpy(seg[:-1].astype(np.int64))[None].to(system.device)
        target = torch.from_numpy(seg[1:].astype(np.int64))[None].to(system.device)
        if system.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                base_logits, hidden, _ = system.base.forward_hidden(x)
        else:
            base_logits, hidden, _ = system.base.forward_hidden(x)
        incumbent_byte_logits = (
            base_logits.float()
            + system.wiki_shared(hidden.float())
            + system.wiki_delta(hidden.float())
        )
        prior_bits = byte_logits_to_conditional_bits(incumbent_byte_logits, target)
        residual_bits = expert(hidden.float(), target)
        out[8:] = (prior_bits + residual_bits).squeeze(0).cpu().numpy().reshape(-1)
    return out

def per_bit_position_bpb(logits, y):
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    loss = -(y * np.log2(np.maximum(p, 1e-12)) +
             (1.0 - y) * np.log2(np.maximum(1.0 - p, 1e-12)))
    return loss.reshape(-1, 8).mean(axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--expert-ckpt", required=True)
    ap.add_argument("--m2-data", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--wiki-valid", required=True)
    ap.add_argument("--dev-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    system = SSCFUnifiedSystem(a.checkpoint, base_checkpoint=a.base_ckpt,
                               device=a.device, verbose=True)
    saved = torch.load(a.expert_ckpt, map_location=system.device, weights_only=False)
    actual_sha = _sha256_file(a.base_ckpt)
    if saved.get("format") != BitFirstPredictiveExpert.FORMAT:
        raise ValueError("expert checkpoint format mismatch")
    if saved.get("base_sha256") != actual_sha:
        raise ValueError("expert checkpoint frozen-trunk fingerprint mismatch")
    expert = BitFirstPredictiveExpert(**saved.get("model_config", {})).to(system.device)
    expert.load_state_dict(saved.get("best_model") or saved["model"], strict=True)
    expert.eval()

    segments = build_standard_segments(a.wiki_train, a.wiki_valid, a.dev_file)
    Z = np.load(a.m2_data)
    panels = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
    report = {
        "candidate": "byte_derived_autoregressive_bit_expert",
        "expert_train_step": int(saved.get("best_step", saved.get("step", -1))),
        "expert_train_holdout_bpb": float(saved.get("best_train_holdout_bpb", saved.get("latest_train_holdout_bpb", float("nan")))),
        "base_sha256": actual_sha,
        "panels": {},
    }
    for panel in panels:
        base_scores, candidate_scores = [], []
        base_byte_scores, candidate_byte_scores = [], []
        inc_pp, cand_pp, base_pp, cand_route_pp = [], [], [], []
        for j in (0, 1):
            pref = f"{panel}__{j}"
            seg = segments[pref]
            X = np.asarray(Z[pref + "__X"], dtype=np.float32)
            rawn = np.asarray(Z[pref + "__rawn"], dtype=np.float32)
            y = np.asarray(Z[pref + "__y"], dtype=np.float32)
            zb = np.asarray(Z[pref + "__zbase"], dtype=np.float32)
            ex = Z[pref + "__ex"] if pref + "__ex" in Z else None
            rss = Z[pref + "__rss"] if pref + "__rss" in Z else None
            incumbent_wiki = system.wiki_bit_logits_from_segment(seg)
            new_wiki = candidate_bits(system, expert, seg)
            baseline = system.predict_bits(
                X, y, zb, rawn=rawn, ex=ex, rss=rss,
                wiki_bits=incumbent_wiki, use_wiki_expert=True
            )
            candidate = system.predict_bits(
                X, y, zb, rawn=rawn, ex=ex, rss=rss,
                wiki_bits=new_wiki, use_wiki_expert=True
            )
            base_scores.append(bpb(baseline, y))
            candidate_scores.append(bpb(candidate, y))
            base_byte_scores.append(bpb(incumbent_wiki, y))
            candidate_byte_scores.append(bpb(new_wiki, y))
            inc_pp.append(per_bit_position_bpb(incumbent_wiki, y))
            cand_pp.append(per_bit_position_bpb(new_wiki, y))
            base_pp.append(per_bit_position_bpb(baseline, y))
            cand_route_pp.append(per_bit_position_bpb(candidate, y))
        inc_pp = np.mean(inc_pp, axis=0)
        cand_pp = np.mean(cand_pp, axis=0)
        base_pp = np.mean(base_pp, axis=0)
        cand_route_pp = np.mean(cand_route_pp, axis=0)
        report["panels"][panel] = {
            "baseline_bpb": float(np.mean(base_scores)),
            "candidate_bpb": float(np.mean(candidate_scores)),
            "delta_bpb": float(np.mean(candidate_scores) - np.mean(base_scores)),
            "incumbent_bit_expert_bpb": float(np.mean(base_byte_scores)),
            "candidate_bit_expert_bpb": float(np.mean(candidate_byte_scores)),
            "candidate_bit_delta_bpb": float(np.mean(candidate_byte_scores) - np.mean(base_byte_scores)),
            "segments_baseline": base_scores,
            "segments_candidate": candidate_scores,
            "per_bit_position": {
                "incumbent_bit_expert_bpb": [float(x) for x in inc_pp],
                "candidate_bit_expert_bpb": [float(x) for x in cand_pp],
                "bit_expert_delta_bpb": [float(x) for x in (cand_pp - inc_pp)],
                "router_baseline_bpb": [float(x) for x in base_pp],
                "router_candidate_bpb": [float(x) for x in cand_route_pp],
                "router_delta_bpb": [float(x) for x in (cand_route_pp - base_pp)],
            },
        }
    report["promotion_gate"] = all(
        report["panels"][p]["delta_bpb"] <= 0.0 for p in panels
    ) and report["panels"]["wiki_valid_clean"]["candidate_bpb"] < 1.10
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
