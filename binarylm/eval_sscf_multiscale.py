"""Matched four-panel evaluation of the trainable SSCF multi-scale byte expert."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sscf_unified import (SSCFUnifiedSystem, bpb, build_standard_segments, _sha256_file,
                         bayes_multiscale_predict, online_mix_adapt)
from sscf_bitfirst_expert import (BitFirstPredictiveExpert, byte_logits_to_conditional_bits,
                                  combine_prior_and_innovation)


def build_router_experts(system, X, y, zbase, rawn=None, ex=None, rss=None, wiki_bits=None):
    """Reconstruct the incumbent's four expert streams without running its fixed router."""
    Xf = system._feature_matrix(X, rawn)
    y = np.ascontiguousarray(np.asarray(y, dtype=np.float32))
    zbase = np.ascontiguousarray(np.asarray(zbase, dtype=np.float32))
    if ex is not None and rss is not None:
        mask = system.mask_from_evidence(ex, rss)
    else:
        mask = np.ones(len(y), dtype=np.float32)
    z_static = (zbase + Xf @ system.m3_warm_w).astype(np.float32)
    z_online = online_mix_adapt(Xf, y, zbase, mask, system.m3_warm_w,
                                lr=system.online_lr)
    streams = [z_static, z_online, zbase]
    if wiki_bits is not None:
        streams.append(np.ascontiguousarray(wiki_bits, dtype=np.float32))
    return np.ascontiguousarray(np.stack(streams, axis=0), dtype=np.float32)


def calibrated_candidate_route(system, expert_streams, y, wiki_log2_prior, alpha_scale):
    """Candidate-specific Bayesian arbitration; all tuning is train-calibration-only."""
    priors = list(system.priors[:3]) + [float(wiki_log2_prior)]
    sub = tuple((float(a) * alpha_scale, float(g))
                for a, g in system.sub_configs)
    return bayes_multiscale_predict(
        expert_streams, y, sub_configs=sub,
        alpha_top=system.alpha_top * alpha_scale,
        gamma_top=system.gamma_top,
        priors=np.asarray(priors, dtype=np.float32),
        priors_top=None,
    )


def calibrate_candidate_router(system, segments, Z, expert, device):
    """Tune only the new expert's prior and update rate on reserved Wiki-train calibration blocks."""
    prepared = []
    for j in range(4):
        pref = f"train_calib__{j}"
        seg = segments[pref]
        X = np.asarray(Z[pref + "__X"], dtype=np.float32)
        rawn = np.asarray(Z[pref + "__rawn"], dtype=np.float32)
        y = np.asarray(Z[pref + "__y"], dtype=np.float32)
        zb = np.asarray(Z[pref + "__zbase"], dtype=np.float32)
        ex = Z[pref + "__ex"] if pref + "__ex" in Z else None
        rss = Z[pref + "__rss"] if pref + "__rss" in Z else None
        bits = candidate_bits(system, expert, seg)
        streams = build_router_experts(system, X, y, zb, rawn, ex, rss, bits)
        prepared.append((streams, y))

    # The incumbent prior is +0.5 log2 units. Sweep conservative and aggressive
    # candidate trust plus adaptation rates; do not inspect Wiki-valid or Dev.
    prior_grid = (-4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0)
    alpha_grid = (0.5, 1.0, 2.0)
    rows = []
    for prior in prior_grid:
        for alpha_scale in alpha_grid:
            scores = [
                bpb(calibrated_candidate_route(system, streams, y, prior, alpha_scale), y)
                for streams, y in prepared
            ]
            rows.append({
                "wiki_prior_log2": prior,
                "alpha_scale": alpha_scale,
                "calibration_bpb": float(np.mean(scores)),
                "segment_bpb": [float(v) for v in scores],
            })
    best = min(rows, key=lambda r: r["calibration_bpb"])
    return {
        "protocol": "reserved_train_calibration_grid_v1",
        "selected": best,
        "grid": rows,
        "warning": "Calibration selection is not an OOD guarantee; four-panel evaluation remains mandatory.",
    }


@torch.no_grad()
def candidate_bits(system, expert, segment, return_diagnostics=False):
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
        if return_diagnostics:
            h = hidden.float()
            residual_bits, diagnostics = expert(
                h, target, prior_bits, return_diagnostics=True
            )
            # Counterfactual ablations separate context evidence from prior
            # recalibration. They are diagnostics only, not candidate scores.
            context_only = expert(h, target, torch.zeros_like(prior_bits))
            prior_only = expert(torch.zeros_like(h), target, prior_bits)
            diagnostic_arrays = {
                key: value.squeeze(0).float().cpu().numpy()
                for key, value in diagnostics.items()
            }
            def _pad_first_byte(array):
                return np.concatenate(
                    [np.zeros((1,) + array.shape[1:], dtype=np.float32), array], axis=0
                )
            diagnostic_arrays["context_only_logits"] = _pad_first_byte(
                combine_prior_and_innovation(
                    torch.zeros_like(prior_bits), context_only
                ).squeeze(0).float().cpu().numpy()
            )
            diagnostic_arrays["context_only_anchored_logits"] = _pad_first_byte(
                combine_prior_and_innovation(prior_bits, context_only)
                .squeeze(0).float().cpu().numpy()
            )
            diagnostic_arrays["prior_only_logits"] = _pad_first_byte(
                combine_prior_and_innovation(prior_bits, prior_only)
                .squeeze(0).float().cpu().numpy()
            )
        else:
            residual_bits = expert(hidden.float(), target, prior_bits)
            diagnostic_arrays = None
        out[8:] = combine_prior_and_innovation(prior_bits, residual_bits).squeeze(0).cpu().numpy().reshape(-1)
    else:
        diagnostic_arrays = None
    return (out, diagnostic_arrays) if return_diagnostics else out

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
    route_calibration = calibrate_candidate_router(system, segments, Z, expert, system.device)
    route_prior = route_calibration["selected"]["wiki_prior_log2"]
    route_alpha_scale = route_calibration["selected"]["alpha_scale"]
    report = {
        "router_calibration": route_calibration,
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
            new_wiki, expert_diag = candidate_bits(system, expert, seg, return_diagnostics=True)
            baseline = system.predict_bits(
                X, y, zb, rawn=rawn, ex=ex, rss=rss,
                wiki_bits=incumbent_wiki, use_wiki_expert=True
            )
            expert_streams = build_router_experts(system, X, y, zb, rawn, ex, rss, new_wiki)
            candidate = calibrated_candidate_route(
                system, expert_streams, y, route_prior, route_alpha_scale
            )
            base_scores.append(bpb(baseline, y))
            candidate_scores.append(bpb(candidate, y))
            base_byte_scores.append(bpb(incumbent_wiki, y))
            candidate_byte_scores.append(bpb(new_wiki, y))
            inc_pp.append(per_bit_position_bpb(incumbent_wiki, y))
            cand_pp.append(per_bit_position_bpb(new_wiki, y))
            if expert_diag is not None:
                gate = expert_diag["trust"]
                innovation = expert_diag["innovation"]
                gated = expert_diag["gated_innovation"]
                if "expert_gate_by_bit" not in report["panels"].setdefault(panel, {}):
                    report["panels"][panel]["expert_gate_by_bit"] = []
                    report["panels"][panel]["expert_abs_innovation_by_bit"] = []
                    report["panels"][panel]["expert_abs_gated_innovation_by_bit"] = []
                report["panels"][panel]["expert_gate_by_bit"].append(gate.mean(axis=0).tolist())
                report["panels"][panel]["expert_abs_innovation_by_bit"].append(np.abs(innovation).mean(axis=0).tolist())
                report["panels"][panel]["expert_abs_gated_innovation_by_bit"].append(np.abs(gated).mean(axis=0).tolist())
                context_only = per_bit_position_bpb(
                    expert_diag["context_only_logits"].reshape(-1), y
                )
                context_only_anchored = per_bit_position_bpb(
                    expert_diag["context_only_anchored_logits"].reshape(-1), y
                )
                prior_only = per_bit_position_bpb(
                    expert_diag["prior_only_logits"].reshape(-1), y
                )
                report["panels"][panel].setdefault("context_only_bpb_by_bit", []).append(context_only.tolist())
                report["panels"][panel].setdefault("context_only_anchored_bpb_by_bit", []).append(context_only_anchored.tolist())
                report["panels"][panel].setdefault("prior_only_bpb_by_bit", []).append(prior_only.tolist())
            base_pp.append(per_bit_position_bpb(baseline, y))
            cand_route_pp.append(per_bit_position_bpb(candidate, y))
        inc_pp = np.mean(inc_pp, axis=0)
        cand_pp = np.mean(cand_pp, axis=0)
        base_pp = np.mean(base_pp, axis=0)
        cand_route_pp = np.mean(cand_route_pp, axis=0)
        gate_stats = report["panels"].get(panel, {})
        diagnostic_keys = (
            "context_only_bpb_by_bit", "context_only_anchored_bpb_by_bit",
            "prior_only_bpb_by_bit",
        )
        report["panels"][panel] = {
            **{k: v for k, v in gate_stats.items()
               if k.startswith("expert_") or k in diagnostic_keys},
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
        for key in ("expert_gate_by_bit", "expert_abs_innovation_by_bit",
                    "expert_abs_gated_innovation_by_bit",
                    "context_only_bpb_by_bit", "context_only_anchored_bpb_by_bit",
                    "prior_only_bpb_by_bit"):
            if key in report["panels"][panel]:
                report["panels"][panel][key] = np.mean(
                    report["panels"][panel][key], axis=0
                ).tolist()
    report["promotion_gate"] = all(
        report["panels"][p]["delta_bpb"] <= 0.0 for p in panels
    ) and report["panels"]["wiki_valid_clean"]["candidate_bpb"] < 1.10
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
