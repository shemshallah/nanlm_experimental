"""Evaluate online residual expert arbitration on the canonical panels.

Stage A verifies the original masked exact width-2 online reference unchanged.
Stage B calibrates incumbent-anchored expert arbitration on train-only
segments for the full specialist set (4,2,1,0) and the no-width-0 ablation
(4,2,1), then evaluates all four canonical panels and multi-seed negative
controls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_unified import SSCFUnifiedSystem, build_standard_segments
from binarylm.online_residual_memory import (
    evaluate_online_stream, evidence_mask_from_bundle,
)
from binarylm.online_hierarchical_residual_memory import (
    evaluate_online_hierarchical_stream,
)
from binarylm.online_residual_expert_arbitration import (
    FORMAT, arbitrate_online_experts, build_expert_predictions,
)

CAL_PREFIXES = [f"train_calib__{j}" for j in range(4)]
PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
CLEAN_PANELS = ("wiki_valid_clean", "dev_clean")
NOISE_PANELS = ("wiki_valid_noise", "dev_noise")

EXACT_EXPECTED = {
    "wiki_valid_clean": (1.2109339702459583, 1.2106942381084242, -0.00023973213753403222,
                         1.2112205315576265, 1.2118661368360248),
    "wiki_valid_noise": (2.4936000402704046, 2.493597384351052, -2.6559193524455793e-06,
                         2.493602754934484, 2.4936001445252876),
    "dev_clean": (2.343426153079079, 2.338883910156312, -0.004542242922767059,
                  2.3511976844583877, 2.346542385815213),
    "dev_noise": (3.063744742971158, 3.0637208747503584, -2.386822079980533e-05,
                  3.06373677781996, 3.0637452463270645),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def initial_prior_candidates(widths):
    widths = tuple(int(w) for w in widths)
    K = len(widths) + 1
    i2 = 1 + widths.index(2)
    out = [("uniform", [1.0 / K] * K)]
    for inc in (0.2, 0.5, 0.8):
        w = [(1.0 - inc) / (K - 1)] * K
        w[0] = inc
        out.append((f"incumbent_{inc:g}", w))
    for w2, inc in (
        (0.5, 0.04), (0.8, 0.04), (0.9, 0.04),
        (0.95, 0.04), (0.95, 0.1), (0.98, 0.01),
    ):
        if w2 + inc >= 1.0:
            continue
        rest = (1.0 - w2 - inc) / (K - 2)
        w = [rest] * K
        w[0] = inc
        w[i2] = w2
        out.append((f"width2_{w2:g}_inc_{inc:g}", w))
    return out


def summarize_panel_expert_stats(rows):
    names = list(rows[0]["expert_stats"])
    out = {}
    for name in names:
        vals = [r["expert_stats"][name] for r in rows]
        out[name] = {
            "width": vals[0]["width"],
            "prior_weight": float(vals[0]["prior_weight"]),
            "first_prediction_weight": float(np.mean([v["first_prediction_weight"] for v in vals])),
            "mean_weight": float(np.mean([v["mean_weight"] for v in vals])),
            "min_weight": float(np.min([v["min_weight"] for v in vals])),
            "max_weight": float(np.max([v["max_weight"] for v in vals])),
            "final_weight": float(np.mean([v["final_weight"] for v in vals])),
            "last_prediction_weight": float(np.mean([v["last_prediction_weight"] for v in vals])),
            "mean_weighted_abs_probability_shift_on_masked": float(np.mean([
                v["mean_weighted_abs_probability_shift_on_masked"] for v in vals
            ])),
            "standalone_bpb": float(np.mean([v["standalone_bpb"] for v in vals])),
            "standalone_delta_bpb": float(np.mean([v["standalone_delta_bpb"] for v in vals])),
            "stored_states": int(sum(v["stored_states"] for v in vals)),
            "covered_events": int(sum(v["covered_events"] for v in vals)),
            "coverage": float(np.mean([v["coverage"] for v in vals])),
            "correction_events": int(sum(v["correction_events"] for v in vals)),
            "mean_support_when_covered": float(np.mean([
                v["mean_support_when_covered"] for v in vals
            ])),
        }
    return out


def evaluate_exact_stage(segments, logits, evidence_masks, control_seeds):
    exact_strength, exact_scale, exact_context = 0.2, 64.0, 2
    segs = {"true": {}, "sign_control": {}, "mismatch_control": {}}
    for panel in PANELS:
        for j in (0, 1):
            name = f"{panel}__{j}"
            raw = np.asarray(segments[name], dtype=np.uint8).reshape(-1)
            z = logits[name].astype(np.float64)
            mask = evidence_masks[name]
            segs["true"][name] = evaluate_online_stream(
                raw, z, mask, context_bytes=exact_context,
                strength=exact_strength, count_scale=exact_scale,
                max_correction=0.15, control="none",
            )
            sign_vals, mismatch_vals = [], []
            for seed in control_seeds:
                sign_vals.append(evaluate_online_stream(
                    raw, z, mask, context_bytes=exact_context,
                    strength=exact_strength, count_scale=exact_scale,
                    max_correction=0.15, control="sign", seed=seed,
                )["candidate_bpb"])
                mismatch_vals.append(evaluate_online_stream(
                    raw, z, mask, context_bytes=exact_context,
                    strength=exact_strength, count_scale=exact_scale,
                    max_correction=0.15, control="mismatch", seed=seed,
                )["candidate_bpb"])
            segs["sign_control"][name] = float(np.mean(sign_vals))
            segs["mismatch_control"][name] = float(np.mean(mismatch_vals))
    panel_means = {}
    max_abs_error = 0.0
    for panel in PANELS:
        rows = [segs["true"][f"{panel}__{j}"] for j in (0, 1)]
        inc = float(np.mean([r["incumbent_bpb"] for r in rows]))
        cand = float(np.mean([r["candidate_bpb"] for r in rows]))
        delta = float(np.mean([r["delta_bpb"] for r in rows]))
        sign = float(np.mean([segs["sign_control"][f"{panel}__{j}"] for j in (0, 1)]))
        mism = float(np.mean([segs["mismatch_control"][f"{panel}__{j}"] for j in (0, 1)]))
        panel_means[panel] = {
            "incumbent_bpb": inc,
            "exact_online_bpb": cand,
            "exact_delta_bpb": delta,
            "sign_control_bpb": sign,
            "mismatch_control_bpb": mism,
            "delta_vs_sign_control": cand - sign,
            "delta_vs_mismatch_control": cand - mism,
            "beats_both_controls": bool(cand < sign and cand < mism),
        }
        exp = EXACT_EXPECTED[panel]
        for actual, expected in zip(
                (inc, cand, delta, sign, mism), exp):
            max_abs_error = max(max_abs_error, abs(actual - expected))
    controls_pass = all(v["beats_both_controls"] for v in panel_means.values())
    return segs, panel_means, max_abs_error, controls_pass


def evaluate_hierarchy_reference(segments, logits, evidence_masks, exact_panel_means):
    widths = (4, 2, 1, 0)
    selected = {"strength": 0.1, "count_scale": 64.0, "max_correction": 0.15}
    segs = {}
    for panel in PANELS:
        for j in (0, 1):
            name = f"{panel}__{j}"
            raw = np.asarray(segments[name], dtype=np.uint8).reshape(-1)
            z = logits[name].astype(np.float64)
            segs[name] = evaluate_online_hierarchical_stream(
                raw, z, evidence_masks[name], hierarchy_widths=widths,
                strength=selected["strength"],
                count_scale=selected["count_scale"],
                max_correction=selected["max_correction"],
            )
    panel_means = {}
    for panel in PANELS:
        rows = [segs[f"{panel}__{j}"] for j in (0, 1)]
        inc = float(np.mean([r["incumbent_bpb"] for r in rows]))
        cand = float(np.mean([r["online_bpb"] for r in rows]))
        panel_means[panel] = {
            "incumbent_bpb": inc,
            "hierarchical_online_bpb": cand,
            "hierarchical_delta_bpb": float(np.mean([r["delta_bpb"] for r in rows])),
            "vs_exact_bpb": cand - exact_panel_means[panel]["exact_online_bpb"],
        }
    return {
        "widths": list(widths),
        "selected_config": selected,
        "note": "previously rejected hierarchy baseline; strength/count_scale from PR20 train-only calibration",
        "segments": segs,
        "panel_means": panel_means,
    }


def load_logits_and_segments(args, required):
    started = time.time()
    segments = build_standard_segments(
        args.wiki_train, args.wiki_valid, args.dev_file
    )
    bundle = np.load(args.m2_data, allow_pickle=False)
    evidence_masks = {}
    for name in required:
        raw = np.asarray(segments[name], dtype=np.uint8)
        ex = np.asarray(bundle[name + "__ex"], dtype=np.float32) if name + "__ex" in bundle else None
        rss = np.asarray(bundle[name + "__rss"], dtype=np.float32) if name + "__rss" in bundle else None
        evidence_masks[name] = evidence_mask_from_bundle(ex, rss, len(raw))
    logits = {}
    if args.logits_npz is not None:
        npz = np.load(args.logits_npz, allow_pickle=False)
        for name in required:
            if name + "__z" not in npz:
                raise SystemExit(f"missing saved logits for {name}")
            if name + "__raw" in npz:
                saved_raw = np.asarray(npz[name + "__raw"], dtype=np.uint8).reshape(-1)
                if not np.array_equal(saved_raw, np.asarray(segments[name], dtype=np.uint8).reshape(-1)):
                    raise SystemExit(f"saved raw alignment failure: {name}")
            z = np.asarray(npz[name + "__z"], dtype=np.float64).reshape(-1, 8)
            if z.shape != (len(segments[name]), 8):
                raise SystemExit(f"saved logits shape failure: {name}")
            logits[name] = z
        source = f"saved_logits:{args.logits_npz}"
        device_used = "saved_logits"
        gpu_name = None
    else:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise SystemExit("CUDA requested but unavailable")
        system = SSCFUnifiedSystem(
            args.sscf_checkpoint, base_checkpoint=args.base_checkpoint,
            device=args.device, verbose=True,
        )
        for name in required:
            raw = np.asarray(segments[name], dtype=np.uint8)
            y = np.asarray(bundle[name + "__y"], dtype=np.float32)
            X = np.asarray(bundle[name + "__X"], dtype=np.float32)
            rawn = np.asarray(bundle[name + "__rawn"], dtype=np.float32)
            zbase = np.asarray(bundle[name + "__zbase"], dtype=np.float32)
            ex = np.asarray(bundle[name + "__ex"], dtype=np.float32) if name + "__ex" in bundle else None
            rss = np.asarray(bundle[name + "__rss"], dtype=np.float32) if name + "__rss" in bundle else None
            if len(y) != 8 * len(raw) or X.shape[0] != len(y):
                raise SystemExit(f"m2/byte alignment failure: {name}")
            mask = system.mask_from_evidence(ex, rss) if ex is not None and rss is not None else np.ones(len(y), np.float32)
            with torch.inference_mode():
                wb = system.wiki_bit_logits_from_segment(raw)
            logits[name] = np.asarray(system.predict_bits(
                X, y, zbase, rawn=rawn, mask=mask, wiki_bits=wb,
                use_wiki_expert=True,
            ), dtype=np.float64).reshape(-1, 8)
        source = f"model:{args.sscf_checkpoint}"
        device_used = args.device
        gpu_name = torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") else None
    return segments, evidence_masks, logits, source, device_used, gpu_name, time.time() - started


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m2-data", type=Path, required=True)
    ap.add_argument("--wiki-train", type=Path, required=True)
    ap.add_argument("--wiki-valid", type=Path, required=True)
    ap.add_argument("--dev-file", type=Path, required=True)
    ap.add_argument("--base-checkpoint", type=Path, required=True)
    ap.add_argument("--sscf-checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--logits-npz", type=Path, default=None)
    ap.add_argument("--online-control-seeds", default="11,23,37,53")
    ap.add_argument("--online-recovery-tolerance", type=float, default=1e-4)
    ap.add_argument("--arb-eta-grid", default="1,2,4,8,16")
    ap.add_argument("--arb-floor-grid", default="0.01,0.05")
    ap.add_argument("--arb-loss-clip", type=float, default=1.0)
    ap.add_argument("--arb-trajectory-stride", type=int, default=256)
    args = ap.parse_args()

    for p in (args.m2_data, args.wiki_train, args.wiki_valid, args.dev_file,
              args.base_checkpoint, args.sscf_checkpoint):
        if not p.is_file():
            raise SystemExit(f"missing input: {p}")
    if args.logits_npz is not None and not args.logits_npz.is_file():
        raise SystemExit(f"missing saved logits: {args.logits_npz}")
    control_seeds = [int(v) for v in args.online_control_seeds.split(",")]
    if not control_seeds or args.online_recovery_tolerance <= 0:
        raise SystemExit("invalid control seeds or recovery tolerance")
    etas = [float(v) for v in args.arb_eta_grid.split(",")]
    floors = [float(v) for v in args.arb_floor_grid.split(",")]
    if (not etas or not floors or any(v < 0 for v in etas)
            or any(not 0.0 < v < 1.0 for v in floors)
            or (args.arb_loss_clip is not None and args.arb_loss_clip <= 0)
            or args.arb_trajectory_stride < 1):
        raise SystemExit("invalid arbitration grid/parameters")

    started = time.time()
    required = CAL_PREFIXES + [f"{p}__{j}" for p in PANELS for j in (0, 1)]
    (segments, evidence_masks, logits, logits_source,
     device_used, gpu_name, load_seconds) = load_logits_and_segments(args, required)

    # Stage A: unchanged exact reference recovery gate.
    exact_segments, exact_panel_means, exact_max_abs_error, exact_controls_pass = (
        evaluate_exact_stage(segments, logits, evidence_masks, control_seeds)
    )
    exact_gate = bool(
        exact_max_abs_error <= args.online_recovery_tolerance
        and exact_controls_pass
    )
    base_report = {
        "status": "ONLINE_RESIDUAL_EXPERT_ARBITRATION_EVALUATION",
        "format": FORMAT,
        "device": device_used,
        "gpu_name": gpu_name,
        "logits_source": logits_source,
        "load_seconds": load_seconds,
        "online_exact_reference": {
            "context_bytes": 2, "strength": 0.2, "count_scale": 64.0,
            "max_correction": 0.15,
            "evidence_mask_rule": "(ex>=12)|(rss>0.05)",
            "mask_gates_updates_and_corrections": True,
            "loss_masked": False,
        },
        "online_exact_control_seeds": control_seeds,
        "online_exact_segments": exact_segments,
        "online_exact_panel_means": exact_panel_means,
        "online_exact_expected_reference": EXACT_EXPECTED,
        "online_exact_recovery_max_abs_error": exact_max_abs_error,
        "online_exact_recovery_tolerance": args.online_recovery_tolerance,
        "online_exact_controls_pass": exact_controls_pass,
        "online_exact_recovery_gate": exact_gate,
        "arbitration_evaluated": False,
        "memory_source_sha256": sha256(args.wiki_valid),
        "checkpoint_sha256": sha256(args.sscf_checkpoint),
        "base_checkpoint_sha256": sha256(args.base_checkpoint),
        "m2_sha256": sha256(args.m2_data),
        "git_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=False,
        ).stdout.strip() or None,
    }
    if not exact_gate:
        base_report["status"] = "EXACT_ONLINE_RECOVERY_FAILED_ARBITRATION_NOT_EVALUATED"
        base_report["elapsed_seconds"] = time.time() - started
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(base_report, indent=2) + "\n")
        print(json.dumps({
            "status": base_report["status"],
            "online_exact_recovery_max_abs_error": exact_max_abs_error,
            "online_exact_controls_pass": exact_controls_pass,
            "online_exact_recovery_gate": exact_gate,
            "out": str(args.out),
        }, indent=2), flush=True)
        return 1

    hierarchy_reference = evaluate_hierarchy_reference(
        segments, logits, evidence_masks, exact_panel_means
    )

    variants = {}
    variant_specs = (
        ("full_width0", (4, 2, 1, 0)),
        ("ablation_no_width0", (4, 2, 1)),
    )
    for variant_key, widths in variant_specs:
        variant_started = time.time()
        names = ["incumbent"] + [f"w{w}" for w in widths]
        priors = initial_prior_candidates(widths)
        built_cal = {}
        for name in CAL_PREFIXES:
            raw = np.asarray(segments[name], dtype=np.uint8).reshape(-1)
            built_cal[name] = build_expert_predictions(
                raw, logits[name], evidence_masks[name], widths=widths,
                strength=0.2, count_scale=64.0, max_correction=0.15,
            )
        calibration = []
        for prior_name, init in priors:
            for eta in etas:
                for floor in floors:
                    cand_scores = []
                    delta_scores = []
                    for name in CAL_PREFIXES:
                        res = arbitrate_online_experts(
                            built_cal[name], eta=eta,
                            incumbent_floor=floor,
                            initial_weights=init,
                            loss_clip=args.arb_loss_clip,
                            record_trajectory=False, detailed=False,
                        )
                        cand_scores.append(float(res["candidate_bpb"]))
                        delta_scores.append(float(res["delta_bpb"]))
                    calibration.append({
                        "prior_name": prior_name,
                        "initial_weights": {
                            names[j]: float(init[j]) for j in range(len(names))
                        },
                        "eta": float(eta),
                        "incumbent_floor": float(floor),
                        "loss_clip": None if args.arb_loss_clip is None else float(args.arb_loss_clip),
                        "mean_candidate_bpb": float(np.mean(cand_scores)),
                        "mean_delta_bpb": float(np.mean(delta_scores)),
                        "segment_candidate_bpb": {
                            name: float(score) for name, score in zip(CAL_PREFIXES, cand_scores)
                        },
                    })
        selected_row = min(
            calibration,
            key=lambda r: (
                r["mean_candidate_bpb"], r["eta"],
                r["incumbent_floor"], r["prior_name"],
            ),
        )
        selected = {
            "prior_name": selected_row["prior_name"],
            "initial_weights": selected_row["initial_weights"],
            "initial_weight_vector": [float(x) for x in next(
                init for pname, init in priors
                if pname == selected_row["prior_name"]
            )],
            "eta": selected_row["eta"],
            "incumbent_floor": selected_row["incumbent_floor"],
            "loss_clip": selected_row["loss_clip"],
            "widths": list(widths),
            "calibration_mean_candidate_bpb": selected_row["mean_candidate_bpb"],
            "calibration_mean_delta_bpb": selected_row["mean_delta_bpb"],
        }
        del built_cal

        true_segments = {}
        sign_controls = {}
        mismatch_controls = {}
        sign_by_seed = {}
        mismatch_by_seed = {}
        for panel in PANELS:
            for j in (0, 1):
                name = f"{panel}__{j}"
                raw = np.asarray(segments[name], dtype=np.uint8).reshape(-1)
                z = logits[name].astype(np.float64)
                mask = evidence_masks[name]
                built = build_expert_predictions(
                    raw, z, mask, widths=widths, strength=0.2,
                    count_scale=64.0, max_correction=0.15,
                )
                true_result = arbitrate_online_experts(
                    built, eta=selected["eta"],
                    incumbent_floor=selected["incumbent_floor"],
                    initial_weights=selected["initial_weight_vector"],
                    loss_clip=args.arb_loss_clip,
                    record_trajectory=True,
                    trajectory_stride=args.arb_trajectory_stride,
                    detailed=True,
                )
                true_result.update({
                    "format": FORMAT,
                    "strength": 0.2, "count_scale": 64.0,
                    "max_correction": 0.15,
                })
                true_segments[name] = true_result
                sign_vals, mismatch_vals = [], []
                sign_by_seed[name] = {}
                mismatch_by_seed[name] = {}
                for control_name, store, by_seed in (
                    ("sign", sign_vals, sign_by_seed[name]),
                    ("mismatch", mismatch_vals, mismatch_by_seed[name]),
                ):
                    for seed in control_seeds:
                        cbuilt = build_expert_predictions(
                            raw, z, mask, widths=widths, strength=0.2,
                            count_scale=64.0, max_correction=0.15,
                            control=control_name, seed=seed,
                        )
                        cres = arbitrate_online_experts(
                            cbuilt, eta=selected["eta"],
                            incumbent_floor=selected["incumbent_floor"],
                            initial_weights=selected["initial_weight_vector"],
                            loss_clip=args.arb_loss_clip,
                            record_trajectory=False, detailed=False,
                        )
                        val = float(cres["candidate_bpb"])
                        store.append(val)
                        by_seed[str(seed)] = val
                sign_controls[name] = float(np.mean(sign_vals))
                mismatch_controls[name] = float(np.mean(mismatch_vals))

        panel_means = {}
        for panel in PANELS:
            rows = [true_segments[f"{panel}__{j}"] for j in (0, 1)]
            inc = float(np.mean([r["incumbent_bpb"] for r in rows]))
            cand = float(np.mean([r["candidate_bpb"] for r in rows]))
            delta = float(np.mean([r["delta_bpb"] for r in rows]))
            sign = float(np.mean([sign_controls[f"{panel}__{j}"] for j in (0, 1)]))
            mism = float(np.mean([mismatch_controls[f"{panel}__{j}"] for j in (0, 1)]))
            exact_cand = exact_panel_means[panel]["exact_online_bpb"]
            hier_cand = hierarchy_reference["panel_means"][panel]["hierarchical_online_bpb"]
            panel_means[panel] = {
                "incumbent_bpb": inc,
                "candidate_bpb": cand,
                "delta_bpb": delta,
                "exact_online_bpb": exact_cand,
                "vs_exact_bpb": cand - exact_cand,
                "beats_exact_reference": bool(cand < exact_cand),
                "hierarchy_online_bpb": hier_cand,
                "vs_hierarchy_bpb": cand - hier_cand,
                "sign_control_bpb": sign,
                "mismatch_control_bpb": mism,
                "delta_vs_sign_control": cand - sign,
                "delta_vs_mismatch_control": cand - mism,
                "beats_both_controls": bool(cand < sign and cand < mism),
                "expert_stats": summarize_panel_expert_stats(rows),
            }

        controls_pass = all(v["beats_both_controls"] for v in panel_means.values())
        beats_exact_clean = all(
            panel_means[p]["candidate_bpb"]
            < exact_panel_means[p]["exact_online_bpb"]
            for p in CLEAN_PANELS
        )
        clean_mean_delta_vs_exact = float(np.mean([
            panel_means[p]["candidate_bpb"] - exact_panel_means[p]["exact_online_bpb"]
            for p in CLEAN_PANELS
        ]))
        noise_non_regression = all(
            panel_means[p]["delta_bpb"] <= 0.0 for p in NOISE_PANELS
        )
        rejection_reasons = []
        if not controls_pass:
            rejection_reasons.append("failed_to_beat_both_controls_on_all_panels")
        if not beats_exact_clean:
            rejection_reasons.append("did_not_beat_exact_reference_on_both_clean_panels")
        if not noise_non_regression:
            rejection_reasons.append("noise_panel_regression_vs_incumbent")
        evaluation_gate = bool(
            exact_gate and controls_pass and beats_exact_clean
            and noise_non_regression
        )

        width0_measurement = {"present": "w0" in names}
        if width0_measurement["present"]:
            panel_w0 = {
                p: {
                    "mean_weight": panel_means[p]["expert_stats"]["w0"]["mean_weight"],
                    "max_weight": panel_means[p]["expert_stats"]["w0"]["max_weight"],
                    "mean_weighted_abs_probability_shift_on_masked": panel_means[p]["expert_stats"]["w0"]["mean_weighted_abs_probability_shift_on_masked"],
                    "standalone_delta_bpb": panel_means[p]["expert_stats"]["w0"]["standalone_delta_bpb"],
                }
                for p in PANELS
            }
            width0_measurement.update({
                "panel": panel_w0,
                "clean_mean_weight": float(np.mean([panel_w0[p]["mean_weight"] for p in CLEAN_PANELS])),
                "noise_mean_weight": float(np.mean([panel_w0[p]["mean_weight"] for p in NOISE_PANELS])),
                "clean_mean_weighted_abs_shift": float(np.mean([
                    panel_w0[p]["mean_weighted_abs_probability_shift_on_masked"] for p in CLEAN_PANELS
                ])),
                "noise_mean_weighted_abs_shift": float(np.mean([
                    panel_w0[p]["mean_weighted_abs_probability_shift_on_masked"] for p in NOISE_PANELS
                ])),
            })

        variants[variant_key] = {
            "widths": list(widths),
            "selected": selected,
            "calibration_rows": len(calibration),
            "calibration": calibration,
            "segments": {
                "true": true_segments,
                "sign_control_bpb": sign_controls,
                "mismatch_control_bpb": mismatch_controls,
                "sign_control_by_seed": sign_by_seed,
                "mismatch_control_by_seed": mismatch_by_seed,
            },
            "panel_means": panel_means,
            "controls_pass": controls_pass,
            "beats_exact_on_both_clean_panels": beats_exact_clean,
            "clean_mean_delta_vs_exact_bpb": clean_mean_delta_vs_exact,
            "noise_non_regression": noise_non_regression,
            "width0_measurement": width0_measurement,
            "evaluation_gate": evaluation_gate,
            "rejection_reasons": rejection_reasons,
            "variant_elapsed_seconds": time.time() - variant_started,
        }

    passing_variants = [
        k for k, v in variants.items() if v["evaluation_gate"]
    ]
    report = dict(base_report)
    report.update({
        "arbitration_evaluated": True,
        "hierarchy_reference": hierarchy_reference,
        "arbitration_calibration_prefixes": CAL_PREFIXES,
        "arbitration_loss_clip": None if args.arb_loss_clip is None else float(args.arb_loss_clip),
        "arbitration_eta_grid": etas,
        "arbitration_floor_grid": floors,
        "arbitration_variants": variants,
        "passing_variants": passing_variants,
        "recommended_variant": passing_variants[0] if passing_variants else None,
        "arbitration_research_gate": bool(passing_variants),
        "elapsed_seconds": time.time() - started,
        "provenance_warning": (
            "Disjointness assumes wiki_valid.raw was excluded from SSCF checkpoint "
            "training. Verify the checkpoint's training manifest before interpreting results."
        ),
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    compact = {
        "status": report["status"],
        "online_exact_recovery_gate": exact_gate,
        "online_exact_recovery_max_abs_error": exact_max_abs_error,
        "online_exact_controls_pass": exact_controls_pass,
        "passing_variants": passing_variants,
        "recommended_variant": report["recommended_variant"],
        "variants": {},
        "elapsed_seconds": report["elapsed_seconds"],
        "out": str(args.out),
    }
    for key, variant in variants.items():
        compact["variants"][key] = {
            "selected": variant["selected"],
            "evaluation_gate": variant["evaluation_gate"],
            "rejection_reasons": variant["rejection_reasons"],
            "controls_pass": variant["controls_pass"],
            "beats_exact_on_both_clean_panels": variant["beats_exact_on_both_clean_panels"],
            "noise_non_regression": variant["noise_non_regression"],
            "panel_means": {
                p: {
                    k: v for k, v in row.items()
                    if k not in ("expert_stats",)
                }
                for p, row in variant["panel_means"].items()
            },
        }
    print(json.dumps(compact, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
