"""Stage A parity check: pinned exact online reference on saved T4 logits.

Uses the original ``binarylm.online_residual_memory`` implementation directly.
No model inference or GPU work is performed; catches evaluator-semantics drift
before any hierarchy campaign.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from binarylm.online_residual_memory import (
    evaluate_online_stream, evidence_mask_from_bundle,
)

PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
CONTROL_SEEDS = [11, 23, 37, 53]
EXPECTED = {
    "wiki_valid_clean": {
        "incumbent_bpb": 1.2109339702459583,
        "exact_online_bpb": 1.2106942381084242,
        "exact_delta_bpb": -0.00023973213753403222,
        "sign_control_bpb": 1.2112205315576265,
        "mismatch_control_bpb": 1.2118661368360248,
    },
    "wiki_valid_noise": {
        "incumbent_bpb": 2.4936000402704046,
        "exact_online_bpb": 2.493597384351052,
        "exact_delta_bpb": -2.6559193524455793e-06,
        "sign_control_bpb": 2.493602754934484,
        "mismatch_control_bpb": 2.4936001445252876,
    },
    "dev_clean": {
        "incumbent_bpb": 2.343426153079079,
        "exact_online_bpb": 2.338883910156312,
        "exact_delta_bpb": -0.004542242922767059,
        "sign_control_bpb": 2.3511976844583877,
        "mismatch_control_bpb": 2.346542385815213,
    },
    "dev_noise": {
        "incumbent_bpb": 3.063744742971158,
        "exact_online_bpb": 3.0637208747503584,
        "exact_delta_bpb": -2.386822079980533e-05,
        "sign_control_bpb": 3.06373677781996,
        "mismatch_control_bpb": 3.0637452463270645,
    },
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logits", type=Path, required=True)
    ap.add_argument("--m2-data", type=Path, required=True)
    ap.add_argument("--reference-report", type=Path, default=None)
    ap.add_argument("--tolerance", type=float, default=1e-6)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if not args.logits.is_file() or not args.m2_data.is_file():
        raise SystemExit("missing logits or m2_data")
    if args.reference_report is not None:
        ref = json.loads(args.reference_report.read_text())["panel_means"]
        expected = {
            p: {k: float(ref[p][k]) for k in (
                "incumbent_bpb", "exact_online_bpb", "exact_delta_bpb",
                "sign_control_bpb", "mismatch_control_bpb")}
            for p in PANELS
        }
    else:
        expected = EXPECTED
    npz = np.load(args.logits, allow_pickle=False)
    bundle = np.load(args.m2_data, allow_pickle=False)
    actual = {}
    max_abs_error = 0.0
    for panel in PANELS:
        inc, cand, delta, sign, mism = [], [], [], [], []
        for j in (0, 1):
            name = f"{panel}__{j}"
            raw = np.asarray(npz[name + "__raw"], dtype=np.uint8).reshape(-1)
            z = np.asarray(npz[name + "__z"], dtype=np.float64).reshape(-1, 8)
            ex = bundle[name + "__ex"] if name + "__ex" in bundle else None
            rss = bundle[name + "__rss"] if name + "__rss" in bundle else None
            mask = evidence_mask_from_bundle(ex, rss, len(raw))
            true = evaluate_online_stream(
                raw, z, mask, context_bytes=2, strength=0.2, count_scale=64.0,
                max_correction=0.15, control="none",
            )
            inc.append(true["incumbent_bpb"])
            cand.append(true["candidate_bpb"])
            delta.append(true["delta_bpb"])
            sign.append(float(np.mean([
                evaluate_online_stream(
                    raw, z, mask, context_bytes=2, strength=0.2,
                    count_scale=64.0, max_correction=0.15,
                    control="sign", seed=s,
                )["candidate_bpb"] for s in CONTROL_SEEDS
            ])))
            mism.append(float(np.mean([
                evaluate_online_stream(
                    raw, z, mask, context_bytes=2, strength=0.2,
                    count_scale=64.0, max_correction=0.15,
                    control="mismatch", seed=s,
                )["candidate_bpb"] for s in CONTROL_SEEDS
            ])))
        row = {
            "incumbent_bpb": float(np.mean(inc)),
            "exact_online_bpb": float(np.mean(cand)),
            "exact_delta_bpb": float(np.mean(delta)),
            "sign_control_bpb": float(np.mean(sign)),
            "mismatch_control_bpb": float(np.mean(mism)),
        }
        row["delta_vs_sign_control"] = row["exact_online_bpb"] - row["sign_control_bpb"]
        row["delta_vs_mismatch_control"] = row["exact_online_bpb"] - row["mismatch_control_bpb"]
        row["beats_both_controls"] = bool(
            row["exact_online_bpb"] < row["sign_control_bpb"]
            and row["exact_online_bpb"] < row["mismatch_control_bpb"]
        )
        row["max_abs_error"] = max(
            abs(row[k] - expected[panel][k]) for k in expected[panel]
        )
        max_abs_error = max(max_abs_error, row["max_abs_error"])
        actual[panel] = row
    controls_ok = all(r["beats_both_controls"] for r in actual.values())
    passed = bool(max_abs_error <= args.tolerance and controls_ok)
    report = {
        "status": "EXACT_ONLINE_PARITY_CHECK",
        "parity_pass": passed,
        "tolerance": args.tolerance,
        "max_abs_error": max_abs_error,
        "controls_pass": controls_ok,
        "actual": actual,
        "expected": expected,
        "config": {"context_bytes": 2, "strength": 0.2, "count_scale": 64.0,
                   "max_correction": 0.15, "control_seeds": CONTROL_SEEDS},
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
