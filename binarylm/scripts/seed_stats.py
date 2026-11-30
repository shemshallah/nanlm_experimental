#!/usr/bin/env python3
"""Aggregate per-seed retrieval probes into seed-level statistics.

Trial-level confidence intervals describe uncertainty within one trained
model.  They do not describe uncertainty across independently trained models
or independently sampled motif sets.  This script reads one probe JSON per
run and reports the between-run mean, standard deviation, standard error,
t interval, sign test, and a leave-one-out summary.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def sign_test_one_sided(values: np.ndarray) -> float:
    """P(at least as many positive values | fair coin), one-sided."""
    n = len(values)
    k = int((values > 0).sum())
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / (2**n)
    return tail


def interval(values: np.ndarray) -> tuple[float, float, float, float]:
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n > 1 else 0.0
    t = T975.get(n - 1, 1.96)
    return mean, sd, sem, t * sem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("probes", nargs="+", type=Path)
    ap.add_argument("--metric", default="first_bit_advantage")
    ap.add_argument("--gap", type=int, default=4)
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    rows = []
    for path in args.probes:
        data = json.loads(path.read_text())
        match = [r for r in data["results"] if r["gap"] == args.gap]
        if not match:
            raise SystemExit(f"{path}: gap {args.gap} not found")
        rows.append((path, float(match[0][args.metric])))

    values = np.array([v for _, v in rows])
    mean, sd, sem, half = interval(values)
    lo, hi = mean - half, mean + half
    p_sign = sign_test_one_sided(values)

    print(f"metric={args.metric} gap={args.gap} runs={len(values)}")
    if args.label:
        print(f"label={args.label}")
    for path, value in rows:
        print(f"  {value:+.4f}  {path}")
    print(
        f"mean={mean:+.4f} sd={sd:.4f} sem={sem:.4f} "
        f"t95=[{lo:+.4f}, {hi:+.4f}] sign_p={p_sign:.4f}"
    )

    print("leave-one-out:")
    for i, (path, _) in enumerate(rows):
        kept = np.delete(values, i)
        m, s, se, h = interval(kept)
        print(f"  drop {path.name}: mean={m:+.4f} t95=[{m - h:+.4f}, {m + h:+.4f}]")

    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps(
                {
                    "metric": args.metric,
                    "gap": args.gap,
                    "label": args.label,
                    "values": [
                        {"probe": str(path), "value": value} for path, value in rows
                    ],
                    "mean": mean,
                    "sd": sd,
                    "sem": sem,
                    "t95": [lo, hi],
                    "sign_test_p": p_sign,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
