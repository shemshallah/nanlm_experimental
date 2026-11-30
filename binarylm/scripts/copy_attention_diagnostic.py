#!/usr/bin/env python3
"""Measure copy-attention mass at the true source position.

The retrieval probe reports whether copying helps.  This diagnostic reports
whether the copy head actually looks at the earlier occurrence of the motif.

Sequence layout (same as ``memory_retrieval.py``):

    [motif m bits][noise g bits][motif or different m bits]

The model is fed the shifted sequence ``x_t = y_{t-1}`` and predicts ``y_t``.
At target step ``t = m + g + k`` the source bit ``y_k`` sits at window index

    j = W - m - g

independent of ``k``.  A copy head that retrieves the earlier motif should put
mass on that index.  A purely positional head can also do this, so the
diagnostic is paired with the same/different/shuffled conditions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from binarylm.model import BinaryLM


def sample_motifs(
    n: int,
    m: int,
    rng: np.random.Generator,
    excluded: set[int] | None = None,
) -> np.ndarray:
    out = rng.integers(0, 2, (n, m), dtype=np.uint8)
    if m <= 8 and excluded:
        weights = 1 << np.arange(m - 1, -1, -1)
        for i in range(n):
            while int(out[i].dot(weights)) in excluded:
                out[i] = rng.integers(0, 2, m, dtype=np.uint8)
    return out


def bootstrap_ci(x: np.ndarray, n: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--motif-bits", type=int, default=8)
    ap.add_argument("--trials", type=int, default=512)
    ap.add_argument("--gaps", default="4,8")
    ap.add_argument("--exclude-json", type=Path, default=None)
    ap.add_argument("--prefix-bits", type=int, default=0)
    ap.add_argument("--head", choices=["copy", "shared"], default="copy")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drop-window", action="store_true",
                    help="zero the shared window gate (scaffold withdrawal)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.enabled = False
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BinaryLM.from_state_dict(
        ck["model"],
        seed=ck.get("config", {}).get("seed", 1234),
        shared_config=ck.get("shared_config"),
        delta_config=ck.get("delta_config"),
    ).to(device)
    model.eval()
    if args.drop_window and model.shared_head is not None and hasattr(model.shared_head, "window_gate"):
        model.shared_head.window_gate.zero_()
    if args.head == "copy" and not model.use_copy_attention:
        raise SystemExit("checkpoint has no copy attention")
    if args.head == "shared" and model.shared_head is None:
        raise SystemExit("checkpoint has no shared address head")

    m = args.motif_bits
    g_values = [int(v) for v in args.gaps.split(",") if v]
    excluded = None
    if args.exclude_json is not None:
        meta = json.loads(args.exclude_json.read_text())
        raw = meta.get("motif_set", {}).get(str(m))
        if raw and m <= 8:
            excluded = {int(v) for v in raw}

    rng = np.random.default_rng(2026)
    results = []
    for gap in g_values:
        n = args.trials
        motif = sample_motifs(n, m, rng, excluded)
        other = sample_motifs(n, m, rng, excluded)
        for i in range(n):
            while np.array_equal(motif[i], other[i]):
                other[i] = sample_motifs(1, m, rng, excluded)[0]
        noise = rng.integers(0, 2, (n, gap), dtype=np.uint8)
        prefix = rng.integers(0, 2, (n, args.prefix_bits), dtype=np.uint8)
        same = np.concatenate([prefix, motif, noise, motif], axis=1)
        diff = np.concatenate([prefix, motif, noise, other], axis=1)
        shuf = same.copy()
        for i in range(n):
            rng.shuffle(shuf[i, args.prefix_bits : args.prefix_bits + m])
        blocks = np.concatenate([same, diff, shuf], axis=0)
        seqs = torch.from_numpy(blocks.copy()).to(device)

        # Input at step t is y_{t-1}; prepend a zero.
        y = seqs.float()
        prev = torch.zeros(y.shape[0], 1, device=device)
        x = torch.cat([prev, y[:, :-1] * 2 - 1], dim=1)
        with torch.no_grad():
            if args.head == "shared":
                _, _, attn = model(x, return_shared_attention=True)
            else:
                _, _, attn = model(x, return_attention=True)
        # attn: (3n, T, W)
        target_start = args.prefix_bits + m + gap
        src_idx = model.copy_window - m - gap
        if not (0 <= src_idx < model.copy_window):
            raise SystemExit(f"source index {src_idx} outside the copy window")

        def mass(
            block: torch.Tensor, start: int, stop: int
        ) -> np.ndarray:
            return block[
                :, target_start + start : target_start + stop, src_idx
            ].cpu().numpy()

        a_same, a_diff, a_shuf = attn[:n], attn[n : 2 * n], attn[2 * n :]
        same_src = mass(a_same, 0, m)
        diff_src = mass(a_diff, 0, m)
        shuf_src = mass(a_shuf, 0, m)
        same_first = same_src[:, 0]
        diff_first = diff_src[:, 0]
        same_ind = same_src[:, 1:]
        diff_ind = diff_src[:, 1:]
        shuf_ind = shuf_src[:, 1:]

        trial_adv = same_src.mean(axis=1) - diff_src.mean(axis=1)
        trial_adv_ind = same_ind.mean(axis=1) - diff_ind.mean(axis=1)
        trial_adv_first = same_first - diff_first
        alo, ahi = bootstrap_ci(trial_adv)
        ilo, ihi = bootstrap_ci(trial_adv_ind)
        flo, fhi = bootstrap_ci(trial_adv_first)
        slo, shi = bootstrap_ci(
            (same_src - shuf_src).mean(axis=1)
        )

        results.append(
            {
                "gap": gap,
                "n": n,
                "window": model.copy_window,
                "source_index": src_idx,
                "source_mass_same": float(same_src.mean()),
                "source_mass_different": float(diff_src.mean()),
                "source_mass_shuffled": float(shuf_src.mean()),
                "source_mass_uniform": 1.0 / model.copy_window,
                "source_mass_same_by_position": [
                    float(v) for v in same_src.mean(axis=0)
                ],
                "source_mass_diff_by_position": [
                    float(v) for v in diff_src.mean(axis=0)
                ],
                "same_minus_diff": float(trial_adv.mean()),
                "same_minus_diff_ci95": [alo, ahi],
                "same_minus_diff_first": float(trial_adv_first.mean()),
                "same_minus_diff_first_ci95": [flo, fhi],
                "same_minus_diff_induction": float(trial_adv_ind.mean()),
                "same_minus_diff_induction_ci95": [ilo, ihi],
                "same_minus_shuffled": float((same_src - shuf_src).mean()),
                "same_minus_shuffled_ci95": [slo, shi],
            }
        )
        print(results[-1], flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "motif_bits": m,
                "contextual": bool(model.copy_contextual),
                "head": args.head,
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
