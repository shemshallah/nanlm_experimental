#!/usr/bin/env python3
"""Long-gap memory retrieval probe.

For each gap length, plant a 64-bit motif, fill the gap with random bits, then
ask the model to predict the same motif again.  The control is the identical
prefix and gap followed by a different motif of the same length.  The
retrieval advantage is `loss(control) - loss(repeat)`; positive means the
model carried the motif across the gap.

This is a direct test of long-distance memory, not next-bit language loss.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.model import BinaryLM

GAPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]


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


def score_sequences(
    model: BinaryLM,
    seqs: torch.Tensor,
    target_start: int,
    target_len: int,
    *,
    chunk: int = 512,
) -> np.ndarray:
    device = seqs.device
    b, t = seqs.shape
    state = model.init_state(b, device)
    prev = torch.zeros(b, 1, device=device)
    loss = torch.zeros(b, target_len, device=device)
    with torch.no_grad():
        for start in range(0, t, chunk):
            end = min(t, start + chunk)
            y = seqs[:, start:end].float()
            x = torch.cat([prev, y[:, :-1] * 2 - 1], dim=1)
            logits, state = model(x, state)
            lo = max(target_start, start)
            hi = min(target_start + target_len, end)
            if lo < hi:
                sl = slice(lo - start, hi - start)
                l = F.binary_cross_entropy_with_logits(
                    logits[:, sl], y[:, sl], reduction="none"
                )
                loss[:, lo - target_start : hi - target_start] = l
            prev = y[:, -1:]
            state = state.detach()
    return loss.cpu().numpy()


def bootstrap_ci(x: np.ndarray, n: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("artifacts/run_v12_10b_hd/final.pt"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/run_v12_10b_hd/memory_retrieval.json"))
    ap.add_argument("--md", type=Path, default=Path("MEMORY_RETRIEVAL.md"))
    ap.add_argument("--trials", type=int, default=64)
    ap.add_argument("--motif-bits", type=int, default=64)
    ap.add_argument("--gaps", default="", help="comma-separated gap lengths; default is the full sweep")
    ap.add_argument("--exclude-json", type=Path, default=None,
                    help="curriculum JSON whose motif_set is excluded from sampling")
    ap.add_argument("--shuffle-prefix", action="store_true",
                    help="add a shuffled-prefix history control")
    ap.add_argument("--prefix-bits", type=int, default=0,
                    help="random bits before the first motif (location control)")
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

    rng = np.random.default_rng(2026)
    gaps = [int(x) for x in args.gaps.split(",") if x] if args.gaps else GAPS
    excluded = None
    if args.exclude_json is not None:
        meta = json.loads(args.exclude_json.read_text())
        raw = meta.get("motif_set", {}).get(str(args.motif_bits))
        if raw and args.motif_bits <= 8:
            excluded = {int(v) for v in raw}
            print(f"excluding {len(excluded)} training motifs", flush=True)
    results = []
    for gap in gaps:
        n = args.trials
        m = args.motif_bits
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
        if args.shuffle_prefix:
            for i in range(n):
                rng.shuffle(shuf[i, args.prefix_bits : args.prefix_bits + m])
        blocks = [same, diff, shuf] if args.shuffle_prefix else [same, diff]
        seqs = torch.from_numpy(np.concatenate(blocks, axis=0).copy()).to(device)
        target_start = args.prefix_bits + m + gap
        losses = score_sequences(model, seqs, target_start, m)
        same = losses[:n]
        diff = losses[n : 2 * n]
        shuf_l = losses[2 * n :] if args.shuffle_prefix else None
        adv = diff - same
        lo, hi = bootstrap_ci(adv.reshape(-1))
        first_adv = diff[:, 0] - same[:, 0]
        flo, fhi = bootstrap_ci(first_adv)
        pos_adv = adv.mean(axis=0)
        pos_ci = [bootstrap_ci(adv[:, j]) for j in range(m)]
        induction = adv[:, 1:].reshape(-1)
        ilo, ihi = bootstrap_ci(induction)
        extra = {}
        if shuf_l is not None:
            same_shuf = shuf_l - same
            slo, shi = bootstrap_ci(same_shuf.reshape(-1))
            sf = shuf_l[:, 0] - same[:, 0]
            sflo, sfhi = bootstrap_ci(sf)
            shuf_induction = same_shuf[:, 1:].reshape(-1)
            silo, sihi = bootstrap_ci(shuf_induction)
            extra = {
                "shuffled_bits_per_bit": float(shuf_l.mean()),
                "same_vs_shuffled_advantage": float(same_shuf.mean()),
                "same_vs_shuffled_ci95": [slo, shi],
                "same_vs_shuffled_first_bit": float(sf.mean()),
                "same_vs_shuffled_first_bit_ci95": [sflo, sfhi],
                "same_vs_shuffled_induction": float(shuf_induction.mean()),
                "same_vs_shuffled_induction_ci95": [silo, sihi],
            }
        results.append(
            {
                "gap": gap,
                "n": n,
                "same_bits_per_bit": float(same.mean()),
                "different_bits_per_bit": float(diff.mean()),
                "advantage": float(adv.mean()),
                "ci95": [lo, hi],
                "first_bit_same": float(same[:, 0].mean()),
                "first_bit_different": float(diff[:, 0].mean()),
                "first_bit_advantage": float(first_adv.mean()),
                "first_bit_ci95": [flo, fhi],
                "position_advantage": [float(v) for v in pos_adv],
                "position_ci95": [[float(a), float(b)] for a, b in pos_ci],
                "induction_advantage": float(induction.mean()),
                "induction_ci95": [ilo, ihi],
                "oracle_full_advantage": 1.0,
                "oracle_first_bit_advantage": 1.0,
                "marginal_oracle_advantage": 0.0,
                **extra,
            }
        )
        print(results[-1], flush=True)

    out = {
        "checkpoint": str(args.checkpoint),
        "bits": int(ck.get("bits_seen", 0)),
        "motif_bits": args.motif_bits,
        "excluded": len(excluded) if excluded else 0,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    lines = ["# Long-gap memory retrieval", ""]
    lines.append(f"Checkpoint: `{args.checkpoint}`  ")
    lines.append(f"Motif: {args.motif_bits} random bits; {args.trials} paired trials per gap.")
    lines.append("")
    lines.append("| Gap | Same full | Diff full | Full adv. | First-bit adv. | Induction adv. | 95% CI (full) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        lines.append(
            f"| {r['gap']:,} | {r['same_bits_per_bit']:.4f} | "
            f"{r['different_bits_per_bit']:.4f} | {r['advantage']:+.4f} | "
            f"{r['first_bit_advantage']:+.4f} | {r['induction_advantage']:+.4f} | "
            f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] |"
        )
    lines.append("")
    args.md.write_text("\n".join(lines))
    print(f"wrote {args.out} and {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
