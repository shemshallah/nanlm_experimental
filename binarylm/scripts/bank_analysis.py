#!/usr/bin/env python3
"""Bank-by-bank density, persistence, orthogonality, and causal analysis.

This is the diagnostic requested by the developmental assessment.  It treats
the five banks as separate state spaces and reports:

  * effective rank / spectral entropy / activity variance
  * lagged autocorrelation (learned persistence)
  * average gate and implied half-life
  * pairwise linear CKA (cross-bank orthogonality)
  * causal readout ablation (how much each bank contributes to prediction)

The checkpoint is not modified; the readout ablation restores the weights.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from binarylm.evaluate import load_bits, score_bits
from binarylm.model import BinaryLM

BANK_NAMES = ("memory", "abstract_u", "abstract_v", "deep_p", "deep_r")


@torch.no_grad()
def collect_bank_states(
    model: BinaryLM,
    bits: np.ndarray,
    *,
    batch: int,
    window: int,
    n_windows: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    """Return (n_banks, N, T_bytes, D) byte-boundary states and gate stats."""
    total = batch * window * n_windows
    if len(bits) < total:
        raise ValueError("not enough bits for the requested collection")
    data = bits[:total].reshape(batch, -1)
    state = model.init_state(batch, device)
    prev = torch.zeros(batch, 1, device=device)
    bank_seq = []
    gate_acc = [[] for _ in range(model.n_banks)]
    for w in range(n_windows):
        chunk = torch.from_numpy(
            data[:, w * window : (w + 1) * window].copy()
        ).to(device).float()
        x = torch.cat([prev, chunk[:, :-1] * 2 - 1], dim=1)
        state_in = state
        _, state, banks = model(x, state, return_banks=True)
        # Byte-boundary samples: t = 7, 15, ...
        bank_seq.append(banks[:, :, 7::8, :].detach().cpu())
        z, _ = model.gru(x.unsqueeze(-1), state_in.h)
        inp = z
        for i, bank in enumerate(model.banks):
            _, a = bank.rates(inp)
            gate_acc[i].append(float(a.mean()))
            inp = banks[i]
        prev = chunk[:, -1:] * 2 - 1
        state = state.detach()
    seq = torch.cat(bank_seq, dim=1)  # (n_banks, n_windows*batch, T_bytes, D)
    gates = {
        BANK_NAMES[i]: {
            "mean_gate": float(np.mean(gate_acc[i])) if gate_acc[i] else None,
            "half_life_bits": (
                float(math.log(0.5) / math.log(max(1e-12, 1.0 - np.mean(gate_acc[i]))))
                if gate_acc[i] and np.mean(gate_acc[i]) < 1.0
                else None
            ),
        }
        for i in range(model.n_banks)
    }
    return seq, gates


def _spectrum(x: torch.Tensor) -> dict:
    x = x.float()
    x = x - x.mean(0, keepdim=True)
    cov = x.T @ x / max(1, len(x) - 1)
    e = torch.linalg.eigvalsh(cov).clamp_min(0)
    trace = float(e.sum())
    p = e / max(trace, 1e-30)
    p = p[p > 0]
    eff_rank = float(torch.exp(-(p * torch.log(p)).sum()))
    entropy = float(-(p * torch.log(p)).sum() / math.log(len(e)))
    return {
        "effective_rank": eff_rank,
        "spectral_entropy": entropy,
        "variance_trace": trace,
        "activity_variance": float(x.var(dim=0).mean()),
        "eigenvalues": [float(v) for v in e.flip(0)],
    }


def _cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.float() - x.float().mean(0, keepdim=True)
    y = y.float() - y.float().mean(0, keepdim=True)
    num = float(torch.linalg.matrix_norm(x.T @ y, ord="fro") ** 2)
    den = float(
        torch.linalg.matrix_norm(x.T @ x, ord="fro")
        * torch.linalg.matrix_norm(y.T @ y, ord="fro")
    )
    return num / max(den, 1e-30)


def _autocorr(seq: torch.Tensor, lags: list[int]) -> dict:
    # seq: (N, T, D)
    x = seq.float()
    x = x - x.mean(dim=(0, 1), keepdim=True)
    var = float((x * x).mean())
    out = {}
    for lag in lags:
        if lag >= x.shape[1]:
            continue
        out[str(lag)] = float((x[:, :-lag] * x[:, lag:]).mean() / max(var, 1e-30))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("artifacts/run/final.pt"))
    ap.add_argument("--val-bits", type=Path, default=Path("artifacts/run/val_text.bin"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/run/bank_analysis.json"))
    ap.add_argument("--md", type=Path, default=Path("BANK_ANALYSIS.md"))
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--causal-bits", type=int, default=8_388_608)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.enabled = False
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BinaryLM.from_state_dict(
        ck["model"], seed=ck.get("config", {}).get("seed", 1234)
    ).to(device)
    model.eval()

    bits = load_bits(args.val_bits)
    seq, gates = collect_bank_states(
        model,
        bits,
        batch=args.batch,
        window=args.window,
        n_windows=args.windows,
        device=device,
    )
    # Trim byte-boundary states; keep only the first window for clean per-lane
    # autocorrelation, but use all windows for the density matrix.
    n_banks, n_lanes, t_bytes, dim = seq.shape
    result = {
        "checkpoint": str(args.checkpoint),
        "bits": int(ck.get("bits_seen", 0)),
        "phase": ck.get("phase_name", ""),
        "n_windows": args.windows,
        "batch": args.batch,
        "window": args.window,
        "byte_states": int(n_lanes * t_bytes),
        "banks": [],
        "cka": [],
    }
    flat = []
    for i in range(n_banks):
        x = seq[i].reshape(-1, dim)
        flat.append(x)
        spec = _spectrum(x)
        # Autocorrelation on the sequence axis, using the first window per lane.
        acf = _autocorr(seq[i][:, : t_bytes, :], [1, 2, 4, 8, 16, 32])
        spec.update(
            {
                "name": BANK_NAMES[i],
                "index": i,
                "gate": gates.get(BANK_NAMES[i], {}),
                "autocorrelation_bytes": acf,
            }
        )
        result["banks"].append(spec)
    for i in range(n_banks):
        row = []
        for j in range(n_banks):
            row.append(_cka(flat[i], flat[j]) if i != j else 1.0)
        result["cka"].append(row)

    # Causal readout ablation on a packed validation stream.
    base = score_bits(
        model,
        bits,
        batch_lanes=min(2048, args.batch),
        window=min(512, args.window),
        device=device,
        max_bits=args.causal_bits,
    )
    result["causal_baseline"] = base
    result["causal"] = {}
    w = model.readout.weight
    with torch.no_grad():
        for i in range(n_banks):
            sl = slice(48 + 16 * i, 48 + 16 * (i + 1))
            old = w[:, sl].clone()
            w[:, sl].zero_()
            ab = score_bits(
                model,
                bits,
                batch_lanes=min(2048, args.batch),
                window=min(512, args.window),
                device=device,
                max_bits=args.causal_bits,
            )
            w[:, sl].copy_(old)
            result["causal"][BANK_NAMES[i]] = {
                "bits_per_bit": ab["bits_per_bit"],
                "delta_vs_baseline": ab["bits_per_bit"] - base["bits_per_bit"],
            }
        old_all = w[:, 48:].clone()
        w[:, 48:].zero_()
        ab = score_bits(
            model,
            bits,
            batch_lanes=min(2048, args.batch),
            window=min(512, args.window),
            device=device,
            max_bits=args.causal_bits,
        )
        w[:, 48:].copy_(old_all)
        result["causal"]["all_banks"] = {
            "bits_per_bit": ab["bits_per_bit"],
            "delta_vs_baseline": ab["bits_per_bit"] - base["bits_per_bit"],
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))

    lines = ["# Bank-by-bank analysis", ""]
    lines.append(f"Checkpoint: `{args.checkpoint}`  ")
    lines.append(f"Bits: {result['bits']:,}  ")
    lines.append(f"Byte-boundary states: {result['byte_states']:,}")
    lines.append("")
    lines.append("| Bank | Eff. rank / 16 | Spectral entropy | Activity var | Mean gate | Half-life (bits) | ACF 1B | ACF 8B | ACF 32B |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for b in result["banks"]:
        g = b["gate"]
        acf = b["autocorrelation_bytes"]
        lines.append(
            "| {name} | {er:.3f} | {se:.3f} | {av:.4f} | {mg} | {hl} | {a1} | {a8} | {a32} |".format(
                name=b["name"],
                er=b["effective_rank"],
                se=b["spectral_entropy"],
                av=b["activity_variance"],
                mg=f"{g.get('mean_gate'):.5f}" if g.get("mean_gate") is not None else "—",
                hl=f"{g.get('half_life_bits'):.1f}" if g.get("half_life_bits") is not None else "—",
                a1=f"{acf.get('1', float('nan')):.3f}",
                a8=f"{acf.get('8', float('nan')):.3f}",
                a32=f"{acf.get('32', float('nan')):.3f}",
            )
        )
    lines.append("")
    lines.append("## Causal readout ablation")
    lines.append("")
    lines.append("| Ablation | bits/bit | Δ vs baseline |")
    lines.append("| --- | ---: | ---: |")
    lines.append(f"| baseline | {base['bits_per_bit']:.4f} | — |")
    for name, v in result["causal"].items():
        lines.append(f"| {name} | {v['bits_per_bit']:.4f} | {v['delta_vs_baseline']:+.4f} |")
    lines.append("")
    lines.append("## Cross-bank CKA")
    lines.append("")
    lines.append("| | " + " | ".join(b["name"] for b in result["banks"]) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(result["banks"])) + " |")
    for i, b in enumerate(result["banks"]):
        lines.append(
            f"| {b['name']} | " + " | ".join(f"{v:.3f}" for v in result["cka"][i]) + " |"
        )
    lines.append("")
    args.md.write_text("\n".join(lines))
    print(json.dumps(result, indent=2)[:4000])
    print(f"wrote {args.out} and {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
