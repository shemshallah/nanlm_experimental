#!/usr/bin/env python3
"""Widen the recurrent state of a binary checkpoint.

The GRU is doubled by duplicating its units into a second independent block.
Old units keep their exact dynamics (cross-couplings to the new block are
zero), the bank input ignores the new units, and the readout weights for the
new units are zero.  The widened model therefore reproduces the original
logits exactly at initialization, while the new units have non-zero
activations and can acquire readout weights during training.

Only the GRU width is expanded here; bank width and bank count must match the
source checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from binarylm.model import BinaryLM


def expand_hidden(
    state: dict, old_h: int, new_h: int, noise_std: float = 0.0
) -> dict:
    if new_h <= old_h or new_h % old_h != 0:
        raise ValueError("new hidden width must be a larger multiple of the old width")
    k = new_h // old_h
    sd = dict(state)
    wih = torch.zeros(3 * new_h, 1)
    whh = torch.zeros(3 * new_h, new_h)
    bih = torch.zeros(3 * new_h)
    bhh = torch.zeros(3 * new_h)

    for c in range(k):
        for oj in range(old_h):
            j = c * old_h + oj
            for gate in range(3):
                row = gate * new_h + j
                old_row = gate * old_h + oj
                wih[row] = state["gru.weight_ih_l0"][old_row]
                bih[row] = state["gru.bias_ih_l0"][old_row]
                bhh[row] = state["gru.bias_hh_l0"][old_row]
                whh[row, c * old_h : (c + 1) * old_h] = state[
                    "gru.weight_hh_l0"
                ][old_row]

    if noise_std > 0 and k > 1:
        gen = torch.Generator().manual_seed(1234)
        for c in range(1, k):
            for gate in range(3):
                r0 = gate * new_h + c * old_h
                r1 = r0 + old_h
                wih[r0:r1] += noise_std * torch.randn(old_h, 1, generator=gen)
                bih[r0:r1] += noise_std * torch.randn(old_h, generator=gen)
                bhh[r0:r1] += noise_std * torch.randn(old_h, generator=gen)
                whh[r0:r1, c * old_h : (c + 1) * old_h] += noise_std * torch.randn(
                    old_h, old_h, generator=gen
                )

    sd["gru.weight_ih_l0"] = wih
    sd["gru.weight_hh_l0"] = whh
    sd["gru.bias_ih_l0"] = bih
    sd["gru.bias_hh_l0"] = bhh

    # The first bank reads the first GRU copy and ignores the rest at init.
    for name in ("banks.0.write.weight", "banks.0.gate.weight"):
        old = state[name]
        new = torch.zeros(old.shape[0], new_h)
        new[:, :old_h] = old
        sd[name] = new

    # Readout is [GRU, bank0, bank1, ...].  Only the first GRU copy contributes
    # at init; the bank block is shifted and new GRU dimensions stay zero.
    old_w = state["readout.weight"]
    n_banks = max(int(k.split(".")[1]) for k in state if k.startswith("banks.")) + 1
    bank_dim = state["banks.0.write.weight"].shape[0]
    new_w = torch.zeros(1, new_h + n_banks * bank_dim)
    new_w[0, :old_h] = old_w[0, :old_h]
    new_w[0, new_h : new_h + n_banks * bank_dim] = old_w[0, old_h:]
    sd["readout.weight"] = new_w
    return sd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--bank-dim", type=int, default=None)
    ap.add_argument("--n-banks", type=int, default=None)
    ap.add_argument("--noise-std", type=float, default=0.0)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ck["model"]
    old_h = int(state["gru.weight_hh_l0"].shape[1])
    old_d = int(state["banks.0.write.weight"].shape[0])
    old_n = max(int(k.split(".")[1]) for k in state if k.startswith("banks.")) + 1
    if args.bank_dim is not None and args.bank_dim != old_d:
        raise SystemExit("bank width expansion is not implemented")
    if args.n_banks is not None and args.n_banks != old_n:
        raise SystemExit("bank-count expansion is not implemented")
    if args.hidden <= old_h:
        raise SystemExit("--hidden must be larger than the source width")

    new_state = expand_hidden(state, old_h, args.hidden, args.noise_std)
    out = dict(ck)
    out["model"] = new_state
    cfg = dict(ck.get("config", {}))
    cfg.update({"hidden": args.hidden, "bank_dim": old_d, "n_banks": old_n})
    out["config"] = cfg
    for key in ("optimizer", "state", "prev"):
        out.pop(key, None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)

    old_model = BinaryLM.from_state_dict(
        state,
        seed=ck.get("config", {}).get("seed", 1234),
        shared_config=ck.get("shared_config"),
        delta_config=ck.get("delta_config"),
    ).eval()
    new_model = BinaryLM.from_state_dict(
        new_state,
        seed=ck.get("config", {}).get("seed", 1234),
        shared_config=ck.get("shared_config"),
        delta_config=ck.get("delta_config"),
    ).eval()
    x = (torch.randint(0, 2, (2, 64)).float() * 2 - 1)
    with torch.no_grad():
        old_logits, _ = old_model(x)
        new_logits, _ = new_model(x)
    diff = float((old_logits - new_logits).abs().max())
    print(
        f"widened {old_h} -> {args.hidden}; state "
        f"{old_h + old_n * old_d} -> {args.hidden + old_n * old_d}; "
        f"params {sum(p.numel() for p in old_model.parameters())} -> "
        f"{sum(p.numel() for p in new_model.parameters())}; max logit diff {diff:.3e}"
    )
    if diff > 1e-5:
        raise SystemExit("widened model does not reproduce the source logits")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
