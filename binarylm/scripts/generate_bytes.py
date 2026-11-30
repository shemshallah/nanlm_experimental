#!/usr/bin/env python3
"""Byte-level decoding for the bit-level model.

At each byte, score all candidate byte values by running the model over their
eight bits, then either sample from a nucleus or keep a beam.  This avoids
invalid UTF-8 bytes and the worst free-running bit drift.  No greedy decoding.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from generate import decode, encode, load_model  # noqa: E402
from binarylm.model import State  # noqa: E402


def expand_state(state: State, n: int) -> State:
    return State(
        state.h.expand(-1, n, -1).clone(),
        state.banks.expand(-1, n, -1).clone(),
        state.delta.expand(n, -1).clone() if state.delta is not None else None,
        state.dfam.expand(n, -1).clone() if state.dfam is not None else None,
    )


def select_state(state: State, idx: torch.Tensor) -> State:
    return State(
        state.h[:, idx, :].clone(),
        state.banks[:, idx, :].clone(),
        state.delta[idx].clone() if state.delta is not None else None,
        state.dfam[idx].clone() if state.dfam is not None else None,
    )


@torch.no_grad()
def decode_bytes(
    model,
    prompt: str,
    nbytes: int,
    *,
    beam: int = 4,
    top_p: float = 0.9,
    temperature: float = 0.8,
    rep_penalty: float = 0.0,
    no_repeat_ngram: int = 0,
    ascii_only: bool = True,
    seed: int = 1,
    device: torch.device,
) -> str:
    torch.manual_seed(seed)
    pbits = encode(prompt)
    x = np.concatenate([[0], pbits]).astype(np.float32) * 2 - 1
    x[0] = 0.0
    state = model.init_state(1, device)
    logits, state = model(
        torch.from_numpy(x).unsqueeze(0).to(device), state
    )
    logits = logits[0, -1]

    lo, hi = (32, 127) if ascii_only else (0, 256)
    candidates = torch.arange(lo, hi, device=device, dtype=torch.long)
    n_cand = candidates.numel()
    bits = (
        (candidates[:, None] >> torch.arange(7, -1, -1, device=device)[None, :])
        & 1
    ).float()

    beams = [{"state": state, "logits": logits, "score": 0.0, "out": []}]
    sampled_out: list[int] = []
    for _ in range(nbytes):
        expanded = []
        for b in beams:
            st = expand_state(b["state"], n_cand)
            lg = b["logits"].expand(n_cand)
            score = torch.full((n_cand,), b["score"], device=device)
            recent = b["out"][-8:]
            if rep_penalty > 0 and recent:
                recent_t = torch.tensor(recent, device=device)
                hit = (candidates[:, None] == recent_t[None, :]).any(-1)
                score = score - rep_penalty * hit.float()
            if no_repeat_ngram > 1 and len(b["out"]) >= no_repeat_ngram - 1:
                out = b["out"]
                grams = {
                    tuple(out[i : i + no_repeat_ngram])
                    for i in range(len(out) - no_repeat_ngram + 1)
                }
                ctx = tuple(out[-(no_repeat_ngram - 1) :])
                cand_list = candidates.cpu().tolist()
                blocked = torch.tensor(
                    [(ctx + (c,)) in grams for c in cand_list],
                    device=device,
                    dtype=torch.bool,
                )
                score = score.masked_fill(blocked, -1e9)
            for j in range(8):
                p = torch.sigmoid(lg / max(1e-3, temperature)).clamp(1e-6, 1 - 1e-6)
                bit = bits[:, j]
                score = score + torch.where(
                    bit > 0.5, torch.log(p), torch.log1p(-p)
                )
                lg, st = model((bit * 2 - 1).unsqueeze(1), st)
                lg = lg[:, 0]
            expanded.append((score, st, lg))
        scores = torch.cat([e[0] for e in expanded], dim=0)
        last_logits = torch.cat([e[2] for e in expanded], dim=0)
        states = []
        # concatenate states along the batch dimension
        hs = torch.cat([e[1].h for e in expanded], dim=1)
        banks = torch.cat([e[1].banks for e in expanded], dim=1)
        delta = (
            torch.cat([e[1].delta for e in expanded], dim=0)
            if expanded[0][1].delta is not None
            else None
        )
        dfam = (
            torch.cat([e[1].dfam for e in expanded], dim=0)
            if expanded[0][1].dfam is not None
            else None
        )
        states = State(hs, banks, delta, dfam)

        if beam <= 1:
            probs = torch.softmax(scores, dim=0)
            order = torch.argsort(probs, descending=True)
            probs = probs[order]
            cum = torch.cumsum(probs, 0)
            keep = int((cum <= top_p).sum().item()) + 1
            keep = max(1, min(keep, probs.numel()))
            nucleus = order[:keep]
            nprobs = probs[:keep]
            pick = nucleus[int(torch.multinomial(nprobs, 1).item())]
            byte = int(candidates[pick].item())
            state = select_state(states, torch.tensor([pick], device=device))
            logits = last_logits[pick]
            sampled_out.append(byte)
            beams = [
                {
                    "state": state,
                    "logits": logits,
                    "score": 0.0,
                    "out": list(sampled_out),
                }
            ]
        else:
            k = min(beam, scores.numel())
            top = torch.topk(scores, k)
            new = []
            for rank in range(k):
                idx = int(top.indices[rank].item())
                src_beam = idx // n_cand
                cand = idx % n_cand
                byte = int(candidates[cand].item())
                st = select_state(states, torch.tensor([idx], device=device))
                new.append(
                    {
                        "state": st,
                        "logits": last_logits[idx],
                        "score": float(top.values[rank].item()),
                        "out": beams[src_beam]["out"] + [byte],
                    }
                )
            beams = new

    if beam <= 1:
        raw = bytes(sampled_out)
    else:
        # choose the highest-scoring beam, never a single greedy path
        best = max(beams, key=lambda b: b["score"])
        raw = bytes(best["out"])
    return raw.decode("ascii" if ascii_only else "utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompt", default="The ")
    ap.add_argument("--bytes", type=int, default=32)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--rep-penalty", type=float, default=0.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--ascii", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    text = decode_bytes(
        model,
        args.prompt,
        args.bytes,
        beam=args.beam,
        top_p=args.top_p,
        temperature=args.temperature,
        rep_penalty=args.rep_penalty,
        no_repeat_ngram=args.no_repeat_ngram,
        ascii_only=args.ascii,
        seed=args.seed,
        device=device,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "prompt": args.prompt,
        "bytes": args.bytes,
        "beam": args.beam,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "rep_penalty": args.rep_penalty,
        "no_repeat_ngram": args.no_repeat_ngram,
        "seed": args.seed,
        "sample": text,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
