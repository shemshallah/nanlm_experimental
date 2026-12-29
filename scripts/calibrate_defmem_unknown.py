#!/usr/bin/env python3
"""Novelty/abstention calibration for definition memory unknown gates.

Known: stored WordNet definition lines + wiki training lines -> target low
unknown mass.  Novel: term-masked stored definitions + unseen WordNet lines ->
target high unknown mass.  Only unknown-related gates are optimized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (  # noqa: E402
    bytes_to_bits_torch,
    load_unified_checkpoint,
    param_breakdown,
    param_count,
    save_unified_checkpoint,
)


def stored_lines_from_meta(meta, corpus_lines, memory_attr):
    by_hash = {hashlib.sha256(ln).hexdigest(): ln for ln in corpus_lines}
    shas = set()
    for rep in (meta.get("defmem_active_writes") or []):
        try:
            mode = rep["modes"]["store_lines"]
            if mode.get("memory_attr", "definition_memory") == memory_attr:
                for x in mode["lines"]:
                    shas.add(x["sha256"])
        except Exception:
            pass
    return [by_hash[h] for h in shas if h in by_hash]


def make_masked(line: bytes, rng):
    if b":" in line:
        head, rest = line.split(b":", 1)
    else:
        head, rest = line, b""
    nonce = bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz") for _ in range(max(3, len(head))))
    return nonce + b":" + rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--wiki-train", default="")
    ap.add_argument("--memory-attr", default="definition_memory2")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=77)
    a = ap.parse_args()
    dev = a.device
    rng = random.Random(int(a.seed))
    raw = open(a.corpus, "rb").read()
    all_lines = [ln for ln in raw.split(b"\n") if 64 <= len(ln) <= 200]
    model, meta = load_unified_checkpoint(a.checkpoint, device=dev)
    model.eval()
    dm = getattr(model, a.memory_attr)
    known_stored = stored_lines_from_meta(meta, all_lines, a.memory_attr)
    rng.shuffle(known_stored)
    known_stored = known_stored[:32]
    stored_shas = {hashlib.sha256(ln).hexdigest() for ln in known_stored}
    rest = [ln for ln in all_lines if hashlib.sha256(ln).hexdigest() not in stored_shas]
    rng.shuffle(rest)
    unseen = rest[:32]
    masked = [make_masked(ln, rng) for ln in known_stored]
    known_wiki = []
    if a.wiki_train:
        wr = open(a.wiki_train, "rb").read(3_000_000)
        wl = [ln for ln in wr.split(b"\n") if 64 <= len(ln) <= 200]
        rng.shuffle(wl)
        known_wiki = wl[:32]
    known_sets = [("stored", known_stored), ("wiki", known_wiki)]
    novel_sets = [("term_masked", masked), ("unseen_wordnet", unseen)]
    for p in model.parameters():
        p.requires_grad_(False)
    opt_params = []
    for n, p in dm.named_parameters():
        if "unknown" in n and "value" not in n:
            p.requires_grad_(True)
            opt_params.append((n, p))
    print("CALIB_PARAMS", [(n, tuple(p.shape)) for n, p in opt_params], flush=True)
    if not opt_params:
        raise RuntimeError("no unknown parameters found")
    params_list = [p for _, p in opt_params]
    opt = torch.optim.Adam(params_list, lr=float(a.lr))

    def eval_line(line, target):
        arr = np.frombuffer(line, dtype=np.uint8).copy()
        t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
        bits = bytes_to_bits_torch(t)
        inp = bits[:, :-1].contiguous()
        tgt = bits[:, 1:].contiguous()
        with torch.no_grad():
            h = model.bit_core.encode_bits(inp)
            _, st = dm.read_state(h, tgt)
        u = st["unknown_mass"].float()
        if "concept_unknown_mass" in st:
            u = 0.5 * (u + st["concept_unknown_mass"].float())
        return u, (~torch.isfinite(u)).any().item()

    def stats():
        out = {}
        for name, lines in known_sets + novel_sets:
            vals = []
            for ln in lines:
                u, _ = eval_line(ln, 0.0)
                vals.append(float(u.mean().item()))
            out[name] = float(np.mean(vals))
        return out

    before = stats()
    print("UNKNOWN_STATS_BEFORE", json.dumps(before), flush=True)
    for step in range(int(a.steps)):
        known_b = [ln for _, lines in known_sets for ln in lines]
        novel_b = [ln for _, lines in novel_sets for ln in lines]
        rng.shuffle(known_b)
        rng.shuffle(novel_b)
        known_b = known_b[:8]
        novel_b = novel_b[:8]
        losses = []
        # Known low unknown.
        for ln in known_b:
            arr = np.frombuffer(ln, dtype=np.uint8).copy()
            t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
            bits = bytes_to_bits_torch(t)
            inp = bits[:, :-1].contiguous()
            tgt = bits[:, 1:].contiguous()
            with torch.no_grad():
                h = model.bit_core.encode_bits(inp)
            _, st = dm.read_state(h, tgt, detach_state=False)
            u = st["unknown_mass"].float()
            if "concept_unknown_mass" in st:
                u = 0.5 * (u + st["concept_unknown_mass"].float())
            losses.append(F.binary_cross_entropy(
                u.clamp(1e-5, 1.0 - 1e-5),
                torch.zeros_like(u), reduction="mean"))
        # Novel high unknown.
        for ln in novel_b:
            arr = np.frombuffer(ln, dtype=np.uint8).copy()
            t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
            bits = bytes_to_bits_torch(t)
            inp = bits[:, :-1].contiguous()
            tgt = bits[:, 1:].contiguous()
            with torch.no_grad():
                h = model.bit_core.encode_bits(inp)
            _, st = dm.read_state(h, tgt, detach_state=False)
            u = st["unknown_mass"].float()
            if "concept_unknown_mass" in st:
                u = 0.5 * (u + st["concept_unknown_mass"].float())
            losses.append(F.binary_cross_entropy(
                u.clamp(1e-5, 1.0 - 1e-5),
                torch.ones_like(u), reduction="mean"))
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_list, 1.0)
        opt.step()
        if step % 20 == 0 or step == int(a.steps) - 1:
            print("STEP", step, "loss", round(float(loss.item()), 4), flush=True)
    model.eval()
    after = stats()
    print("UNKNOWN_STATS_AFTER", json.dumps(after), flush=True)
    meta = dict(meta or {})
    meta["defmem_unknown_calibration"] = {
        "steps": int(a.steps), "lr": float(a.lr),
        "params": [n for n, _ in opt_params],
        "stats_before": before, "stats_after": after,
    }
    meta["params"] = param_count(model)
    meta["param_breakdown"] = param_breakdown(model)
    save_unified_checkpoint(a.out, model, meta)
    print("UNKNOWN_CALIB_DONE", json.dumps(meta["defmem_unknown_calibration"]), flush=True)


if __name__ == "__main__":
    main()
