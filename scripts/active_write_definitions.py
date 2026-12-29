#!/usr/bin/env python3
"""Actively write WordNet definitions into ActiveDefinitionMemory slots.

Supports two complementary write modes:
  * error_gated: scan WordNet corpus chunks, measure base per-byte prediction
    error, and write top-error contexts (key, next-byte) into memory slots.
  * store_lines: take complete WordNet definition lines and write all byte
    positions of each line (computed as standalone sequences) so the definition
    can be recalled exactly from memory later.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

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


def active_error_write(model, data: np.ndarray, device, seq: int, max_chunks: int,
                       top_per_chunk: int, target_strength: float, eta: float,
                       seed: int = 0, memory_attr: str = "definition_memory",
                       policy: str = "evict_unprotected"):
    rng = np.random.default_rng(int(seed))
    n = len(data)
    max_start = n - (seq + 1)
    if max_start <= 1:
        raise ValueError("corpus too short")
    starts = np.linspace(0, max_start - 1, num=min(int(max_chunks), max_start),
                         dtype=np.int64)
    rng.shuffle(starts)
    dm = getattr(model, memory_attr)
    wrote = 0
    for si, off in enumerate(starts):
        row = torch.from_numpy(
            np.frombuffer(data[int(off):int(off) + seq + 1], dtype=np.uint8).copy()
        )[None].to(device)
        bits = bytes_to_bits_torch(row)
        inp = bits[:, :-1].contiguous()
        tgt_bits = bits[:, 1:].contiguous()
        tgt_bytes = row[:, 1:].contiguous()
        with torch.no_grad():
            logits = model.forward_bits(inp, tgt_bits)
            loss = F.binary_cross_entropy_with_logits(
                logits.float(), tgt_bits, reduction="none").mean(dim=-1)[0]
            h_core = model.bit_core.encode_bits(inp)[0]
            k = min(int(top_per_chunk), int(loss.shape[0]))
            idx = torch.topk(loss, k=k).indices
            wrote += dm.write_entries(
                h_core[idx], tgt_bytes[0, idx],
                target_strength=float(target_strength), eta=float(eta),
                policy=policy)
        if (si + 1) % 20 == 0:
            print("ACTIVE_WRITE", si + 1, "/", len(starts), "wrote", wrote,
                  "used", int((dm.slot_used > 0).sum().item()), flush=True)
    return wrote


def store_lines_write(model, data: np.ndarray, device, n_lines: int,
                      min_len: int, max_len: int, target_strength: float,
                      eta: float, seed: int = 0, protect: bool = False,
                      memory_attr: str = "definition_memory",
                      policy: str = "reject",
                      existing_shas: Optional[set] = None):
    # Split into non-empty lines from the WordNet corpus.
    lines = [ln for ln in bytes(data).split(b"\n") if min_len <= len(ln) <= max_len]
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(lines))
    dm = getattr(model, memory_attr)
    wrote = 0
    stored = []
    skipped_existing = skipped_duplicate = failed = 0
    seen = set(existing_shas or ())
    for oi in order:
        if len(stored) >= int(n_lines):
            break
        line = lines[int(oi)]
        sha = __import__("hashlib").sha256(line).hexdigest()
        if sha in seen:
            skipped_existing += 1
            continue
        seen.add(sha)
        row = torch.from_numpy(np.frombuffer(line, dtype=np.uint8).copy())[None].to(device)
        if row.shape[1] < 2:
            continue
        bits = bytes_to_bits_torch(row)
        inp = bits[:, :-1].contiguous()
        tgt = row[:, 1:].contiguous()
        with torch.no_grad():
            h_core = model.bit_core.encode_bits(inp)
            if getattr(dm, "concept_capacity", 0) > 0:
                cid, w = dm.write_definition_sequence(
                    h_core, tgt, protect=bool(protect),
                    target_strength=float(target_strength), eta=float(eta),
                    policy=policy)
            else:
                cid = None
                w = dm.write_entries(h_core, tgt,
                                     target_strength=float(target_strength),
                                     eta=float(eta), protect=bool(protect),
                                     policy=policy)
        if int(w) <= 0:
            failed += 1
            # Failed writes do not count as stored and do not consume seen hash.
            seen.discard(sha)
            continue
        wrote += int(w)
        stored.append({"len": int(row.shape[1]), "concept_id": cid,
                       "sha256": sha,
                       "head": line[:80].decode("utf-8", "replace")})
    report = {"stored": stored, "skipped_existing": skipped_existing,
              "skipped_duplicate": skipped_duplicate, "failed": failed}
    return wrote, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--mode", choices=("error_gated", "store_lines", "both"),
                    default="both")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--max-chunks", type=int, default=64)
    ap.add_argument("--top-per-chunk", type=int, default=64)
    ap.add_argument("--n-lines", type=int, default=32)
    ap.add_argument("--min-len", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=220)
    ap.add_argument("--target-strength", type=float, default=4.0)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--protect-lines", action="store_true")
    ap.add_argument("--memory-attr", default="definition_memory2")
    ap.add_argument("--write-policy", choices=("reject", "evict_unprotected"), default="reject")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip definition lines already stored in memory metadata")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    device = a.device
    model, meta = load_unified_checkpoint(a.checkpoint, device=device)
    model.eval()
    if getattr(model, a.memory_attr, None) is None:
        raise RuntimeError(f"checkpoint has no {a.memory_attr} module")
    data = np.memmap(a.corpus, mode="r", dtype=np.uint8)
    report = {"checkpoint": a.checkpoint, "corpus": a.corpus, "modes": {}}
    if a.mode in ("error_gated", "both"):
        w = active_error_write(
            model, data, device, a.seq, a.max_chunks, a.top_per_chunk,
            a.target_strength, a.eta, seed=int(a.seed) + 11,
            memory_attr=a.memory_attr,
            policy=("evict_unprotected" if a.write_policy == "evict_unprotected"
                    else "reject"))
        report["modes"]["error_gated"] = {
            "wrote": int(w),
            "used": int((getattr(model, a.memory_attr).slot_used > 0).sum().item()),
            "memory_attr": a.memory_attr,
        }
    if a.mode in ("store_lines", "both"):
        existing = set()
        if a.skip_existing:
            for rep in (meta.get("defmem_active_writes") or []):
                try:
                    mode = rep.get("modes", {}).get("store_lines", {})
                    if mode.get("memory_attr", "definition_memory") == a.memory_attr:
                        existing.update(x.get("sha256") for x in mode.get("lines", [])
                                        if x.get("sha256"))
                except Exception:
                    pass
        w, wr = store_lines_write(
            model, data, device, a.n_lines, a.min_len, a.max_len,
            a.target_strength, a.eta, seed=int(a.seed) + 29,
            protect=bool(a.protect_lines), memory_attr=a.memory_attr,
            policy=a.write_policy, existing_shas=existing)
        report["modes"]["store_lines"] = {
            "wrote": int(w),
            "used": int((getattr(model, a.memory_attr).slot_used > 0).sum().item()),
            "memory_attr": a.memory_attr,
            "write_policy": a.write_policy,
            "skipped_existing": wr["skipped_existing"],
            "skipped_duplicate": wr["skipped_duplicate"],
            "failed": wr["failed"],
            "lines": wr["stored"],
        }
    meta = dict(meta or {})
    hist = list(meta.get("defmem_active_writes") or [])
    hist.append(report)
    meta["defmem_active_writes"] = hist
    meta["params"] = param_count(model)
    meta["param_breakdown"] = param_breakdown(model)
    save_unified_checkpoint(a.out, model, meta)
    dm = getattr(model, a.memory_attr)
    print("DEFMEM_WRITE_DONE", json.dumps({
        "out": a.out,
        "used": int((dm.slot_used > 0).sum().item()),
        "writes": int(dm.slot_writes.sum().item()),
        "report": report,
    }), flush=True)


if __name__ == "__main__":
    main()
