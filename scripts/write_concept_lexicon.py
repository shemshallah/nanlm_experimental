#!/usr/bin/env python3
"""Bulk-populate the compact ActiveConceptLexicon from public WordNet text.

Encodes each definition's selected byte positions in length-sorted padded
batches through the frozen bit-first core (causal outputs at valid positions
match standalone encoding), then writes one concept per definition with a
fixed member table.  All concepts/keys are protected by construction: the
member table is frozen for later concept-path training and new active writes
only allocate free concept ids.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (  # noqa: E402
    bytes_to_bits_torch,
    load_unified_checkpoint,
    param_breakdown,
    param_count,
    save_unified_checkpoint,
)


def select_positions(line_len: int, members: int):
    T = int(line_len) - 1  # number of next-byte prediction positions
    if T <= members:
        return list(range(T))
    pos = np.round(np.linspace(0, T - 1, num=members)).astype(int).tolist()
    # Guard against any rounding duplicates.
    pos = sorted(set(int(x) for x in pos))
    if len(pos) < members:
        all_pos = set(pos)
        for x in range(T):
            if x not in all_pos:
                all_pos.add(x)
                if len(all_pos) == members:
                    break
        pos = sorted(all_pos)
    return pos[:members]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--members", type=int, default=24)
    ap.add_argument("--n-store", type=int, default=65536)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--memory-attr", default="definition_lexicon")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=7401)
    a = ap.parse_args()
    dev = a.device
    model, meta = load_unified_checkpoint(a.checkpoint, device=dev)
    model.eval()
    lex = getattr(model, a.memory_attr)
    if lex is None or not hasattr(lex, "member_keys"):
        raise RuntimeError("checkpoint has no ActiveConceptLexicon")
    if lex.members != int(a.members):
        raise ValueError(f"members mismatch {lex.members} != {a.members}")
    raw = open(a.corpus, "rb").read()
    lines = [ln for ln in raw.split(b"\n") if len(ln) >= int(a.members) + 1]
    rng = random.Random(int(a.seed))
    rng.shuffle(lines)
    n_store = min(int(a.n_store), len(lines))
    store_lines = lines[:n_store]
    unseen_lines = lines[n_store:]
    # Sort only for padding efficiency; concept ids remain deterministic.
    store_sorted = sorted(store_lines, key=len)
    records_shas = []
    records = []
    total_entries = 0
    done = 0
    t0 = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
    import time
    t0w = time.time()
    for start in range(0, n_store, int(a.batch_size)):
        batch = store_sorted[start:start + int(a.batch_size)]
        B = len(batch)
        M = max(len(ln) for ln in batch)
        arr = np.zeros((B, M), dtype=np.uint8)
        for i, ln in enumerate(batch):
            arr[i, :len(ln)] = np.frombuffer(ln, dtype=np.uint8)
        rows = torch.from_numpy(arr.astype(np.int64)).to(dev)
        bits = bytes_to_bits_torch(rows)
        inp = bits[:, :-1].contiguous()
        with torch.no_grad():
            h = model.bit_core.encode_bits(inp)
        key_list, target_list = [], []
        for i, ln in enumerate(batch):
            pos = select_positions(len(ln), int(a.members))
            pos_t = torch.tensor(pos, device=dev, dtype=torch.long)
            key_list.append(lex.encode_keys(h[i, pos_t]))
            tgt = np.asarray([ln[p + 1] for p in pos], dtype=np.int64)
            target_list.append(torch.from_numpy(tgt).to(dev))
        keys = torch.stack(key_list, dim=0)
        targets = torch.stack(target_list, dim=0)
        ids = list(range(done, done + B))
        wrote, _ = lex.write_concepts_batch(keys, targets, concept_ids=ids)
        if wrote != B:
            raise RuntimeError("partial batch write")
        for ln in batch:
            sh = hashlib.sha256(ln).hexdigest()
            records_shas.append(sh)
            records.append({"sha256": sh, "len": len(ln), "head": ln[:60].decode("utf-8", "replace")})
        total_entries += B * int(a.members)
        done += B
        if done % 4096 == 0 or done == n_store:
            print("LEXICON_WRITE", done, "/", n_store, "used", lex.num_used(),
                  "free", lex.free_concept_count(), "sec", round(time.time() - t0w, 1),
                  flush=True)
    meta = dict(meta or {})
    meta["defmem_lexicon_store"] = {
        "source": a.corpus,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "seed": int(a.seed),
        "n_lines_total": len(lines),
        "n_stored": int(n_store),
        "n_unseen_kept_out": len(unseen_lines),
        "members_per_concept": int(a.members),
        "member_entries_written": int(total_entries),
        "concept_capacity": int(lex.concepts),
        "concept_used": int(lex.num_used()),
        "concept_free": int(lex.free_concept_count()),
        "slot_strength": 4.0,
        "selection": "uniform positions over next-byte prediction context; lines sorted by length only for padded encoding",
        "stored_shas": records_shas,
        "sample_lines": records[:32],
        "elapsed_sec": round(time.time() - t0w, 1),
    }
    meta["params"] = param_count(model)
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    save_unified_checkpoint(a.out, model, meta)
    print("LEXICON_STORE_DONE", json.dumps({
        "out": a.out,
        "stored": int(n_store),
        "unseen": len(unseen_lines),
        "entries": int(total_entries),
        "used": int(lex.num_used()),
        "free": int(lex.free_concept_count()),
        "capacity": int(lex.concepts),
        "members": int(lex.members),
        "params": int(param_count(model)),
    }), flush=True)


if __name__ == "__main__":
    main()
