#!/usr/bin/env python3
"""Recall, novelty, capacity, active-write, and collapse tests for the
ActiveConceptLexicon (v74 large compact concept vocabulary)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (  # noqa: E402
    ActiveConceptLexicon,
    bytes_to_bits_torch,
    load_unified_checkpoint,
)
from scripts.test_defmem_superposition import line_bpb, auroc_pairwise  # noqa: E402


@torch.no_grad()
def analyze_states(model, lines, dev, lex):
    rows = {k: [] for k in (
        "member_confidence", "concept_confidence", "concept_entropy",
        "concept_unknown_mass", "concept_collapsed_fraction",
        "top_concept_consistency")}
    for line in lines:
        arr = np.frombuffer(line, dtype=np.uint8).copy()
        t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
        bits = bytes_to_bits_torch(t)
        inp = bits[:, :-1].contiguous()
        tgt = bits[:, 1:].contiguous()
        h = model.bit_core.encode_bits(inp)
        _, st = lex.read_state(h, tgt)
        rows["member_confidence"].append(float(st["confidence"][0].float().mean()))
        rows["concept_confidence"].append(float(st["concept_confidence"][0].float().mean()))
        rows["concept_entropy"].append(float(st["concept_entropy"][0].float().mean()))
        rows["concept_unknown_mass"].append(float(st["concept_unknown_mass"][0].float().mean()))
        rows["concept_collapsed_fraction"].append(float(st["concept_collapsed"][0].float().mean()))
        top = st["top_concept"][0].cpu()
        if top.numel() > 1:
            rows["top_concept_consistency"].append(float((top[1:] == top[:-1]).float().mean()))
    out = {"n_lines": len(lines)}
    for k, v in rows.items():
        out[k] = float(np.mean(v)) if v else 0.0
    return out


@torch.no_grad()
def novelty_auroc(model, known_lines, novel_lines, dev, lex):
    def scores(lines):
        us, cs = [], []
        for line in lines:
            arr = np.frombuffer(line, dtype=np.uint8).copy()
            t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
            bits = bytes_to_bits_torch(t)
            inp = bits[:, :-1].contiguous()
            tgt = bits[:, 1:].contiguous()
            h = model.bit_core.encode_bits(inp)
            _, st = lex.read_state(h, tgt)
            us.append(float(st["unknown_mass"][0].float().mean()))
            cs.append(float(st["concept_confidence"][0].float().mean()))
        return us, cs
    ku, kc = scores(known_lines)
    nu, nc = scores(novel_lines)
    return {
        "n_known": len(known_lines), "n_novel": len(novel_lines),
        "unknown_auroc": auroc_pairwise(nu, ku),
        "known_unknown_mass": float(np.mean(ku)),
        "novel_unknown_mass": float(np.mean(nu)),
        "concept_confidence_auroc_low_novel": auroc_pairwise(
            [-x for x in nc], [-x for x in kc]),
        "known_concept_confidence": float(np.mean(kc)),
        "novel_concept_confidence": float(np.mean(nc)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--memory-attr", default="definition_lexicon")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = a.device
    raw = open(a.corpus, "rb").read()
    all_raw_lines = [ln for ln in raw.split(b"\n") if ln]
    test_lines = [ln for ln in all_raw_lines if 64 <= len(ln) <= 200]
    rng = random.Random(20270203)
    out = {}
    for ckpt in a.checkpoint:
        model, meta = load_unified_checkpoint(ckpt, device=dev)
        model.eval()
        lex = getattr(model, a.memory_attr, None)
        if lex is None:
            raise RuntimeError(f"checkpoint has no {a.memory_attr}")
        store = meta.get("defmem_lexicon_store") or {}
        stored_shas = set(store.get("stored_shas") or [])
        by_sha = {hashlib.sha256(ln).hexdigest(): ln for ln in test_lines}
        stored = [by_sha[h] for h in stored_shas if h in by_sha]
        rest = [ln for ln in test_lines if hashlib.sha256(ln).hexdigest() not in stored_shas]
        rng.shuffle(stored); rng.shuffle(rest)
        stored = stored[:32]
        unseen = rest[:32]
        rec = {
            "params": int(sum(p.numel() for p in model.parameters())),
            "lexicon": {
                "concepts_capacity": int(lex.concepts),
                "members_per_concept": int(lex.members),
                "key_dim": int(lex.key_dim),
                "top_concepts": int(lex.top_concepts),
                "top_members": int(lex.top_members),
                "concepts_used": int(lex.num_used()),
                "concepts_free": int(lex.free_concept_count()),
                "member_capacity": int(lex.concepts * lex.members),
                "member_entries_stored": int((lex.member_valid > 0).sum().item()),
                "stored_lines_meta": int(store.get("n_stored", 0)),
                "source_lines_total": int(store.get("n_lines_total", 0)),
                "unseen_lines_kept_out": int(store.get("n_unseen_kept_out", 0)),
                "gate": [float(x) for x in lex.read_gate.detach().cpu().tolist()],
                "log_temp": float(lex.log_temp.detach().cpu().item()),
                "member_log_temp": float(lex.member_log_temp.detach().cpu().item()),
                "sim_scale": float(lex.sim_scale.detach().cpu().item()),
                "sim_bias": float(lex.sim_bias.detach().cpu().item()),
                "concept_unknown_logit": float(lex.concept_unknown_logit.detach().cpu().item()),
            },
        }
        # Save read gates for selective disabling.
        gate_lex = lex.read_gate.data.clone()
        dm_fast = getattr(model, "definition_memory2", None)
        dm_slow = getattr(model, "definition_memory", None)
        gate_fast = dm_fast.read_gate.data.clone() if dm_fast is not None else None
        gate_slow = dm_slow.read_gate.data.clone() if dm_slow is not None else None
        sets = {"stored_lines": stored, "unseen_wordnet_lines": unseen}
        recall = {}
        for name, lines in sets.items():
            active = float(np.mean([line_bpb(model, ln, dev) for ln in lines]))
            lex.read_gate.data.zero_()
            lex_disabled = float(np.mean([line_bpb(model, ln, dev) for ln in lines]))
            if dm_fast is not None:
                dm_fast.read_gate.data.zero_()
            if dm_slow is not None:
                dm_slow.read_gate.data.zero_()
            all_disabled = float(np.mean([line_bpb(model, ln, dev) for ln in lines]))
            lex.read_gate.data.copy_(gate_lex)
            if dm_fast is not None:
                dm_fast.read_gate.data.copy_(gate_fast)
            if dm_slow is not None:
                dm_slow.read_gate.data.copy_(gate_slow)
            recall[name] = {
                "active": active, "lexicon_disabled": lex_disabled,
                "all_disabled": all_disabled,
                "lexicon_gain": lex_disabled - active,
                "total_gain": all_disabled - active,
            }
        rec["recall"] = recall
        rec["states"] = {name: analyze_states(model, lines, dev, lex)
                         for name, lines in sets.items()}
        rec["novelty_auroc"] = novelty_auroc(model, stored, unseen, dev, lex)
        # Active write into dynamically created free concept ids.
        free_before = int(lex.free_concept_count())
        used_before = int(lex.num_used())
        pick = unseen[:min(8, len(unseen))]
        before = float(np.mean([line_bpb(model, ln, dev) for ln in pick]))
        written = []
        for ln in pick:
            arr = np.frombuffer(ln, dtype=np.uint8).copy()
            t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
            bits = bytes_to_bits_torch(t)
            inp = bits[:, :-1].contiguous()
            tgt = torch.from_numpy(arr[1:].astype(np.int64))[None].to(dev)
            with torch.no_grad():
                h = model.bit_core.encode_bits(inp)
                cid, n = lex.write_definition_sequence(h, tgt, policy="reject")
            written.append({"cid": cid, "members": n})
        after = float(np.mean([line_bpb(model, ln, dev) for ln in pick]))
        rec["active_write_test"] = {
            "n_lines": len(pick),
            "bpb_before": before, "bpb_after": after,
            "gain": before - after,
            "concepts_used_before": used_before,
            "concepts_used_after": int(lex.num_used()),
            "concepts_free_before": free_before,
            "concepts_free_after": int(lex.free_concept_count()),
            "written": written,
        }
        out[Path(ckpt).stem] = rec
        print("LEXICON_TEST", Path(ckpt).stem, json.dumps(rec), flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # Tiny protected-write/dynamic-concept unit check.
    tiny = ActiveConceptLexicon(query_dim=16, concepts=2, members=2, key_dim=4,
                                top_concepts=2, top_members=2, chunk=2)
    th = torch.randn(1, 6, 16)
    tt = torch.randint(0, 256, (1, 6))
    c4, n4 = tiny.write_definition_sequence(th, tt)
    c5, n5 = tiny.write_definition_sequence(th, tt)
    c6, n6 = tiny.write_definition_sequence(th, tt)
    assert c4 == 0 and c5 == 1 and c6 is None and n6 == 0
    before_k = tiny.member_keys.data.clone()
    cbad, nbad = tiny.write_definition_sequence(th, tt, concept_id=0)
    assert cbad is None and nbad == 0 and torch.equal(tiny.member_keys.data, before_k)
    unit = {"ok": True, "dynamic_concepts": [c4, c5], "full_refused": c6 is None,
            "used_concept_overwrite_refused": cbad is None,
            "used": int(tiny.num_used()), "free": int(tiny.free_concept_count())}
    out["_tiny_policy_test"] = unit
    print("LEXICON_POLICY_TEST", json.dumps(unit), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))
    print("LEXICON_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
