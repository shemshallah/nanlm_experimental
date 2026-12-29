#!/usr/bin/env python3
"""Test stored-definition recall, unseen WordNet generalization, active write,
and semantic-superposition / collapse diagnostics for ActiveDefinitionMemory."""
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
    bytes_to_bits_torch,
    load_unified_checkpoint,
)


def auroc_pairwise(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    cmp = pos[:, None] - neg[None, :]
    return float(((cmp > 0).sum() + 0.5 * (cmp == 0).sum())
                 / (len(pos) * len(neg)))


@torch.no_grad()
def line_bpb(model, line: bytes, dev):
    arr = np.frombuffer(line, dtype=np.uint8).copy()
    t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
    bits = bytes_to_bits_torch(t)
    inp = bits[:, :-1].contiguous()
    tgt = bits[:, 1:].contiguous()
    logits = model.forward_bits(inp, tgt).float()
    bce = F.binary_cross_entropy_with_logits(
        logits, tgt, reduction="none").sum(-1)[0] / math.log(2.0)
    return float((8.0 + bce.sum().item()) / len(line))


@torch.no_grad()
def analyze_states(model, lines, dev, dm):
    confs, ents, unks, cols, early, late, tops = [], [], [], [], [], [], []
    cconfs, cents, cunks, ccols, ctops = [], [], [], [], []
    has_concept = False
    for line in lines:
        arr = np.frombuffer(line, dtype=np.uint8).copy()
        t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
        bits = bytes_to_bits_torch(t)
        inp = bits[:, :-1].contiguous()
        tgt = bits[:, 1:].contiguous()
        h = model.bit_core.encode_bits(inp)
        _, st = dm.read_state(h, tgt)
        conf = st["confidence"][0].float().cpu()
        ent = st["entropy"][0].float().cpu()
        unk = st["unknown_mass"][0].float().cpu()
        col = st["collapsed"][0].float().cpu()
        top = st["top_slot"][0].cpu()
        L = int(conf.shape[0])
        if "concept_confidence" in st:
            has_concept = True
            cconfs.append(float(st["concept_confidence"][0].float().mean()))
            cents.append(float(st["concept_entropy"][0].float().mean()))
            cunks.append(float(st["concept_unknown_mass"][0].float().mean()))
            ccols.append(float(st["concept_collapsed"][0].float().mean()))
            ctop = st["top_concept"][0].cpu()
            if L > 1:
                ctops.append(float((ctop[1:] == ctop[:-1]).float().mean()))
        if L <= 0:
            continue
        q = max(1, L // 4)
        confs.append(float(conf.mean()))
        ents.append(float(ent.mean()))
        unks.append(float(unk.mean()))
        cols.append(float(col.mean()))
        early.append(float(conf[:q].mean()))
        late.append(float(conf[-q:].mean()))
        if L > 1:
            tops.append(float((top[1:] == top[:-1]).float().mean()))
    out = {
        "n_lines": len(confs),
        "mean_confidence": float(np.mean(confs)),
        "mean_entropy": float(np.mean(ents)),
        "mean_unknown_mass": float(np.mean(unks)),
        "collapsed_fraction": float(np.mean(cols)),
        "early_confidence": float(np.mean(early)),
        "late_confidence": float(np.mean(late)),
        "top_slot_consistency": float(np.mean(tops)) if tops else 0.0,
    }
    if has_concept:
        out.update({
            "concept_confidence": float(np.mean(cconfs)),
            "concept_entropy": float(np.mean(cents)),
            "concept_unknown_mass": float(np.mean(cunks)),
            "concept_collapsed_fraction": float(np.mean(ccols)),
            "top_concept_consistency": float(np.mean(ctops)) if ctops else 0.0,
        })
    return out


@torch.no_grad()
def novelty_auroc(model, known_lines, novel_lines, dev, dm):
    def scores(lines):
        us, cs = [], []
        for line in lines:
            arr = np.frombuffer(line, dtype=np.uint8).copy()
            t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
            bits = bytes_to_bits_torch(t)
            inp = bits[:, :-1].contiguous()
            tgt = bits[:, 1:].contiguous()
            h = model.bit_core.encode_bits(inp)
            _, st = dm.read_state(h, tgt)
            us.append(float(st["unknown_mass"][0].float().mean().item()))
            if "concept_unknown_mass" in st:
                cs.append(float(st["concept_unknown_mass"][0].float().mean().item()))
        return us, cs
    ku, kc = scores(known_lines)
    nu, nc = scores(novel_lines)
    out = {
        "n_known": len(known_lines), "n_novel": len(novel_lines),
        "unknown_mass_auroc": auroc_pairwise(nu, ku),
        "known_unknown_mass": float(np.mean(ku)),
        "novel_unknown_mass": float(np.mean(nu)),
    }
    if kc and nc:
        out["concept_unknown_auroc"] = auroc_pairwise(nc, kc)
        out["known_concept_unknown_mass"] = float(np.mean(kc))
        out["novel_concept_unknown_mass"] = float(np.mean(nc))
    return out


def find_stored_lines(meta, corpus_lines, memory_attr="definition_memory"):
    by_hash = {hashlib.sha256(ln).hexdigest(): ln for ln in corpus_lines}
    shas = []
    all_shas = []
    for rep in (meta.get("defmem_active_writes") or []):
        try:
            mode = rep["modes"]["store_lines"]
            attr = mode.get("memory_attr", "definition_memory")
            for x in mode["lines"]:
                if x["sha256"] not in all_shas:
                    all_shas.append(x["sha256"])
                if attr == memory_attr and x["sha256"] not in shas:
                    shas.append(x["sha256"])
        except Exception:
            pass
    if not shas:
        shas = all_shas
    return [by_hash[h] for h in shas if h in by_hash], set(shas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--prose-blocks", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--memory-attr", default="definition_memory2")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = a.device
    raw = open(a.corpus, "rb").read()
    all_lines = [ln for ln in raw.split(b"\n") if 64 <= len(ln) <= 200]
    prose_lines = []
    if a.prose_blocks and Path(a.prose_blocks).exists():
        z = np.load(a.prose_blocks)
        prose = np.asarray(z["bytes"], dtype=np.uint8).tobytes()
        prose_lines = [ln for ln in prose.split(b"\n") if 48 <= len(ln) <= 180][:64]
    rng = random.Random(20270101)
    out = {}
    for ckpt in a.checkpoint:
        model, meta = load_unified_checkpoint(ckpt, device=dev)
        model.eval()
        dm = getattr(model, a.memory_attr, None) or model.definition_memory
        dm_slow = getattr(model, "definition_memory", None)
        stored, stored_shas = find_stored_lines(meta, all_lines, a.memory_attr)
        if not stored:
            rng2 = random.Random(7)
            stored = rng2.sample(all_lines, min(32, len(all_lines)))
        rest = [ln for ln in all_lines
                if hashlib.sha256(ln).hexdigest() not in stored_shas]
        rr = random.Random(123)
        if len(stored) > 32:
            stored = rr.sample(stored, 32)
        unseen = rr.sample(rest, min(len(stored), len(rest)))
        rec = {
            "params": int(sum(p.numel() for p in model.parameters())),
            "active_memory": a.memory_attr if dm is not None else "none",
            "slots": int(dm.slots),
            "used_slots": int((dm.slot_used > 0).sum().item()),
            "protected_slots": int((dm.slot_protected > 0).sum().item()),
            "gate": [float(x) for x in dm.read_gate.detach().cpu().tolist()],
            "superpos_gates": [float(x) for x in dm.superpos_gates.detach().cpu().tolist()],
            "unknown_mix": float(dm.unknown_mix.detach().cpu().item()),
            "stored_lines_total": len(stored_shas),
        }
        if getattr(dm, "concept_capacity", 0) > 0:
            rec["concept_capacity"] = int(dm.concept_capacity)
            rec["concepts_used"] = int((dm.concept_used > 0).sum().item())
            rec["concept_gate"] = [float(x) for x in dm.concept_gate.detach().cpu().tolist()]
            rec["novelty_scales"] = {
                k: float(getattr(dm, k).detach().cpu().item())
                for k in ("novelty_conf_scale", "novelty_sim_scale",
                          "novelty_entropy_scale", "novelty_margin_scale",
                          "novelty_rawsim_scale", "novelty_concept_scale")
                if hasattr(dm, k)
            }
            rec["novelty_calibration_v2"] = meta.get("defmem_unknown_calibration_v2")
            rec["write_policy_audit"] = {
                "unprotected_slots": int(((dm.slot_used > 0)
                                          & (dm.slot_protected <= 0)).sum().item()),
                "free_slots": int((dm.slot_used <= 0).sum().item()),
                "protected_slots": int((dm.slot_protected > 0).sum().item()),
            }
        # recall evaluation
        gate_save = dm.read_gate.data.clone()
        slow_gate_save = dm_slow.read_gate.data.clone() if (dm_slow is not None and dm_slow is not dm) else None
        sets = {"stored_lines": stored, "unseen_wordnet_lines": unseen}
        if prose_lines:
            sets["prose_lines"] = prose_lines[:min(32, len(prose_lines))]
        recall = {}
        for name, lines in sets.items():
            active = float(np.mean([line_bpb(model, ln, dev) for ln in lines]))
            dm.read_gate.data.zero_()
            fast_off = float(np.mean([line_bpb(model, ln, dev) for ln in lines]))
            if slow_gate_save is not None:
                dm_slow.read_gate.data.zero_()
            all_off = float(np.mean([line_bpb(model, ln, dev) for ln in lines]))
            dm.read_gate.data.copy_(gate_save)
            if slow_gate_save is not None:
                dm_slow.read_gate.data.copy_(slow_gate_save)
            recall[name] = {"active": active, "fast_disabled": fast_off,
                            "all_disabled": all_off,
                            "fast_gain": fast_off - active,
                            "total_gain": all_off - active}
        rec["recall"] = recall
        # superposition / collapse diagnostics
        states = {}
        for name, lines in sets.items():
            states[name] = analyze_states(model, lines, dev, dm)
        rec["states"] = states
        rec["novelty_auroc"] = novelty_auroc(
            model, stored[:min(32, len(stored))],
            unseen[:min(32, len(unseen))], dev, dm)
        # active write test on a few unseen lines
        free = int(dm.slots - (dm.slot_used > 0).sum().item())
        pick = []
        total = 0
        for ln in unseen:
            e = len(ln) - 1
            if total + e <= free:
                pick.append(ln)
                total += e
            if len(pick) >= 8:
                break
        if pick and int((dm.slot_used > 0).sum().item()) > 0:
            cu_before = (int((dm.concept_used > 0).sum().item())
                         if getattr(dm, "concept_capacity", 0) > 0 else 0)
            before = float(np.mean([line_bpb(model, ln, dev) for ln in pick]))
            for ln in pick:
                arr = np.frombuffer(ln, dtype=np.uint8).copy()
                t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
                bits = bytes_to_bits_torch(t)
                inp = bits[:, :-1].contiguous()
                tgt = torch.from_numpy(arr[1:].astype(np.int64))[None].to(dev)
                h = model.bit_core.encode_bits(inp)
                if getattr(dm, "concept_capacity", 0) > 0:
                    dm.write_definition_sequence(
                        h, tgt, protect=True, target_strength=4.0, eta=1.0,
                        policy="reject")
                else:
                    dm.write_entries(h, tgt, target_strength=4.0, eta=1.0,
                                     protect=True, policy="reject")
            after = float(np.mean([line_bpb(model, ln, dev) for ln in pick]))
            cu_after = (int((dm.concept_used > 0).sum().item())
                        if getattr(dm, "concept_capacity", 0) > 0 else 0)
            rec["active_write_test"] = {
                "n_lines": len(pick), "entries": total,
                "bpb_before": before, "bpb_after": after,
                "gain": before - after,
                "used_slots_after": int((dm.slot_used > 0).sum().item()),
                "concepts_used_before": cu_before,
                "concepts_used_after": cu_after,
                "protected_slots_after": int((dm.slot_protected > 0).sum().item()),
            }
        out[Path(ckpt).stem] = rec
        print("DEFMEM_TEST", Path(ckpt).stem, json.dumps(rec), flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))
    print("DEFMEM_TEST_DONE", flush=True)


if __name__ == "__main__":
    main()
