#!/usr/bin/env python3
"""Position-aware contrastive novelty/abstention calibration for defmem.

Known controls: stored fast-bank WordNet definitions + train-only wiki lines.
Novel controls:
  * unseen WordNet definitions
  * term-masked stored definitions, labelled novel only on positions that
    predict the masked term/colon (suffix positions ignored to avoid labels
    contradictory with the identical stored suffix)
  * hard same-head novel-definition lines, labelled novel only on the unseen
    suffix positions
  * hard shared-prefix unseen WordNet definitions when available

Up to 6 trainable scalar novelty features plus unknown projection (and the
concept unknown gate) are optimized with position-weighted BCE.  Separate
calibration/eval splits are used and line-level AUROC / false-abstain rates
are reported before/after.
"""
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
                for x in mode.get("lines", []):
                    shas.add(x["sha256"])
        except Exception:
            pass
    return [by_hash[h] for h in shas if h in by_hash], shas


def split_head(line: bytes):
    if b":" in line:
        head, rest = line.split(b":", 1)
    else:
        head, rest = line, b""
    return head, rest


def make_masked(line: bytes, rng):
    head, rest = split_head(line)
    nonce = bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz")
                  for _ in range(max(3, len(head))))
    return nonce + b":" + rest, len(head)


def mask_weights_masked(line: bytes, orig_head_len: int):
    L = max(0, len(line) - 1)
    w = np.zeros((L,), dtype=np.float32)
    m = min(L, int(orig_head_len))
    if m > 0:
        w[:m] = 1.0
    return w


def mask_weights_suffix(line: bytes, head_len: int):
    L = max(0, len(line) - 1)
    w = np.zeros((L,), dtype=np.float32)
    start = min(L, int(head_len))
    if start < L:
        w[start:] = 1.0
    return w


def all_ones(line: bytes):
    return np.ones((max(0, len(line) - 1),), dtype=np.float32)


def make_hard_same_term(stored_line: bytes, unseen_line: bytes):
    head, _ = split_head(stored_line)
    _, unseen_rest = split_head(unseen_line)
    if not unseen_rest:
        return None
    new_line = head + b":" + unseen_rest
    head_len = len(head)
    return new_line, mask_weights_suffix(new_line, head_len)


def build_hard_prefix(unseen_lines, stored_lines, n):
    prefixes = set()
    for ln in stored_lines:
        h, _ = split_head(ln)
        if len(h) >= 4:
            prefixes.add(h[:4].lower())
    cand = [ln for ln in unseen_lines
            if split_head(ln)[0][:4].lower() in prefixes]
    if len(cand) < n:
        prefixes2 = {split_head(ln)[0][:2].lower() for ln in stored_lines
                     if len(split_head(ln)[0]) >= 2}
        seen = {hashlib.sha256(x).digest() for x in cand}
        for ln in unseen_lines:
            hsh = hashlib.sha256(ln).digest()
            if hsh not in seen and split_head(ln)[0][:2].lower() in prefixes2:
                cand.append(ln); seen.add(hsh)
            if len(cand) >= max(n * 2, n):
                break
    return cand


def auroc_pairwise(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    cmp = pos[:, None] - neg[None, :]
    return float(((cmp > 0).sum() + 0.5 * (cmp == 0).sum())
                 / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--wiki-train", default="")
    ap.add_argument("--memory-attr", default="definition_memory2")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--max-lines", type=int, default=64)
    ap.add_argument("--batch-per-group", type=int, default=4)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--novel-target", type=float, default=0.8)
    ap.add_argument("--include-concept", dest="include_concept",
                    action="store_true", default=False)
    ap.add_argument("--no-include-concept", dest="include_concept",
                    action="store_false")
    a = ap.parse_args()
    dev = a.device
    rng = random.Random(int(a.seed))
    raw = open(a.corpus, "rb").read()
    all_lines = [ln for ln in raw.split(b"\n") if 64 <= len(ln) <= 200]
    model, meta = load_unified_checkpoint(a.checkpoint, device=dev)
    model.eval()
    dm = getattr(model, a.memory_attr)
    stored_all, stored_shas = stored_lines_from_meta(meta, all_lines, a.memory_attr)
    rng.shuffle(stored_all)
    known_stored = stored_all[:int(a.max_lines)]
    if not known_stored:
        known_stored = rng.sample(all_lines, min(int(a.max_lines), len(all_lines)))
    rest = [ln for ln in all_lines if hashlib.sha256(ln).hexdigest() not in stored_shas]
    rng.shuffle(rest)
    unseen_all = rest[:int(a.max_lines)]
    known_wiki = []
    if a.wiki_train:
        wr = open(a.wiki_train, "rb").read(4_000_000)
        wl = [ln for ln in wr.split(b"\n") if 64 <= len(ln) <= 200]
        rng.shuffle(wl)
        known_wiki = wl[:int(a.max_lines)]

    half = max(1, int(a.max_lines) // 2)
    stored_train, stored_eval = known_stored[:half], known_stored[half:]
    wiki_train, wiki_eval = known_wiki[:half], known_wiki[half:]
    unseen_train, unseen_eval = unseen_all[:half], unseen_all[half:]
    if not unseen_train:
        unseen_train = rest[:half]
    if not unseen_eval:
        unseen_eval = rest[:half]

    def masked_set(lines):
        out = []
        for ln in lines:
            m, hl = make_masked(ln, rng)
            out.append((m, mask_weights_masked(m, hl)))
        return out

    def hard_same_term_set(stored_lines, unseen_lines):
        out = []
        for i, sl in enumerate(stored_lines):
            if not unseen_lines:
                break
            ul = unseen_lines[i % len(unseen_lines)]
            x = make_hard_same_term(sl, ul)
            if x is not None:
                out.append(x)
        return out

    rest_after = rest[int(a.max_lines):]
    hard_pool_train = rest_after[:max(1, half)]
    hard_pool_eval = rest_after[max(1, half):max(2, 2 * half)]
    if not hard_pool_train:
        hard_pool_train = rest[:half]
    if not hard_pool_eval:
        hard_pool_eval = rest_after or rest[:half]
    hard_prefix_train = [(ln, all_ones(ln)) for ln in
                         build_hard_prefix(hard_pool_train, stored_train,
                                           min(half, int(a.batch_per_group) * 8))]
    hard_prefix_eval = [(ln, all_ones(ln)) for ln in
                        build_hard_prefix(hard_pool_eval, stored_eval,
                                          min(half, int(a.batch_per_group) * 8))]

    train_items, eval_items = [], []
    def add(items, line, weights, target, group, split):
        item = {"line": line, "weights": np.asarray(weights, dtype=np.float32),
                "target": float(target), "group": group, "split": split}
        items.append(item)
    for ln in stored_train:
        add(train_items, ln, all_ones(ln), 0.0, "stored", "train")
    for ln in wiki_train:
        add(train_items, ln, all_ones(ln), 0.0, "wiki", "train")
    for ln in unseen_train:
        add(train_items, ln, all_ones(ln), a.novel_target, "unseen_wordnet", "train")
    for ln, w in masked_set(stored_train):
        add(train_items, ln, w, a.novel_target, "term_masked", "train")
    for ln, w in hard_same_term_set(stored_train, unseen_train):
        add(train_items, ln, w, a.novel_target, "hard_same_term", "train")
    for ln, w in hard_prefix_train:
        add(train_items, ln, w, a.novel_target, "hard_shared_prefix", "train")
    for ln in stored_eval:
        add(eval_items, ln, all_ones(ln), 0.0, "stored", "eval")
    for ln in wiki_eval:
        add(eval_items, ln, all_ones(ln), 0.0, "wiki", "eval")
    for ln in unseen_eval:
        add(eval_items, ln, all_ones(ln), a.novel_target, "unseen_wordnet", "eval")
    for ln, w in masked_set(stored_eval):
        add(eval_items, ln, w, a.novel_target, "term_masked", "eval")
    for ln, w in hard_same_term_set(stored_eval, unseen_eval):
        add(eval_items, ln, w, a.novel_target, "hard_same_term", "eval")
    for ln, w in hard_prefix_eval:
        add(eval_items, ln, w, a.novel_target, "hard_shared_prefix", "eval")

    # Precompute frozen base encodings once.
    for it in train_items + eval_items:
        line = it["line"]
        arr = np.frombuffer(line, dtype=np.uint8).copy()
        t = torch.from_numpy(arr.astype(np.int64))[None].to(dev)
        bits = bytes_to_bits_torch(t)
        inp = bits[:, :-1].contiguous()
        it["tgt"] = bits[:, 1:].contiguous()
        it["wdev"] = torch.from_numpy(it["weights"]).to(dev)
        with torch.no_grad():
            it["h"] = model.bit_core.encode_bits(inp)
        L = min(it["tgt"].shape[1], it["wdev"].shape[0])
        it["tgt"] = it["tgt"][:, :L].contiguous()
        it["wdev"] = it["wdev"][:L].contiguous()
        it["h"] = it["h"][:, :L].contiguous()

    for p in model.parameters():
        p.requires_grad_(False)
    opt_params = []
    for n, p in dm.named_parameters():
        if ("unknown_proj" in n or n.startswith("concept_unknown")
                or n.startswith("novelty_")):
            if n.startswith("concept_unknown") and not a.include_concept:
                continue
            p.requires_grad_(True)
            opt_params.append((n, p))
    print("CALIB_PARAMS", [(n, tuple(p.shape)) for n, p in opt_params], flush=True)
    if not opt_params:
        raise RuntimeError("no novelty/unknown parameters found")
    params_list = [p for _, p in opt_params]
    opt = torch.optim.Adam(params_list, lr=float(a.lr))

    def get_unknown(it, detach_state=False):
        _, st = dm.read_state(it["h"], it["tgt"], detach_state=detach_state)
        return st

    @torch.no_grad()
    def metrics(items):
        scale = max(float(dm.unknown_mix.detach().clamp(0.0, 1.0).item()), 1e-8)
        groups = {}
        concept_groups = {}
        for it in items:
            st = get_unknown(it, detach_state=True)
            u = st["unknown_mass"][0].float()
            w = it["wdev"]
            zw = w.sum().clamp_min(1e-9)
            p = (u / scale).clamp(0.0, 1.0)
            line_score = float(((p * w).sum() / zw).item())
            fa = float((((p >= 0.5).float() * w).sum() / zw).item())
            groups.setdefault(it["group"], []).append((line_score, fa,
                                                       it["target"]))
            if "concept_unknown_mass" in st:
                cp = st["concept_unknown_mass"][0].float()
                cs = float(((cp * w).sum() / zw).item())
                cfa = float((((cp >= 0.5).float() * w).sum() / zw).item())
                concept_groups.setdefault(it["group"], []).append((cs, cfa))
        out = {"scale": scale, "groups": {}, "auroc": {},
               "false_abstain_known": {}, "novel_detect_rate": {},
               "detect_at_known_fpr5": {},
               "concept_groups": {}, "concept_auroc": {},
               "concept_false_abstain_known": {},
               "concept_novel_detect_rate": {},
               "concept_detect_at_known_fpr5": {}}
        known_scores, concept_known = [], []
        for g, rows in groups.items():
            sc = [x[0] for x in rows]
            fa = [x[1] for x in rows]
            target = rows[0][2]
            out["groups"][g] = {
                "n": len(rows), "mean_p": float(np.mean(sc)),
                "mean_pos_false_abstain": float(np.mean(fa)),
                "target": float(target),
            }
            if target <= 0.0:
                known_scores.extend(sc)
            if g in concept_groups:
                csc = [x[0] for x in concept_groups[g]]
                cfa = [x[1] for x in concept_groups[g]]
                out["concept_groups"][g] = {
                    "n": len(rows), "mean_p": float(np.mean(csc)),
                    "mean_pos_false_abstain": float(np.mean(cfa)),
                }
                if target <= 0.0:
                    concept_known.extend(csc)
        for g, rows in groups.items():
            target = rows[0][2]
            if target > 0.0:
                novel_scores = [x[0] for x in rows]
                out["auroc"][g] = auroc_pairwise(novel_scores, known_scores)
                out["novel_detect_rate"][g] = float(np.mean(
                    [x[1] for x in rows]))
                if g in concept_groups:
                    cnovel = [x[0] for x in concept_groups[g]]
                    out["concept_auroc"][g] = auroc_pairwise(cnovel, concept_known)
                    out["concept_novel_detect_rate"][g] = float(np.mean(
                        [x[1] for x in concept_groups[g]]))
            else:
                out["false_abstain_known"][g] = float(np.mean(
                    [x[1] for x in rows]))
                if g in concept_groups:
                    out["concept_false_abstain_known"][g] = float(np.mean(
                        [x[1] for x in concept_groups[g]]))
        for g, rows in groups.items():
            target = rows[0][2]
            if target > 0.0 and known_scores:
                thr = float(np.quantile(known_scores, 0.95))
                novel_scores = [x[0] for x in rows]
                out["detect_at_known_fpr5"][g] = float(np.mean(
                    [x >= thr for x in novel_scores]))
                if g in concept_groups and concept_known:
                    cthr = float(np.quantile(concept_known, 0.95))
                    cnovel = [x[0] for x in concept_groups[g]]
                    out["concept_detect_at_known_fpr5"][g] = float(np.mean(
                        [x >= cthr for x in cnovel]))
        # Known false-abstain aggregated across known groups (pooled line means).
        known_fa = [r["mean_pos_false_abstain"]
                    for g, r in out["groups"].items() if r["target"] <= 0.0]
        out["known_false_abstain_mean"] = float(np.mean(known_fa)) if known_fa else None
        cknown_fa = [r["mean_pos_false_abstain"]
                     for g, r in out["concept_groups"].items()
                     if out["groups"].get(g, {}).get("target", 1.0) <= 0.0]
        out["concept_known_false_abstain_mean"] = (
            float(np.mean(cknown_fa)) if cknown_fa else None)
        return out

    before = metrics(eval_items)
    print("UNKNOWN_STATS_BEFORE", json.dumps(before), flush=True)
    # Group-balanced sampling pools.
    by_group = {}
    for it in train_items:
        by_group.setdefault(it["group"], []).append(it)
    group_names = [g for g in by_group if by_group[g]]
    concept_on = (getattr(dm, "concept_capacity", 0) > 0 and a.include_concept)
    for step in range(int(a.steps)):
        batch = []
        for g in group_names:
            pool = by_group[g]
            k = min(int(a.batch_per_group), len(pool))
            batch.extend(rng.sample(pool, k))
        group_losses = {}
        for it in batch:
            st = get_unknown(it, detach_state=False)
            w = it["wdev"]
            zw = w.sum().clamp_min(1e-9)
            scale = float(dm.unknown_mix.detach().clamp(0.0, 1.0).item())
            scale = max(scale, 1e-8)
            u = st["unknown_mass"][0].float()
            p = (u / scale).clamp(1e-6, 1.0 - 1e-6)
            tgt = torch.full_like(p, float(it["target"]))
            l = F.binary_cross_entropy(p, tgt, reduction="none")
            gl = (l * w).sum() / zw
            if concept_on and "concept_unknown_mass" in st:
                cp = st["concept_unknown_mass"][0].float().clamp(1e-6, 1.0 - 1e-6)
                ctgt = torch.full_like(cp, min(float(it["target"]), 0.9))
                cl = F.binary_cross_entropy(cp, ctgt, reduction="none")
                gl = gl + (cl * w).sum() / zw
            group_losses.setdefault(it["group"], []).append(gl)
        known_gl = torch.stack([torch.stack(v).mean() for g, v in group_losses.items()
                                if by_group[g][0]["target"] <= 0.0])
        novel_gl = torch.stack([torch.stack(v).mean() for g, v in group_losses.items()
                                if by_group[g][0]["target"] > 0.0])
        loss = 0.5 * known_gl.mean() + 0.5 * novel_gl.mean()
        # Small L2 regularization on scalar novelty feature scales.
        reg = loss.new_zeros(())
        for n, prm in opt_params:
            if "scale" in n:
                reg = reg + (prm.float() ** 2).sum()
        loss = loss + 1e-3 * reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params_list, 1.0)
        opt.step()
        if step % 20 == 0 or step == int(a.steps) - 1:
            print("STEP", step, "loss", round(float(loss.item()), 6), flush=True)
    model.eval()
    after = metrics(eval_items)
    print("UNKNOWN_STATS_AFTER", json.dumps(after), flush=True)
    meta = dict(meta or {})
    meta["defmem_unknown_calibration_v2"] = {
        "steps": int(a.steps), "lr": float(a.lr), "seed": int(a.seed),
        "position_aware": True,
        "groups_train": {g: len(v) for g, v in by_group.items()},
        "groups_eval": {g: sum(1 for it in eval_items if it["group"] == g)
                        for g in sorted({it["group"] for it in eval_items})},
        "params": [n for n, _ in opt_params],
        "stats_before": before, "stats_after": after,
        "targets": {"known": 0.0, "novel": float(a.novel_target)},
        "loss": "position-weighted BCE on unknown_mass/unknown_scale and concept_unknown_mass",
    }
    meta["params"] = param_count(model)
    meta["param_breakdown"] = param_breakdown(model)
    save_unified_checkpoint(a.out, model, meta)
    print("UNKNOWN_CALIB_DONE", json.dumps({
        "out": a.out,
        "stored_before": before["groups"].get("stored", {}).get("mean_p"),
        "stored_after": after["groups"].get("stored", {}).get("mean_p"),
        "unseen_before": before["groups"].get("unseen_wordnet", {}).get("mean_p"),
        "unseen_after": after["groups"].get("unseen_wordnet", {}).get("mean_p"),
        "auroc_after": after["auroc"],
    }), flush=True)


if __name__ == "__main__":
    main()
