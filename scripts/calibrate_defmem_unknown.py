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

Because the base encoder, stored keys/values, and concept keys are frozen
during calibration, the unknown gate is an exact linear logistic model over
frozen [h_core, 1, six novelty features].  We cache those features once and
solve the position-weighted, class-balanced logistic objective quickly, then
map the weights back into unknown_proj and novelty_*_scale.  Separate
calibration/eval line splits report line-level AUROC, false-abstain rates, and
FPR5 detection rates before/after.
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

SCALE_NAMES = (
    "novelty_conf_scale", "novelty_sim_scale", "novelty_entropy_scale",
    "novelty_margin_scale", "novelty_rawsim_scale", "novelty_concept_scale",
)
FEATURE_DIM = 1024 + 1 + len(SCALE_NAMES)


def stored_lines_from_meta(meta, corpus_lines, memory_attr):
    by_hash = {hashlib.sha256(ln).hexdigest(): ln for ln in corpus_lines}
    shas = []
    seen = set()
    for rep in (meta.get("defmem_active_writes") or []):
        try:
            mode = rep["modes"]["store_lines"]
            if mode.get("memory_attr", "definition_memory") == memory_attr:
                for x in mode.get("lines", []):
                    sh = x.get("sha256")
                    if sh and sh not in seen:
                        seen.add(sh); shas.append(sh)
        except Exception:
            pass
    return [by_hash[h] for h in shas if h in by_hash], seen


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
    return new_line, mask_weights_suffix(new_line, len(head))


def build_hard_prefix(pool_lines, stored_lines, n):
    prefixes = {split_head(ln)[0][:4].lower() for ln in stored_lines
                if len(split_head(ln)[0]) >= 4}
    cand = [ln for ln in pool_lines
            if split_head(ln)[0][:4].lower() in prefixes]
    if len(cand) < n:
        prefixes2 = {split_head(ln)[0][:2].lower() for ln in stored_lines
                     if len(split_head(ln)[0]) >= 2}
        seen = {hashlib.sha256(x).digest() for x in cand}
        for ln in pool_lines:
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


def build_items(meta, corpus_lines, wiki_train, memory_attr, max_lines, rng,
                batch_per_group):
    stored_all, stored_shas = stored_lines_from_meta(meta, corpus_lines, memory_attr)
    rng.shuffle(stored_all)
    known_stored = stored_all[:int(max_lines)]
    if not known_stored:
        known_stored = rng.sample(corpus_lines, min(int(max_lines), len(corpus_lines)))
    rest = [ln for ln in corpus_lines
            if hashlib.sha256(ln).hexdigest() not in stored_shas]
    rng.shuffle(rest)
    unseen_all = rest[:int(max_lines)]
    known_wiki = []
    if wiki_train:
        wr = open(wiki_train, "rb").read(4_000_000)
        wl = [ln for ln in wr.split(b"\n") if 64 <= len(ln) <= 200]
        rng.shuffle(wl)
        known_wiki = wl[:int(max_lines)]
    half = max(1, int(max_lines) // 2)
    stored_train, stored_eval = known_stored[:half], known_stored[half:]
    wiki_train_l, wiki_eval_l = known_wiki[:half], known_wiki[half:]
    unseen_train, unseen_eval = unseen_all[:half], unseen_all[half:]
    if not unseen_train:
        unseen_train = rest[:half]
    if not unseen_eval:
        unseen_eval = rest[half:2 * half]
    rest_after = rest[int(max_lines):]
    hard_pool_train = rest_after[:max(1, half)] or rest[:half]
    hard_pool_eval = rest_after[max(1, half):max(2, 2 * half)] or rest_after or rest[:half]

    def masked_set(lines):
        out = []
        for ln in lines:
            m, hl = make_masked(ln, rng)
            out.append((m, mask_weights_masked(m, hl)))
        return out

    def hard_same_set(stored_lines, unseen_lines):
        out = []
        for i, sl in enumerate(stored_lines):
            if not unseen_lines:
                break
            x = make_hard_same_term(sl, unseen_lines[i % len(unseen_lines)])
            if x is not None:
                out.append(x)
        return out

    train_items, eval_items = [], []
    def add(items, line, weights, target, group):
        items.append({"line": line, "weights": np.asarray(weights, dtype=np.float32),
                      "target": float(target), "group": group})
    for split, items, stored_l, wiki_l, unseen_l, hp_pool in (
            ("train", train_items, stored_train, wiki_train_l, unseen_train, hard_pool_train),
            ("eval", eval_items, stored_eval, wiki_eval_l, unseen_eval, hard_pool_eval)):
        for ln in stored_l:
            add(items, ln, all_ones(ln), 0.0, "stored")
        for ln in wiki_l:
            add(items, ln, all_ones(ln), 0.0, "wiki")
        for ln in unseen_l:
            add(items, ln, all_ones(ln), 0.8, "unseen_wordnet")
        for ln, w in masked_set(stored_l):
            add(items, ln, w, 0.8, "term_masked")
        for ln, w in hard_same_set(stored_l, unseen_l):
            add(items, ln, w, 0.8, "hard_same_term")
        for ln in build_hard_prefix(hp_pool, stored_l,
                                    min(half, int(batch_per_group) * 8)):
            add(items, ln, all_ones(ln), 0.8, "hard_shared_prefix")
    return train_items, eval_items


class FeatureCacheBuilder:
    def __init__(self, model, dm, dev):
        self.model = model
        self.dm = dm
        self.dev = dev

    @torch.no_grad()
    def build(self, items):
        out = []
        for it in items:
            line = it["line"]
            arr = np.frombuffer(line, dtype=np.uint8).copy()
            t = torch.from_numpy(arr.astype(np.int64))[None].to(self.dev)
            bits = bytes_to_bits_torch(t)
            inp = bits[:, :-1].contiguous()
            tgt = bits[:, 1:].contiguous()
            h = self.model.bit_core.encode_bits(inp)
            _, st = self.dm.read_state(h, tgt)
            L = min(tgt.shape[1], it["weights"].shape[0])
            hf = h[0, :L].float()
            conf = st["confidence"][0, :L].float()
            ent = st["entropy"][0, :L].float()
            margin = st.get("margin", torch.zeros_like(conf))[0, :L].float()
            rawsim = st.get("rawsim_top", torch.zeros_like(conf))[0, :L].float()
            topv0 = st.get("topv0", torch.zeros_like(conf))[0, :L].float()
            punk = (st["concept_unknown_mass"][0, :L].float()
                    if "concept_unknown_mass" in st else torch.zeros_like(conf))
            w = torch.from_numpy(it["weights"][:L]).to(self.dev)
            keep = w > 0
            feats = torch.stack([
                conf - 0.25, topv0 - 0.5, ent - 0.5,
                margin - 0.25, rawsim - 0.5, punk - 0.5,
            ], dim=-1)
            X = torch.cat([hf, torch.ones((L, 1), device=self.dev), feats], dim=-1)
            out.append({
                "X": X[keep].cpu(), "w": w[keep].cpu(),
                "target": float(it["target"]), "group": it["group"],
                "punk_mean": float(punk[keep].mean().item()) if bool(keep.any())
                else float(punk.mean().item()),
            })
        return out


def make_objective(cached):
    n_groups = {}
    n_items = {}
    for it in cached:
        cls = "known" if it["target"] <= 0.0 else "novel"
        n_groups.setdefault(cls, set()).add(it["group"])
        n_items[(cls, it["group"])] = n_items.get((cls, it["group"]), 0) + 1
    Xs, ys, coefs = [], [], []
    for it in cached:
        cls = "known" if it["target"] <= 0.0 else "novel"
        coef = (0.5 / len(n_groups[cls]) / n_items[(cls, it["group"])]
                * (it["w"] / it["w"].sum().clamp_min(1e-9)))
        Xs.append(it["X"]); ys.append(torch.full((it["X"].shape[0],), it["target"]))
        coefs.append(coef)
    return (torch.cat(Xs, dim=0), torch.cat(ys, dim=0), torch.cat(coefs, dim=0))


def evaluate_theta(theta, cached, dev):
    groups = {}
    concept_groups = {}
    for it in cached:
        z = it["X"].to(dev).float() @ theta
        p = torch.sigmoid(z).cpu()
        w = it["w"]; zw = w.sum().clamp_min(1e-9)
        score = float(((p * w).sum() / zw).item())
        fa = float((((p >= 0.5).float() * w).sum() / zw).item())
        groups.setdefault(it["group"], []).append((score, fa, it["target"]))
        concept_groups.setdefault(it["group"], []).append(it["punk_mean"])
    out = {"groups": {}, "auroc": {}, "false_abstain_known": {},
           "novel_detect_rate": {}, "detect_at_known_fpr5": {},
           "concept_groups": {}, "concept_auroc": {}}
    known_scores, concept_known = [], []
    for g, rows in groups.items():
        sc = [x[0] for x in rows]; fa = [x[1] for x in rows]
        out["groups"][g] = {"n": len(rows), "mean_p": float(np.mean(sc)),
                            "mean_pos_false_abstain": float(np.mean(fa)),
                            "target": float(rows[0][2])}
        if rows[0][2] <= 0.0:
            known_scores.extend(sc)
            concept_known.extend(concept_groups[g])
        out["concept_groups"][g] = {
            "n": len(rows), "mean_p": float(np.mean(concept_groups[g])),
            "target": float(rows[0][2]),
        }
    for g, rows in groups.items():
        target = rows[0][2]
        if target > 0.0:
            novel_scores = [x[0] for x in rows]
            out["auroc"][g] = auroc_pairwise(novel_scores, known_scores)
            out["novel_detect_rate"][g] = float(np.mean([x[1] for x in rows]))
            if known_scores:
                thr = float(np.quantile(known_scores, 0.95))
                out["detect_at_known_fpr5"][g] = float(
                    np.mean([x >= thr for x in novel_scores]))
            out["concept_auroc"][g] = auroc_pairwise(
                concept_groups[g], concept_known)
        else:
            out["false_abstain_known"][g] = float(
                np.mean([x[1] for x in rows]))
    out["known_false_abstain_mean"] = float(np.mean(
        list(out["false_abstain_known"].values()))) if out[
            "false_abstain_known"] else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--wiki-train", default="")
    ap.add_argument("--memory-attr", default="definition_memory2")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--l2", type=float, default=0.01,
                    help="compatibility alias for --scale-l2")
    ap.add_argument("--hidden-l2", type=float, default=100.0)
    ap.add_argument("--scale-l2", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--max-lines", type=int, default=64)
    ap.add_argument("--batch-per-group", type=int, default=4)
    ap.add_argument("--novel-target", type=float, default=0.8)
    ap.add_argument("--feature-cache", default="")
    a = ap.parse_args()
    dev = a.device
    rng = random.Random(int(a.seed))
    raw = open(a.corpus, "rb").read()
    all_lines = [ln for ln in raw.split(b"\n") if 64 <= len(ln) <= 200]
    model, meta = load_unified_checkpoint(a.checkpoint, device=dev)
    model.eval()
    dm = getattr(model, a.memory_attr)
    train_items, eval_items = build_items(
        meta, all_lines, a.wiki_train, a.memory_attr, a.max_lines, rng,
        a.batch_per_group)
    cache_path = a.feature_cache
    if cache_path and Path(cache_path).exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        train_cached, eval_cached = cache["train"], cache["eval"]
        print("FEATURE_CACHE_LOADED", cache_path, flush=True)
    else:
        b = FeatureCacheBuilder(model, dm, dev)
        train_cached = b.build(train_items)
        eval_cached = b.build(eval_items)
        if cache_path:
            torch.save({"train": train_cached, "eval": eval_cached}, cache_path)
            print("FEATURE_CACHE_SAVED", cache_path, flush=True)
    print("GROUPS_TRAIN", json.dumps({g: sum(1 for x in train_cached if x["group"] == g)
                                      for g in sorted({x["group"] for x in train_cached})}), flush=True)
    print("GROUPS_EVAL", json.dumps({g: sum(1 for x in eval_cached if x["group"] == g)
                                     for g in sorted({x["group"] for x in eval_cached})}), flush=True)
    # Initialize exact unknown linear weights + scalar novelty feature weights.
    theta0 = np.zeros((FEATURE_DIM,), dtype=np.float32)
    theta0[:1024] = dm.unknown_proj.weight.detach().float().cpu().numpy().reshape(-1)
    theta0[1024] = float(dm.unknown_proj.bias.detach().cpu().item())
    for i, nm in enumerate(SCALE_NAMES):
        theta0[1025 + i] = float(getattr(dm, nm).detach().cpu().item())
    theta = torch.tensor(theta0, device=dev, dtype=torch.float32, requires_grad=True)
    before = evaluate_theta(theta.detach(), eval_cached, dev)
    print("UNKNOWN_STATS_BEFORE", json.dumps(before), flush=True)
    Xtr, ytr, ctr = make_objective(train_cached)
    Xtr = Xtr.to(dev); ytr = ytr.to(dev); ctr = ctr.to(dev)
    Xev, yev, cev = make_objective(eval_cached)
    Xev = Xev.to(dev); yev = yev.to(dev); cev = cev.to(dev)
    opt = torch.optim.Adam([theta], lr=float(a.lr))
    best_loss = float("inf"); best_theta = theta.detach().clone(); best_step = 0
    for step in range(int(a.steps) + 1):
        opt.zero_grad(set_to_none=True)
        z = Xtr @ theta
        bce = F.binary_cross_entropy_with_logits(z, ytr, reduction="none")
        scale_l2 = float(a.l2 if a.scale_l2 is None else a.scale_l2)
        loss = ((ctr * bce).sum()
                + float(a.hidden_l2) * (theta[:1024] ** 2).mean()
                + scale_l2 * (theta[1024:] ** 2).mean())
        if step % max(1, int(a.eval_every)) == 0 or step == int(a.steps):
            with torch.no_grad():
                zev = Xev @ theta
                ev_loss = (cev * F.binary_cross_entropy_with_logits(
                    zev, yev, reduction="none")).sum().item()
            if ev_loss < best_loss:
                best_loss = ev_loss; best_theta = theta.detach().clone(); best_step = step
            print("STEP", step, "loss", round(float(loss.item()), 6),
                  "eval_loss", round(float(ev_loss), 6), "best", best_step, flush=True)
        if step == int(a.steps):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_([theta], 5.0)
        opt.step()
    theta_final = best_theta
    with torch.no_grad():
        dm.unknown_proj.weight.data.copy_(theta_final[:1024].view(1, 1024).to(dm.unknown_proj.weight.dtype))
        dm.unknown_proj.bias.data.copy_(theta_final[1024:1025].to(dm.unknown_proj.bias.dtype))
        for i, nm in enumerate(SCALE_NAMES):
            getattr(dm, nm).data.fill_(float(theta_final[1025 + i].item()))
    after = evaluate_theta(theta_final, eval_cached, dev)
    print("UNKNOWN_STATS_AFTER", json.dumps(after), flush=True)
    meta = dict(meta or {})
    meta["defmem_unknown_calibration_v2"] = {
        "steps": int(a.steps), "best_step": int(best_step),
        "best_eval_loss": float(best_loss), "lr": float(a.lr),
        "hidden_l2": float(a.hidden_l2),
        "scale_l2": float(a.l2 if a.scale_l2 is None else a.scale_l2),
        "seed": int(a.seed),
        "position_aware": True, "feature_dim": FEATURE_DIM,
        "novelty_target": float(a.novel_target),
        "groups_train": {g: sum(1 for x in train_cached if x["group"] == g)
                         for g in sorted({x["group"] for x in train_cached})},
        "groups_eval": {g: sum(1 for x in eval_cached if x["group"] == g)
                        for g in sorted({x["group"] for x in eval_cached})},
        "params": ["unknown_proj.weight", "unknown_proj.bias"] + list(SCALE_NAMES),
        "stats_before": before, "stats_after": after,
        "theta_norm_h": float(theta_final[:1024].float().norm().item()),
        "bias": float(theta_final[1024].item()),
        "scales": {nm: float(theta_final[1025 + i].item())
                   for i, nm in enumerate(SCALE_NAMES)},
        "loss": "class-balanced position-weighted BCEWithLogits over exact linear unknown-gate features",
        "concept_unknown_trained": False,
    }
    meta["params"] = param_count(model)
    meta["param_breakdown"] = param_breakdown(model)
    save_unified_checkpoint(a.out, model, meta)
    print("UNKNOWN_CALIB_DONE", json.dumps({
        "out": a.out, "best_step": int(best_step),
        "stored_before": before["groups"].get("stored", {}).get("mean_p"),
        "stored_after": after["groups"].get("stored", {}).get("mean_p"),
        "unseen_before": before["groups"].get("unseen_wordnet", {}).get("mean_p"),
        "unseen_after": after["groups"].get("unseen_wordnet", {}).get("mean_p"),
        "auroc_after": after["auroc"],
        "detect_fpr5_after": after["detect_at_known_fpr5"],
        "known_false_abstain_after": after["false_abstain_known"],
    }), flush=True)


if __name__ == "__main__":
    main()
