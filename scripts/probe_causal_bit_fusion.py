#!/usr/bin/env python3
"""Probe a tiny strictly causal per-bit expert calibration model on cached bit shards."""
from __future__ import annotations
import argparse, glob, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_shards(dirs, wiki_only=False, static_proxy="original", noise_std=2.0,
                min_bpb=-1.0, max_bpb=99.0):
    rbs, ebs, ybs = [], [], []
    for d in dirs:
        for p in sorted(glob.glob(str(Path(d) / "*.npz"))):
            z = np.load(p, allow_pickle=False)
            if wiki_only and "meta" in z.files:
                try:
                    if json.loads(str(z["meta"])).get("source") != "wiki_train":
                        continue
                except Exception:
                    pass
            r = z["router_bits"]; e = z["expert_bits"]; y = z["y_bits"]
            if r.ndim == 2: r = r[None]
            if e.ndim == 3: e = e[None]
            if y.ndim == 2: y = y[None]
            rr = r.astype(np.float32); yy = y.astype(np.float32)
            pp = 1.0 / (1.0 + np.exp(-np.clip(rr, -30, 30)))
            s_bpb = float(-np.mean(yy * np.log2(np.maximum(pp, 1e-12)) + (1 - yy) * np.log2(np.maximum(1 - pp, 1e-12))) * 8.0)
            if s_bpb < min_bpb or s_bpb > max_bpb:
                continue
            rbs.append(r.astype(np.float32)); ebs.append(e.astype(np.float32)); ybs.append(y.astype(np.float32))
    # [N, T, 8] and [N, E, T, 8]
    rb = np.concatenate(rbs, 0); eb = np.concatenate(ebs, 0); yb = np.concatenate(ybs, 0)
    if static_proxy != "original":
        from binarylm.sscf_unified import bayes_tier_router
        rng = np.random.default_rng(123)
        N0 = eb.shape[0]
        if static_proxy == "canonical":
            eb[:, 0] = eb[:, 1]
        elif static_proxy == "noisy":
            eb[:, 0] = eb[:, 9] + float(noise_std) * rng.standard_normal(eb[:, 9].shape).astype(np.float32)
        elif static_proxy == "mix":
            eb[:, 0] = 0.5 * eb[:, 1] + 0.5 * eb[:, 9] + float(noise_std) * rng.standard_normal(eb[:, 9].shape).astype(np.float32)
        route_idx = [0, 13, 2, 12, 11, 14, 10, 9, 9, 9]
        pr = np.zeros(10, dtype=np.float32); pr[0] = 8192.0; pr -= pr.max()
        for n in range(N0):
            Tn = rb.shape[1]
            zlist = [eb[n, i].reshape(-1) for i in route_idx]
            rb[n] = bayes_tier_router(np.stack(zlist, 0), yb[n].reshape(-1), alpha=2.0,
                                      gamma=0.95, priors=pr).reshape(Tn, 8).astype(np.float32)
    # flatten bytes/bitpos: [N*T*8]
    N, T, _ = rb.shape; E = eb.shape[1]
    rb = rb.reshape(-1)
    yb = yb.reshape(-1)
    # expert [N,E,T,8] -> [N*T*8, E]
    eb = np.transpose(eb, (0, 2, 3, 1)).reshape(-1, E)
    bitpos = np.tile(np.arange(8, dtype=np.int64), N * T)
    return rb, eb, yb, bitpos, (N, T, E)


def make_feats(rb, eb, bitpos, device):
    r = torch.from_numpy(rb).to(device)
    e = torch.from_numpy(eb).to(device)
    bp = torch.from_numpy(bitpos).to(device)
    mean = e.mean(1); std = e.std(1, unbiased=False); mx = e.amax(1); mn = e.amin(1)
    spread = mx - mn
    diff = (e - r.unsqueeze(1)).abs().mean(1)
    x = torch.cat([r.unsqueeze(1), e, mean[:, None], std[:, None], mx[:, None], mn[:, None], spread[:, None], diff[:, None]], dim=1)
    return x, bp, r


class TinyCal(nn.Module):
    def __init__(self, E, hidden=32, bit_dim=8, linear_only=False):
        super().__init__()
        self.bit_emb = nn.Embedding(8, bit_dim)
        in_dim = 1 + E + 6 + bit_dim
        if linear_only:
            self.net = nn.Linear(in_dim, 1)
        else:
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, x, bp, r):
        z = torch.cat([x, self.bit_emb(bp)], dim=1)
        m = self.net(z).squeeze(-1)
        return r + m


def load_calib(path, prefs):
    z = np.load(path, allow_pickle=False)
    segs = []
    for p in prefs:
        if p + "__router" in z.files:
            r = z[p + "__router"].astype(np.float32); e = z[p + "__expert"].astype(np.float32); y = z[p + "__y"].astype(np.float32)
        else:
            idx = int(p.split("__")[-1])
            r = z["router_bits"][idx].astype(np.float32); e = z["expert_bits"][idx].astype(np.float32); y = z["y_bits"][idx].astype(np.float32)
        segs.append((p, r, e, y))
    return segs


def eval_calib(model, segs, device):
    model.eval(); vals = []
    with torch.no_grad():
        for p, r, e, y in segs:
            T = r.shape[0]
            rb = r.reshape(-1); eb = np.transpose(e, (1, 2, 0)).reshape(-1, e.shape[0])
            bitpos = np.tile(np.arange(8, dtype=np.int64), T)
            x, bp, rt = make_feats(rb, eb, bitpos, device)
            out = model(x, bp, rt)
            yt = torch.from_numpy(y.reshape(-1)).to(device)
            vals.append(float(F.binary_cross_entropy_with_logits(out, yt).item() / math.log(2.0) * 8.0))
    model.train()
    return float(np.mean(vals)), vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dirs", nargs="+", required=True)
    ap.add_argument("--calib-cache", required=True)
    ap.add_argument("--portable-cache", default="")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--linear", action="store_true")
    ap.add_argument("--wiki-only", action="store_true")
    ap.add_argument("--mask-expert0", action="store_true")
    ap.add_argument("--static-proxy", choices=("original", "canonical", "noisy", "mix"), default="original")
    ap.add_argument("--noise-std", type=float, default=2.0)
    ap.add_argument("--min-bpb", type=float, default=-1.0)
    ap.add_argument("--max-bpb", type=float, default=99.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    t0 = time.monotonic(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    rb, eb, yb, bitpos, meta = load_shards(a.shard_dirs, wiki_only=a.wiki_only,
                                           static_proxy=a.static_proxy, noise_std=a.noise_std,
                                           min_bpb=a.min_bpb, max_bpb=a.max_bpb)
    E = meta[2]
    if a.mask_expert0:
        eb[:, 0] = 0.0
    print("DATA", meta, "bits", len(rb), "sec", round(time.monotonic() - t0, 1), flush=True)
    x, bp, r_full = make_feats(rb, eb, bitpos, a.device)
    y = torch.from_numpy(yb).to(a.device)
    model = TinyCal(E, hidden=a.hidden, linear_only=a.linear).to(a.device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    prefs = [f"train_calib__{j}" for j in range(4)]
    calib = load_calib(a.calib_cache, prefs)
    if a.mask_expert0:
        calib = [(pp, rr, ee.copy(), yy) for pp, rr, ee, yy in calib]
        for pp, rr, ee, yy in calib:
            ee[0] = 0.0
    base_mean, base_vals = eval_calib(model, calib, a.device)
    print("BASE_CALIB", round(base_mean, 6), [round(v, 6) for v in base_vals], flush=True)
    n = len(rb); idx = np.arange(n)
    best = base_mean; best_ep = 0; rng = np.random.default_rng(a.seed)
    for ep in range(1, a.epochs + 1):
        rng.shuffle(idx)
        tot = 0.0; cnt = 0
        for s in range(0, n, a.batch):
            j = torch.from_numpy(idx[s:s + a.batch]).to(a.device)
            out = model(x[j], bp[j], r_full[j])
            loss = F.binary_cross_entropy_with_logits(out, y[j])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(j); cnt += len(j)
        cm, cv = eval_calib(model, calib, a.device)
        pm = None
        if a.portable_cache:
            psegs = load_calib(a.portable_cache, prefs)
            pm, _ = eval_calib(model, psegs, a.device)
        print("EPOCH", ep, "train_ce", round(tot / cnt, 6), "calib", round(cm, 6), [round(v, 5) for v in cv], "portable", (round(pm, 6) if pm is not None else None), "sec", round(time.monotonic() - t0, 1), flush=True)
        if cm < best:
            best = cm; best_ep = ep
        # no GPU memory issue
    print("BEST", best_ep, round(best, 6), "base", round(base_mean, 6), "delta", round(base_mean - best, 6), flush=True)


if __name__ == "__main__":
    main()
