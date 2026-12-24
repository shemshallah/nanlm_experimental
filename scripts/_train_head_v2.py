#!/usr/bin/env python3
"""Train cached retrieval fusion head on v2 stream feature cache."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_unified import CausalRetrievalFusionHead, CausalRetrievalFusionHeadV2

LN2 = math.log(2.0)


def bpb(pred, y):
    return float(F.binary_cross_entropy_with_logits(pred.float(), y.float()).item() / LN2 * 8.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/home/ubuntu/data/v2_stream_cache.pt")
    ap.add_argument("--out-dir", default="/home/ubuntu/data/head_v2")
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--head-version", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--val-frac", type=float, default=0.0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    z = torch.load(a.cache, map_location="cpu", weights_only=False)
    router = z["router_bits"].cuda().float()
    slots = z["slots_full"].cuda().float()
    y = z["y_bits"].cuda().float()
    ctx_bits = [c.cuda().float() for c in z["ctx_bits"].unbind(0)]
    ctx_meta = z["ctx_meta"].cuda().long()
    word_bits = [w.cuda().float() for w in z["word_bits"].unbind(0)]
    word_meta = z["word_meta"].cuda().long()
    N = router.shape[0]
    val_groups = int(z.get("val_groups", 6))
    n_groups = int(z.get("n_groups", N // 4))
    val_segs = set(range((n_groups - val_groups) * 4, N))
    tr_idx = [i for i in range(N) if i not in val_segs]
    va_idx = [i for i in range(N) if i in val_segs]
    print("N", N, "train", len(tr_idx), "val", len(va_idx),
          "ctx", len(ctx_bits), "word", len(word_bits), "slots", tuple(slots.shape), flush=True)

    def feats(idxs):
        Xs = []
        cls = CausalRetrievalFusionHeadV2 if a.head_version >= 2 else CausalRetrievalFusionHead
        for i in idxs:
            X = cls.build_features(
                router[i:i + 1], slots[i:i + 1],
                [c[i:i + 1] for c in ctx_bits], ctx_meta[i:i + 1],
                [w[i:i + 1] for w in word_bits], word_meta[i:i + 1],
                y[i:i + 1])
            Xs.append(X[:, 1:].half())
        return torch.cat(Xs, 0)

    t0 = time.monotonic()
    Xtr = feats(tr_idx)
    Xva = feats(va_idx)
    Rtr = torch.stack([router[i, 1:] for i in tr_idx], 0).half()
    Ytr = torch.stack([y[i, 1:] for i in tr_idx], 0).half()
    Rva = torch.stack([router[i, 1:] for i in va_idx], 0).half()
    Yva = torch.stack([y[i, 1:] for i in va_idx], 0).half()
    fin = Xtr.shape[-1]
    print("FEATURES_READY fin", fin, "bits", Xtr.shape[0] * Xtr.shape[1] * Xtr.shape[2],
          "sec", round(time.monotonic() - t0, 1), flush=True)
    Xtr_f = Xtr.reshape(-1, fin).cuda().float(); Rtr_f = Rtr.reshape(-1).cuda().float(); Ytr_f = Ytr.reshape(-1).cuda().float()
    Xva_f = Xva.reshape(-1, fin).cuda().float(); Rva_f = Rva.reshape(-1).cuda().float(); Yva_f = Yva.reshape(-1).cuda().float()
    base_tr = bpb(Rtr_f, Ytr_f); base_va = bpb(Rva_f, Yva_f)
    print("BASE train", round(base_tr, 6), "val", round(base_va, 6), flush=True)
    model = (CausalRetrievalFusionHeadV2(fin=fin, hid=a.hid, dropout=a.dropout) if a.head_version >= 2 else CausalRetrievalFusionHead(fin=fin, hid=a.hid)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    best = (base_va, 0, None)
    for s in range(a.steps):
        idx = torch.randint(0, Xtr_f.shape[0], (a.batch,), device="cuda")
        out = model(Xtr_f[idx], Rtr_f[idx])
        loss = F.binary_cross_entropy_with_logits(out, Ytr_f[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (s + 1) % 250 == 0:
            with torch.no_grad():
                vv = bpb(model(Xva_f, Rva_f), Yva_f)
                tt = bpb(model(Xtr_f[:200000], Rtr_f[:200000]), Ytr_f[:200000])
            print("STEP", s + 1, "loss", round(float(loss.detach()), 5),
                  "val", round(vv, 6), "train_sub", round(tt, 6),
                  "sec", round(time.monotonic() - t0, 1), flush=True)
            if vv < best[0]:
                best = (vv, s + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                torch.save({"state_dict": best[2], "fin": fin, "hid": a.hid, "step": s + 1,
                            "val_bpb": vv, "base_val_bpb": base_va, "version": a.head_version, "dropout": a.dropout}, out_dir / "head_best.pt")
    if best[2] is not None:
        torch.save({"state_dict": best[2], "fin": fin, "hid": a.hid, "step": best[1],
                    "val_bpb": best[0], "base_val_bpb": base_va, "version": a.head_version, "dropout": a.dropout}, out_dir / "head_best.pt")
    with torch.no_grad():
        last_va = bpb(model(Xva_f, Rva_f), Yva_f)
    torch.save({"state_dict": model.state_dict(), "fin": fin, "hid": a.hid, "step": a.steps,
                "val_bpb": last_va, "base_val_bpb": base_va, "version": a.head_version, "dropout": a.dropout}, out_dir / "head_last.pt")
    print("BEST", best[0], "step", best[1], "last_val", round(last_va, 6), flush=True)


if __name__ == "__main__":
    main()
