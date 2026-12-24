#!/usr/bin/env python3
"""Temporary: train cached fusion head (MLP or causal bit-sequence GRU) on clean train-only cache."""
from __future__ import annotations
import argparse, copy, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_unified import CausalRetrievalFusionHead, CausalBitSequenceFusionHead

LN2 = math.log(2.0)
CKPT = "/home/ubuntu/data/ckpt/sscf_unified_stream_v2_best/sscf_unified_external_byte_joint_best.pt"


def bpb(pred, y):
    return float(F.binary_cross_entropy_with_logits(pred.float(), y.float()).item() / LN2 * 8.0)


def remap_old_head(sd_old, n_ctx, n_word, hid):
    # old layout: 0 router; 1..3 ctx; 4..6 word; 7..13 pref; 14..21 bitoh; 22..25 stats; 26..31 meta; 32..38 extras
    old_off = {"ctx": 1, "word": 4, "pref": 7, "bitoh": 14, "stats": 22, "meta": 26, "extra": 32}
    new_off = {"ctx": 1, "word": 1 + n_ctx, "pref": 1 + n_ctx + n_word, "bitoh": 1 + n_ctx + n_word + 7,
               "stats": 1 + n_ctx + n_word + 7 + 8, "meta": 1 + n_ctx + n_word + 7 + 8 + 4,
               "extra": 1 + n_ctx + n_word + 7 + 8 + 4 + 6}
    new_fin = 1 + n_ctx + n_word + 7 + 8 + 4 + 6 + 7
    sd = {}
    for k, v in sd_old.items():
        k = str(k).replace("_orig_mod.", "")
        if k == "net.0.weight":
            w = torch.zeros((v.shape[0], new_fin), dtype=v.dtype)
            w[:, 0] = v[:, 0]
            for name, size in [("ctx", 3), ("word", 3), ("pref", 7), ("bitoh", 8), ("stats", 4), ("meta", 6), ("extra", 7)]:
                w[:, new_off[name]:new_off[name] + size] = v[:, old_off[name]:old_off[name] + size]
            sd[k] = w
        else:
            sd[k] = v.clone()
    return sd, new_fin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/home/ubuntu/data/head_cache_v3.pt")
    ap.add_argument("--out-dir", default="/home/ubuntu/data/head_v3_mlp")
    ap.add_argument("--channel-mode", default="all", choices=["old", "all", "adaptive_only", "wordbigram_only"])
    ap.add_argument("--head-kind", default="mlp", choices=["mlp", "seq"])
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--init-old-head", action="store_true")
    ap.add_argument("--eval-every", type=int, default=250)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    z = torch.load(a.cache, map_location="cpu", weights_only=False)
    router = z["router_bits"].cuda().float()
    slots = z["slots_full"].cuda().float()
    y = z["y_bits"].cuda().float()
    ctx_all = z["ctx_bits"].float(); word_all = z["word_bits"].float()
    if a.channel_mode == "old":
        ctx_all = ctx_all[:3]; word_all = word_all[:3]
    elif a.channel_mode == "adaptive_only":
        word_all = word_all[:3]
    elif a.channel_mode == "wordbigram_only":
        ctx_all = ctx_all[:3]
    ctx_bits = [c.cuda().float() for c in ctx_all]
    word_bits = [w.cuda().float() for w in word_all]
    ctx_meta = z["ctx_meta"].long().cuda(); word_meta = z["word_meta"].long().cuda()
    N = router.shape[0]; T = router.shape[1]
    n_groups = int(z["n_groups"]); val_groups = int(z["val_groups"])
    val_rows = set(range((n_groups - val_groups) * 4, n_groups * 4))
    tr_idx = [i for i in range(N) if i not in val_rows]
    va_idx = [i for i in range(N) if i in val_rows]
    print("N", N, "T", T, "train", len(tr_idx), "val", len(va_idx), "ctx", len(ctx_bits), "word", len(word_bits),
          "slots", tuple(slots.shape), "mode", a.channel_mode, flush=True)

    def build_feats(idxs):
        Xs, Rs, Ys = [], [], []
        with torch.no_grad():
            for i in idxs:
                X = CausalRetrievalFusionHead.build_features(
                    router[i:i + 1], slots[i:i + 1],
                    [c[i:i + 1] for c in ctx_bits], ctx_meta[i:i + 1],
                    [w[i:i + 1] for w in word_bits], word_meta[i:i + 1], y[i:i + 1])
                Xs.append(X.half().cpu())
                Rs.append(router[i].half().cpu())
                Ys.append(y[i].half().cpu())
        return (torch.cat(Xs, 0), torch.stack(Rs, 0), torch.stack(Ys, 0))

    t0 = time.monotonic()
    Xtr, Rtr, Ytr = build_feats(tr_idx)
    Xva, Rva, Yva = build_feats(va_idx)
    fin = int(Xtr.shape[-1])
    print("FEATURES fin", fin, "sec", round(time.monotonic() - t0, 1), flush=True)
    base_tr = bpb(Rtr.cuda(), Ytr.cuda()); base_va = bpb(Rva.cuda(), Yva.cuda())
    print("BASE train", round(base_tr, 6), "val", round(base_va, 6), flush=True)
    if a.head_kind == "mlp":
        model = CausalRetrievalFusionHead(fin=fin, hid=a.hid).cuda()
        if a.init_old_head:
            ck = torch.load(CKPT, map_location="cpu", weights_only=False)
            sd_old = {k.replace("_orig_mod.", ""): (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                      for k, v in ck["weights"]["cached_fusion_head"].items()}
            del ck
            if int(sd_old["net.0.weight"].shape[1]) == fin:
                sd = sd_old
            else:
                sd, fin2 = remap_old_head(sd_old, len(ctx_bits), len(word_bits), a.hid)
                assert fin2 == fin
            model.load_state_dict(sd, strict=True)
            print("INIT_OLD_HEAD", True, flush=True)
        Xtr_f = Xtr.reshape(-1, fin).cuda().float()
        Rtr_f = Rtr.reshape(-1).cuda().float(); Ytr_f = Ytr.reshape(-1).cuda().float()
        Xva_f = Xva.reshape(-1, fin).cuda().float()
        Rva_f = Rva.reshape(-1).cuda().float(); Yva_f = Yva.reshape(-1).cuda().float()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        best = (1e9, 0, None)
        # initial eval
        with torch.no_grad():
            vv = bpb(model(Xva_f, Rva_f), Yva_f)
        print("INIT val", round(vv, 6), flush=True)
        if vv < best[0]:
            best = (vv, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            torch.save({"state_dict": best[2], "fin": fin, "hid": a.hid, "kind": "mlp", "step": 0,
                        "val_bpb": vv, "base_val_bpb": base_va, "channel_mode": a.channel_mode,
                        "dropout": a.dropout}, out_dir / "head_best.pt")
        for s in range(a.steps):
            idx = torch.randint(0, Xtr_f.shape[0], (a.batch,), device="cuda")
            out = model(Xtr_f[idx], Rtr_f[idx])
            loss = F.binary_cross_entropy_with_logits(out, Ytr_f[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if (s + 1) % a.eval_every == 0 or s == a.steps - 1:
                with torch.no_grad():
                    vv = bpb(model(Xva_f, Rva_f), Yva_f)
                    tt = bpb(model(Xtr_f[:200000], Rtr_f[:200000]), Ytr_f[:200000])
                print("STEP", s + 1, "loss", round(float(loss.detach()), 5), "val", round(vv, 6),
                      "train_sub", round(tt, 6), "sec", round(time.monotonic() - t0, 1), flush=True)
                if vv < best[0]:
                    best = (vv, s + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                    torch.save({"state_dict": best[2], "fin": fin, "hid": a.hid, "kind": "mlp", "step": s + 1,
                                "val_bpb": vv, "base_val_bpb": base_va, "channel_mode": a.channel_mode,
                                "dropout": a.dropout}, out_dir / "head_best.pt")
        print("BEST", best[0], "step", best[1], flush=True)
    else:
        model = CausalBitSequenceFusionHead(fin=fin, hid=a.hid, num_layers=a.num_layers, dropout=a.dropout).cuda()
        Xtr_c = Xtr.cuda().float(); Rtr_c = Rtr.cuda().float(); Ytr_c = Ytr.cuda().float()
        Xva_c = Xva.cuda().float(); Rva_c = Rva.cuda().float(); Yva_c = Yva.cuda().float()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        def eval_seq(stream_carry=True):
            model.eval()
            out = model(Xva_c, Rva_c, Yva_c, stream_carry=stream_carry)
            model.train()
            return bpb(out, Yva_c)
        with torch.no_grad():
            model.eval()
            vv = bpb(model(Xva_c, Rva_c, Yva_c, stream_carry=True), Yva_c)
            model.train()
        print("INIT val_carry", round(vv, 6), flush=True)
        best = (vv, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        torch.save({"state_dict": best[2], "fin": fin, "hid": a.hid, "kind": "bit_sequence_gru",
                    "num_layers": a.num_layers, "step": 0, "val_bpb": vv, "base_val_bpb": base_va,
                    "channel_mode": a.channel_mode, "dropout": a.dropout}, out_dir / "head_best.pt")
        n_tr = Xtr_c.shape[0]
        for s in range(a.steps):
            # sample batch of 4 training rows; rows independent (state reset per row)
            ridx = torch.randint(0, n_tr, (4,), device="cuda")
            out = model(Xtr_c[ridx], Rtr_c[ridx], Ytr_c[ridx], stream_carry=False)
            loss = F.binary_cross_entropy_with_logits(out, Ytr_c[ridx])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (s + 1) % max(1, a.eval_every // 5) == 0 or s == a.steps - 1:
                with torch.no_grad():
                    vv = bpb(model(Xva_c, Rva_c, Yva_c, stream_carry=True), Yva_c)
                print("STEP", s + 1, "loss", round(float(loss.detach()), 5), "val_carry", round(vv, 6),
                      "sec", round(time.monotonic() - t0, 1), flush=True)
                if vv < best[0]:
                    best = (vv, s + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                    torch.save({"state_dict": best[2], "fin": fin, "hid": a.hid, "kind": "bit_sequence_gru",
                                "num_layers": a.num_layers, "step": s + 1, "val_bpb": vv, "base_val_bpb": base_va,
                                "channel_mode": a.channel_mode, "dropout": a.dropout}, out_dir / "head_best.pt")
        print("BEST", best[0], "step", best[1], flush=True)


if __name__ == "__main__":
    main()
