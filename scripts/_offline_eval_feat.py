#!/usr/bin/env python3
"""Temporary fast offline calibration evaluator over cached calib feature tensors."""
import glob, json, math, sys
import numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_joint_diff import bayes_router_torch
from binarylm.sscf_unified import CausalRetrievalFusionHead, CausalRetrievalFusionHeadV2, normalize_online_adaptation_config
LN2 = math.log(2.0)
FEAT = "/home/ubuntu/data/calib_feat_cache.pt"
CKPT = "/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt"


def bpb(pred, y):
    return float(F.binary_cross_entropy_with_logits(pred.float(), y.float()).item() / LN2 * 8.0)


def main():
    fc = torch.load(FEAT, map_location="cpu", weights_only=False)
    experts = {k: v.cuda().float() for k, v in fc["experts"].items()}
    slots_full = fc["slots_full"].cuda().float()
    y_full = fc["y_full"].cuda().float()
    B, T, _ = y_full.shape
    # v2 pack from cache
    v2_pack = (fc["ctx_bits"].cuda().float(), fc["ctx_meta"].cuda().long(),
               fc["word_bits"].cuda().float(), fc["word_meta"].cuda().long())
    # old pack
    oldf = glob.glob("/home/ubuntu/data/retrieval_cache/eb4625*.npz") or glob.glob("/home/ubuntu/data/retrieval_cache/e73f4a*.npz")
    z = np.load(oldf[0])
    old_pack = (torch.from_numpy(z["ctx_bits"]).cuda().float(), torch.from_numpy(z["ctx_meta"]).cuda().long(),
                torch.from_numpy(z["word_bits"]).cuda().float(), torch.from_numpy(z["word_meta"]).cuda().long())
    # old checkpoint head
    rck = torch.load(CKPT, map_location="cpu", weights_only=False)
    old_head_sd = rck["weights"]["cached_fusion_head"]
    head_old = CausalRetrievalFusionHead(fin=int(rck["config"]["external_hybrid"]["cached_fusion_head"].get("fin", 39)),
                                         hid=int(rck["config"]["external_hybrid"]["cached_fusion_head"].get("hid", 128))).cuda().eval()
    head_old.load_state_dict({k.replace("_orig_mod.", ""): (v.float() if v.is_floating_point() else v) for k, v in old_head_sd.items()}, strict=True)
    del rck

    def get_retr(name, pack, scale=1.0):
        ctx_bits, ctx_meta, word_bits, word_meta = pack
        if name == "corpus_memory":
            # old primary alpha=1.0 index 1; v2 primary channel0
            if pack is old_pack:
                idx = 1
            else:
                idx = 0
            return ctx_bits[idx][:, 1:, :] * scale
        if name.startswith("corpus_memory_v2_ctx"):
            k = int(name.rsplit("ctx", 1)[-1]); return v2_pack[0][k][:, 1:, :] * scale
        if name.startswith("corpus_memory_v2_word"):
            k = int(name.rsplit("word", 1)[-1]); return v2_pack[2][k][:, 1:, :] * scale
        raise ValueError(name)

    def map_expert(name, pack, scale=1.0):
        if name in ("static_warm", "st"):
            return experts["static_warm"]
        if name in ("fusion", "wb"):
            return experts.get("fusion:wb", experts.get("fusion:" + sorted(k[7:] for k in experts if k.startswith("fusion:"))[0]))
        if name in experts:
            return experts[name]
        if "fusion:" + name in experts:
            return experts["fusion:" + name]
        if "router:" + name in experts:
            return experts["router:" + name]
        if name == "base":
            return experts["base"]
        if str(name).startswith("corpus_memory"):
            return get_retr(name, pack, scale)
        raise ValueError(f"unknown expert {name}")

    def route(router_cfg, pack, scale=1.0, alpha=None, gamma=None, priors=None):
        names = list(router_cfg["experts"])
        zs = [map_expert(n, pack, scale) for n in names]
        zz = torch.stack(zs, 1)  # [B,E,T-1,8]
        E = zz.shape[1]
        zfull = F.pad(zz, (0, 0, 1, 0))  # [B,E,T,8]
        zstream = zfull.permute(1, 0, 2, 3).reshape(1, E, B * T * 8)
        ystream = y_full.reshape(1, B * T * 8)
        a = float(router_cfg.get("alpha", 1.35) if alpha is None else alpha)
        g = float(router_cfg.get("gamma", 0.949) if gamma is None else gamma)
        pr = router_cfg.get("priors") if priors is None else priors
        if pr is None:
            pr = [0.0] * E
        pr = torch.tensor([float(x) for x in pr], device="cuda", dtype=torch.float32)
        out = bayes_router_torch(zstream, ystream, torch.tensor(a, device="cuda"),
                                 torch.tensor(g, device="cuda"), pr)
        return out.reshape(B, T, 8)

    def apply_head(router_bits, pack, head, online=None):
        cls = type(head)
        ctx_bits, ctx_meta, word_bits, word_meta = pack
        ctx_list = [ctx_bits[i] for i in range(ctx_bits.shape[0])]
        word_list = [word_bits[i] for i in range(word_bits.shape[0])]
        X = cls.build_features(router_bits, slots_full, ctx_list, ctx_meta, word_list, word_meta, y_full)
        if online is not None and online.get("enabled", False):
            Xs = X.reshape(1, B * T, 8, X.shape[-1])
            rs = router_bits.reshape(1, B * T, 8)
            ys = y_full.reshape(1, B * T, 8)
            out = head.forward_online(Xs, rs, ys, normalize_online_adaptation_config(online)).reshape(B, T, 8)
        else:
            xflat = X[:, 1:, :, :].reshape(-1, X.shape[-1])
            rflat = router_bits[:, 1:, :].reshape(-1).float()
            out = router_bits.clone()
            out[:, 1:, :] = head(xflat, rflat).reshape(B, T - 1, 8)
        return out

    rcfg = fc["router_cfg"]
    online = {"enabled": True, "lr": 0.05}
    print("== router+head variants ==")
    for tag, pack, scale, head, ocfg in [
        ("old_router_old_head_online", old_pack, 1.0, head_old, online),
        ("old_router_old_head_plain", old_pack, 1.0, head_old, None),
        ("old_router_base", old_pack, 1.0, None, None),
        ("v2_router_base", v2_pack, 1.0, None, None),
    ]:
        rb = route(rcfg, pack, scale)
        bb = bpb(rb, y_full)
        if head is None:
            print(tag, round(bb, 6), flush=True)
        else:
            out = apply_head(rb, pack, head, ocfg)
            print(tag, "base", round(bb, 6), "out", round(bpb(out, y_full), 6),
                  [round(bpb(out[j], y_full[j]), 5) for j in range(B)], flush=True)

    # evaluate candidate head states
    want_online = "--online" in sys.argv
    paths = [x for x in sys.argv[1:] if not x.startswith("--")]
    for path in paths:
        st = torch.load(path, map_location="cpu", weights_only=False)
        ver = int(st.get("version", 1))
        drop = float(st.get("dropout", 0.1))
        if ver >= 2:
            h = CausalRetrievalFusionHeadV2(fin=int(st["fin"]), hid=int(st["hid"]), dropout=drop).cuda().eval()
        else:
            h = CausalRetrievalFusionHead(fin=int(st["fin"]), hid=int(st["hid"])).cuda().eval()
        h.load_state_dict({k.replace("_orig_mod.", ""): (v.float() if v.is_floating_point() else v) for k, v in st["state_dict"].items()}, strict=True)
        baseline = route(rcfg, old_pack, 1.0)
        for pack_tag, pack in [("old", old_pack), ("v2", v2_pack)]:
            modes = [("online", online), ("plain", None)] if want_online else [("plain", 0)]
            for otag, ocfg in modes:
                try:
                    out = apply_head(baseline, pack, h, ocfg if ocfg is not 0 else None)
                    print("HEAD", path, "ver", ver, "pack", pack_tag, otag, "base", round(bpb(baseline, y_full), 6),
                          "out", round(bpb(out, y_full), 6), [round(bpb(out[j], y_full[j]), 5) for j in range(B)], flush=True)
                except Exception as e:
                    print("HEAD_ERR", path, pack_tag, otag, repr(e), flush=True)


if __name__ == "__main__":
    main()
