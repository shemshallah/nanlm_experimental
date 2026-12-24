#!/usr/bin/env python3
"""Temporary: cache raw calib logits + v2 retrieval pack using promoted checkpoint config."""
import argparse, json, time
import numpy as np, torch
from pathlib import Path
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem
from binarylm.sscf_joint_diff import JointBitHead
from binarylm.sscf_unified import CausalCorpusMemory, normalize_backbone_stream_context_config
from scripts._build_head_cache_v3 import bit_and_slots, get_views

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_stream_v2_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
CAL_LO, CAL_HI = 17_500_000, 17_508_192
T = 2048


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--v2-cfg", default="")
    ap.add_argument("--retrieval-v2", action="store_true", default=True)
    ap.add_argument("--old-retrieval", action="store_true")
    ap.add_argument("--out", default="/home/ubuntu/data/calib_raw_v2.pt")
    ap.add_argument("--stream-cfg", default='{"enabled":true,"full_byte_alignment":true}')
    ap.add_argument("--rag-topk", type=int, default=0)
    ap.add_argument("--rag-win", type=int, default=512)
    ap.add_argument("--rag-chunk", type=int, default=64)
    ap.add_argument("--rag-neg-word", type=float, default=4.0)
    ap.add_argument("--rag-group-rows", type=int, default=4)
    a = ap.parse_args()
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(a.checkpoint, device="cuda", verbose=False, load_external=True)
    system.backbone_stream_context = normalize_backbone_stream_context_config(json.loads(a.stream_cfg))
    align = bool(system.backbone_stream_context.get("full_byte_alignment", False))
    cfg = system.external_config
    nt_views, bytm_views, extra_views = get_views(cfg)
    static_window = int(system.portable_static_config.get("local_window", 64))
    head = JointBitHead(system.external_config, system.portable_static_config).cuda().eval()
    raw = np.memmap(WIKI, mode="r", dtype=np.uint8)
    seg_np = np.stack([np.asarray(raw[CAL_LO + j * T:CAL_LO + (j + 1) * T], dtype=np.uint8).copy() for j in range(4)])
    old = system.corpus_memory
    kw = dict(orders=old.orders, alphas=old.alphas, word_K=old.word_K, word_betas=old.word_betas,
              exclude_span=(CAL_LO, CAL_HI), holdout_bytes=2_000_000,
              cache_dir="/home/ubuntu/data/retrieval_cache", extra_corpus_paths=None,
              long_orders=old.long_orders, long_alpha=old.long_alpha)
    if a.old_retrieval:
        a.retrieval_v2 = False
    if a.retrieval_v2:
        kw["retrieval_v2"] = True
        if a.v2_cfg:
            v2o = json.loads(a.v2_cfg)
            for k in ("v2_orders", "v2_ctx_alphas", "v2_word_models", "word_K"):
                if k in v2o:
                    kw[k] = tuple(v2o[k]) if isinstance(v2o[k], list) else v2o[k]
    if a.rag_topk > 0:
        kw["rag_channels"] = 3
        kw["rag_chunk"] = a.rag_chunk
        kw["rag_win"] = a.rag_win
        kw["rag_topk"] = a.rag_topk
        kw["rag_neg_word"] = a.rag_neg_word
        kw["rag_group_rows"] = a.rag_group_rows
    cm = CausalCorpusMemory(WIKI, **kw)
    system.corpus_memory = cm
    t1 = time.monotonic()
    pack = cm.scan(seg_np, use_cache=True)
    print("PACK_SCAN sec", round(time.monotonic() - t1, 1), "ctx", pack[0].shape, "word", pack[2].shape,
          "bpb_ctx0", float(torch.nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(pack[0][0]).float(),
                  torch.from_numpy(np.unpackbits(seg_np[:, :, None], axis=2).astype(np.float32))).item() / np.log(2) * 8), flush=True)
    t2 = time.monotonic()
    rc = bit_and_slots(system, head, seg_np, nt_views, bytm_views, extra_views, static_window, pack, align)
    cout = {
        "stream_cfg": dict(system.backbone_stream_context), "static_window": static_window,
        "seg_np": torch.from_numpy(seg_np),
        "can_logits": rc["can_logits"], "nt_logits": rc["nt_logits"],
        "dual_logits": rc["dual_logits"], "extra_logits": rc["extra_logits"],
        "ctx_bits": torch.from_numpy(np.asarray(pack[0], dtype=np.float16)),
        "ctx_meta": torch.from_numpy(np.asarray(pack[1], dtype=np.int32)),
        "word_bits": torch.from_numpy(np.asarray(pack[2], dtype=np.float16)),
        "word_meta": torch.from_numpy(np.asarray(pack[3], dtype=np.int32)),
        "router_bits": rc["router_bits"], "slots_full": rc["slots_full"],
        "retrieval_v2": bool(a.retrieval_v2),
        "retrieval_rag": bool(a.rag_topk > 0),
    }
    torch.save(cout, a.out)
    print("SAVED", a.out, "MB", round(Path(a.out).stat().st_size / 1e6, 1),
          "bl_sec", round(time.monotonic() - t2, 1), "total", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
