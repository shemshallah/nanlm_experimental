"""Pack a selected retrieval-memory experiment into a unified SSCF checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from binarylm.sscf_retrieval_unified import (
    make_unified_retrieval_checkpoint,
    retrieval_config_from_report,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-unified", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key-kind", choices=("raw_hidden", "metric_mlp"), default="raw_hidden")
    ap.add_argument("--key-dim", type=int, default=608)
    ap.add_argument("--metric-hidden", type=int, default=512)
    ap.add_argument("--encoder-ckpt", default="")
    ap.add_argument("--seed", type=int, default=None,
                    help="override datastore sampling seed (metric trainer uses seed+101)")
    ap.add_argument("--meta-json", default="{}")
    a = ap.parse_args()
    report = json.loads(Path(a.report).read_text())
    cfg = retrieval_config_from_report(report, key_kind=a.key_kind, key_dim=a.key_dim,
                                       metric_hidden=a.metric_hidden, datastore_seed=a.seed)
    encoder_state = None
    if a.encoder_ckpt:
        ck = torch.load(a.encoder_ckpt, map_location="cpu", weights_only=False)
        encoder_state = ck.get("state_dict", ck)
    meta = json.loads(a.meta_json)
    meta.setdefault("report", str(a.report))
    metrics = {
        "calib_base_mean": report.get("calib_base_mean"),
        "calib_selected_bpb": report.get("raw_calib_bpb"),
        "holdout_summary": report.get("holdout_summary"),
        "panel_bpb": report.get("panel_bpb"),
    }
    ckpt = make_unified_retrieval_checkpoint(
        a.source_unified, a.out, cfg, encoder_state=encoder_state,
        metrics=metrics, meta=meta,
    )
    print("UNIFIED_RETRIEVAL_CHECKPOINT", a.out, "format", ckpt["format"],
          "size", Path(a.out).stat().st_size, "key_kind", cfg["key_kind"],
          "chunks", cfg["chunks"], flush=True)


if __name__ == "__main__":
    main()
