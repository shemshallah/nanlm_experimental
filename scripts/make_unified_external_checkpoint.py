"""Pack the selected external-byte hybrid into a unified SSCF checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from binarylm.sscf_external_unified import (
    external_hybrid_config_from_report,
    make_unified_external_checkpoint,
    validate_external_hybrid_config,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-unified", required=True)
    ap.add_argument("--report", default="",
                    help="train-calib selection / panel report JSON")
    ap.add_argument("--config", default="",
                    help="optional explicit external_hybrid JSON config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config-out", default="", help="optional exported config JSON path")
    ap.add_argument("--meta-json", default="{}")
    a = ap.parse_args()
    report = json.loads(Path(a.report).read_text()) if a.report else {}
    if a.config:
        cfg = validate_external_hybrid_config(json.loads(Path(a.config).read_text()))
    else:
        if not report:
            raise ValueError("provide --report or --config")
        cfg = external_hybrid_config_from_report(report)
    metrics = {
        "calib_mean_bpb": report.get("calib_mean_bpb"),
        "calib_bpb": report.get("calib_bpb"),
        "panel_bpb": report.get("panel_bpb"),
        "selected_on_train_calib": report.get("selected_on_train_calib"),
    }
    meta = json.loads(a.meta_json)
    meta.setdefault("report", str(a.report))
    ckpt = make_unified_external_checkpoint(
        a.source_unified, a.out, cfg, metrics=metrics, meta=meta)
    if a.config_out:
        Path(a.config_out).write_text(json.dumps(cfg, indent=2) + "\n")
    print("UNIFIED_EXTERNAL_CHECKPOINT", a.out,
          "format", ckpt["format"],
          "size", Path(a.out).stat().st_size,
          "params", ckpt["meta"]["parameter_accounting"], flush=True)


if __name__ == "__main__":
    main()
