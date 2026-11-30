#!/usr/bin/env python3
"""Package the source, report, manifests, and checkpoints into a release zip."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

INCLUDE_DIRS = ["binarylm", "configs", "scripts", "tests", "legacy", "docs"]
INCLUDE_FILES = ["README.md", "LICENSE", "pyproject.toml", "requirements.txt"]
EXTRA_DOCS = [
    "DEVELOPMENT_PLAN_v1.1.md",
    "BANK_ANALYSIS_v10.md",
    "BANK_ANALYSIS_cum2048.md",
    "BANK_ANALYSIS_cum512.md",
    "BANK_ANALYSIS_v11.md",
    "RESULTS_v1.1.md",
    "RESULTS_cum2048.md",
    "RESULTS_cum512.md",
    "RESULTS_v1.2.md",
    "DENSITY_SUMMARY.md",
    "BANK_ANALYSIS_density6144.md",
    "BANK_ANALYSIS_density1024.md",
    "BANK_ANALYSIS_density512.md",
    "BANK_ANALYSIS_density_g4.md",
    "BANK_ANALYSIS_v12_1b_hd.md",
    "BANK_ANALYSIS_v12_10b.md",
    "BANK_ANALYSIS_v12_10b_hd.md",
    "COMPARISON.md",
    "COMPARISON_HORIZON.md",
    "V11_SUMMARY.md",
    "UPDATE_DENSITY.md",
    "RESULTS_v12_10b.md",
    "RESULTS_v12_10b_hd.md",
    "RESULTS_v12_1b_hd.md",
    "RESULTS_v1.3.md",
    "RESULTS_v13_10b_64.md",
    "BANK_ABLATION_32.md",
    "MEMORY_RETRIEVAL.md",
    "RELATIONAL_DENSITY.md",
    "RESULTS_v1.4.md",
    "RESULTS_v1.5.md",
    "RESULTS_v1.6.md",
    "RESULTS_v1.7.md",
    "RESULTS_v1.8.md",
    "STRICT_PROBE.md",
    "RESULTS_v1.9.md",
    "RESULTS_v1.10.md",
    "ANALYSIS_v1.9.md",
    "NATIVE_SHARED_ADDRESS.md",
    "PERSISTENT_DELTA.md",
    "SEED_MOTIF_SETS.json",
    "MEMORY8_STRICT.md", "MEMORY8_STRICT_1024.md",
    "MEMORY8_STRICT_SEED2.md", "MEMORY8_STRICT_SEED3.md",
    "MEMORY8_STRICT_SEED3_UNSEEN.md", "MEMORY8_STRICT_SEED4.md",
    "MEMORY8_STRICT_SEED5.md", "MEMORY8_STRICT_SEED6.md",
    "MEMORY8_SHUFFLED_SEED3.md", "MEMORY8_SHUFFLED_SEED5.md",
    "MEMORY8_CTXPRE_SEED1.md", "MEMORY8_CTXPRE_SEED2.md",
    "MEMORY8_CTXPRE_SEED3.md", "MEMORY8_CTXPRE_SEED3_UNSEEN.md",
    "MEMORY8_CTXHYB_SEED1.md", "MEMORY8_CTXHYB_SEED2.md",
    "MEMORY8_CTXHYB_SEED3.md", "MEMORY8_CTXHYB_SEED1_UNSEEN.md",
    "MEMORY8_CTXHYB_INIT2345.md", "MEMORY8_CTXHYB_INIT3456.md",
    "MEMORY8_CTXHYB_INIT4567.md",
    "MEMORY8_CTXHYB_SEED1_PREFIX0.md", "MEMORY8_CTXHYB_SEED1_PREFIX16.md",
    "MEMORY8_CTXHYB_SEED2_PREFIX0.md", "MEMORY8_CTXHYB_SEED2_PREFIX16.md",
    "MEMORY8_NOCOPY.md", "MEMORY8_NOCOPY_FRESH.md",
    "MEMORY8_RANDGAP.md",
    "MEMORY8_CTX_SEED1_V2.md", "MEMORY8_CTX_SEED2_V2.md",
    "MEMORY8_CTX_SEED3_V2.md",
    "MEMORY8_OLD_INDUCTION_SEED1.md", "MEMORY8_OLD_INDUCTION_SEED2.md",
    "MEMORY8_OLD_INDUCTION_SEED3.md", "MEMORY8_OLD_INDUCTION_SEED4.md",
    "MEMORY8_OLD_INDUCTION_SEED5.md", "MEMORY8_OLD_INDUCTION_SEED6.md",
    "MEMORY8_COPYATTN_256.md", "MEMORY8_COPY_NOVEL.md",
    "MEMORY8_COPY_UNSEEN_GAPS.md",
    "MEMORY8_EASY.md",
    "DEVELOPMENT_PLAN_v2.md",
    "MEMORY8_BEFORE_V2.md", "MEMORY16_BEFORE_V2.md",
    "MEMORY8_READGATE.md", "MEMORY16_READGATE.md",
    "BANK_ANALYSIS_read_gates.md",
    "BANK_ABLATION_32_v13.md",
    "MEMORY8_BEFORE.md", "MEMORY8_AFTER.md",
    "MEMORY16_BEFORE.md", "MEMORY16_AFTER.md",
    "MEMORY8_GATE.md", "MEMORY16_GATE.md",
    "BANK_ANALYSIS_retrieval_v1.md", "BANK_ANALYSIS_retrieval_gate.md",
]


def add_tree(zf: zipfile.ZipFile, root: Path, rel: Path) -> None:
    for p in sorted((root / rel).rglob("*")):
        if p.is_dir():
            continue
        if "__pycache__" in p.parts:
            continue
        arc = p.relative_to(root)
        zf.write(p, arc.as_posix())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--run-dir", type=Path, default=Path("artifacts/run"))
    ap.add_argument("--corpora-dir", type=Path, default=Path("artifacts/corpora"))
    ap.add_argument("--raw-dir", type=Path, default=Path("artifacts/raw"))
    ap.add_argument("--out", type=Path, default=Path("dist/binarylm_gpu_v1.0.zip"))
    args = ap.parse_args()
    root = args.root.resolve()
    out = (root / args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for d in INCLUDE_DIRS:
            if (root / d).exists():
                add_tree(zf, root, Path(d))
        for f in INCLUDE_FILES:
            if (root / f).exists():
                zf.write(root / f, f)
        if (root / "RESULTS.md").exists():
            zf.write(root / "RESULTS.md", "RESULTS.md")
        for name in EXTRA_DOCS:
            p = root / name
            if p.exists():
                zf.write(p, name)
        for p in sorted(root.glob("MEMORY8_SHARED_*.md")):
            zf.write(p, p.name)

        run_dirs = [args.run_dir] + [
            Path("artifacts") / n
            for n in (
                "run_cum2048", "run_cum512",
                "run_density_6144", "run_density_1024", "run_density_512",
                "run_density_g4", "run_v12_10b", "run_v12_1b_hd", "run_v12_10b_hd",
                "run_v13_10b_64", "run_rel_cumulative_v2", "run_rel_cum_a",
                "run_rel_cum_b", "run_rel_cum_c", "run_rel_cum_b_shuf",
                "run_retrieval_v1", "run_retrieval_gate", "run_read_gates",
                "run_retrieval_easy", "run_retrieval_10b",
                "run_copy_attention", "run_copy_novel",
                "run_copy_global64_strict", "run_copy_global64_seed2",
                "run_copy_global64_seed3", "run_copy_global64_seed4",
                "run_copy_global64_seed5", "run_copy_global64_seed6",
                "run_copy_ctx_seed1", "run_copy_ctx_seed2", "run_copy_ctx_seed3",
                "run_copy_ctxpre_seed1", "run_copy_ctxpre_seed2",
                "run_copy_ctxpre_seed3",
                "run_copy_ctxhyb_seed1", "run_copy_ctxhyb_seed2",
                "run_copy_ctxhyb_seed3",
                "run_copy_ctxhyb_init2345", "run_copy_ctxhyb_init3456",
                "run_copy_ctxhyb_init4567",
                "run_retrieval_nocopy", "run_retrieval_nocopy_fresh",
                "run_copy_randgap",
                "run_shared_h", "run_shared_window", "run_shared_hw",
                "run_shared_hwb", "run_shared_banks", "run_shared_wininnov",
                "run_shared_scale", "run_shared_hscale", "run_shared_dual",
                "run_shared_scalemax", "run_shared_hwgate",
                "run_shared_hwbgate", "run_shared_scaffold",
                "run_shared_dualrouter",
                "run_delta128", "run_delta512",
                "run_delta_ab", "run_delta_ab128",
                "run_delta_ab_ft", "run_delta_ab128_ft",
                "run_symbiotic_ab",
            )
        ]
        for run_rel in run_dirs:
            run_dir = root / run_rel
            if not run_dir.exists():
                continue
            for name in ("report.json", "cross_eval.json", "alphabet_probe.json", "bank_analysis.json", "bank_density.json", "calibration.json", "final.pt", "latest.pt"):
                p = run_dir / name
                if p.exists():
                    zf.write(p, f"{run_rel.as_posix()}/{name}")
            for p in sorted(run_dir.glob("phase*.pt")):
                zf.write(p, f"{run_rel.as_posix()}/{p.name}")
            for p in sorted(run_dir.glob("cumulative*.pt")):
                zf.write(p, f"{run_rel.as_posix()}/{p.name}")
            for p in sorted(run_dir.glob("memory8*.json")):
                zf.write(p, f"{run_rel.as_posix()}/{p.name}")
            for p in sorted(run_dir.glob("attention*.json")):
                zf.write(p, f"{run_rel.as_posix()}/{p.name}")
            for p in sorted(run_dir.glob("assoc*.json")):
                zf.write(p, f"{run_rel.as_posix()}/{p.name}")
            for p in sorted((run_dir / "plots").glob("*.png")) if (run_dir / "plots").exists() else []:
                zf.write(p, f"{run_rel.as_posix()}/plots/{p.name}")

        corpora = root / args.corpora_dir
        if corpora.exists():
            for p in sorted(corpora.glob("*.json")):
                zf.write(p, f"artifacts/corpora/{p.name}")
            readme = (
                "# Phase corpora\n\n"
                "The packed `.bin` streams are deliberately excluded from this zip.\n"
                "They are 1.2 GB and fully reproducible from the public sources:\n\n"
                "```sh\n"
                "python -m binarylm.corpus.fetch --raw-dir artifacts/raw\n"
                "python scripts/build_corpora.py --workers 20\n"
                "```\n\n"
                "`build_summary.json` and the per-phase JSON files record the exact\n"
                "payload fractions, gap statistics, seeds, and SHA-256 hashes.\n"
            )
            zf.writestr("artifacts/corpora/README.md", readme)

        for log_name in (
            "train_10b.log", "train_cum2048.log", "train_cum512.log",
            "train_density_6144.log", "train_density_1024.log", "train_density_512.log",
            "train_density_g4.log", "train_v12_10b.log", "train_v12_1b_hd.log",
            "train_v12_10b_hd.log", "train_v13_10b_64.log",
            "train_rel_cumulative_v2.log", "train_rel_cum_a.log",
            "train_rel_cum_b.log", "train_rel_cum_c.log",
            "train_rel_cum_b_shuf.log",
            "train_retrieval_v1.log", "train_retrieval_gate.log",
            "train_read_gates.log", "train_retrieval_easy.log",
            "train_retrieval_10b.log", "train_copy_attention.log",
            "train_copy_novel.log",
            "train_copy_global64_strict.log", "train_copy_global64_seed2.log",
            "train_copy_global64_seed3.log", "train_copy_global64_seed4.log",
            "train_copy_global64_seed5.log", "train_copy_global64_seed6.log",
            "train_copy_ctxpre_seed1.log", "train_copy_ctxpre_seed2.log",
            "train_copy_ctxpre_seed3.log",
            "train_copy_ctxhyb_seed1.log", "train_copy_ctxhyb_seed2.log",
            "train_copy_ctxhyb_seed3.log",
            "train_copy_ctxhyb_init2345.log", "train_copy_ctxhyb_init3456.log",
            "train_copy_ctxhyb_init4567.log",
            "train_retrieval_nocopy.log", "train_retrieval_nocopy_fresh.log",
            "train_copy_randgap.log", "train_delta128.log", "train_delta512.log",
        ):
            train_log = root / "artifacts" / log_name
            if train_log.exists():
                zf.write(train_log, f"artifacts/{log_name}")
        for p in sorted((root / "artifacts").glob("train_shared_*.log")):
            zf.write(p, f"artifacts/{p.name}")
        for pattern in ("train_delta*.log", "train_symbiotic*.log"):
            for p in sorted((root / "artifacts").glob(pattern)):
                zf.write(p, f"artifacts/{p.name}")

        raw_manifest = root / args.raw_dir / "manifest.json"
        if raw_manifest.exists():
            zf.write(raw_manifest, "artifacts/raw/manifest.json")

    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.parent / (out.name + ".sha256")).write_text(f"{h}  {out.name}\n")
    print(json.dumps({"zip": str(out), "bytes": out.stat().st_size, "sha256": h}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
