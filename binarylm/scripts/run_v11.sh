#!/usr/bin/env bash
# Reproduce the v1.1 cumulative experiments.
#
# Assumes the v1.0 corpora, pools, and artifacts/run/final.pt already exist.
# Run from the binarylm directory.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1. Build the 10B cumulative stream and 64M validation stream.
python scripts/build_cumulative.py \
  --bits 10000000000 --val-bits 67108864 --workers 20

# 2. Main retention run: 2,048-bit horizon, inherited v1.0 weights.
python -m binarylm.train \
  --phases cumulative_v1 \
  --data-dir artifacts/corpora --raw-dir artifacts/raw \
  --out-dir artifacts/run_cum2048 \
  --init-from artifacts/run/final.pt \
  --no-phase-geometry --batch-lanes 6144 --window-bits 2048 \
  --log-every-bits 50000000 --eval-every-bits 500000000 \
  --save-every-bits 500000000 --warmup-bits 50000000 \
  --phase-warmup-bits 0

# 3. Matched 512-bit horizon ablation on the same stream.
python -m binarylm.train \
  --phases cumulative_v1 \
  --data-dir artifacts/corpora --raw-dir artifacts/raw \
  --out-dir artifacts/run_cum512 \
  --init-from artifacts/run/final.pt \
  --no-phase-geometry --batch-lanes 6144 --window-bits 512 --grad-accum 4 \
  --log-every-bits 50000000 --eval-every-bits 500000000 \
  --save-every-bits 500000000 --warmup-bits 50000000 \
  --phase-warmup-bits 0

# 4. Diagnostics.
for run in run_cum2048 run_cum512; do
  python scripts/cross_eval.py --run-dir "artifacts/$run" --corpora-dir artifacts/corpora \
    --out "artifacts/$run/cross_eval.json" --max-bits 16777216
  python scripts/alphabet_probe.py --checkpoint "artifacts/$run/final.pt" \
    --val-text "artifacts/$run/val_text.bin" --out "artifacts/$run/alphabet_probe.json" \
    --contexts 12000
  python scripts/bank_analysis.py --checkpoint "artifacts/$run/final.pt" \
    --val-bits "artifacts/$run/val_text.bin" \
    --out "artifacts/$run/bank_analysis.json" \
    --md "BANK_ANALYSIS_${run#run_}.md"
  python scripts/make_report.py --report "artifacts/$run/report.json" \
    --cross-eval "artifacts/$run/cross_eval.json" --out "RESULTS_${run#run_}.md" \
    --plots "artifacts/$run/plots"
done

# 5. Compare the sequential v1.0 run with the cumulative v1.1 run.
python scripts/compare_runs.py \
  --a artifacts/run/report.json --b artifacts/run_cum2048/report.json \
  --label-a v1.0-sequential --label-b v1.1-cumulative-2048 \
  --out COMPARISON.md

# 6. Package.
python scripts/package_release.py --root . --out dist/binarylm_gpu_v1.1.zip
