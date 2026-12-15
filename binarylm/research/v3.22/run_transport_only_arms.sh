#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_RAW:?Set TRAIN_RAW to the exact raw training corpus}"
: "${VALID_RAW:?Set VALID_RAW to the exact raw validation corpus}"
: "${PARENT_CKPT:?Set PARENT_CKPT to the preserved native parent checkpoint}"
: "${RUN_DIR:?Set RUN_DIR to an output directory}"
: "${SEED:?Set SEED to the matched experiment seed}"
: "${START_BYTE:?Set START_BYTE to the matched training byte offset}"

ROOT="${ROOT:-binarylm/research/v3.22}"
DEVICE="${DEVICE:-cuda}"
PRECISION="${PRECISION:-fp32}"
BACKEND="${BACKEND:-reference}"
SCALE="${SCALE:-50}"
STEPS="${STEPS:-4096}"
BATCH="${BATCH:-2}"
CHUNK="${CHUNK:-256}"
EVAL_STEPS="${EVAL_STEPS:-64}"
SAVE_EVERY="${SAVE_EVERY:-4096}"
THREADS="${THREADS:-4}"
CACHE="${TRANSPORT_CACHE:-$RUN_DIR/transport365_cache}"

mkdir -p "$RUN_DIR"

COMMON=(
  --scale "$SCALE" --device "$DEVICE" --precision "$PRECISION"
  --backend "$BACKEND" --train "$TRAIN_RAW" --valid "$VALID_RAW"
  --parent "$PARENT_CKPT" --steps "$STEPS" --batch "$BATCH"
  --chunk "$CHUNK" --start-byte "$START_BYTE" --eval-steps "$EVAL_STEPS"
  --save-every "$SAVE_EVERY" --threads "$THREADS" --seed "$SEED"
)

run_arm() {
  local name="$1"
  shift
  echo "BEGIN_TRANSPORT_ONLY_ARM $name"
  python -u "$ROOT/train342_native.py" "${COMMON[@]}" "$@" \
    --transport-cache "$CACHE" \
    --out "$RUN_DIR/$name.json" \
    --checkpoint "$RUN_DIR/$name.pt"
  echo "END_TRANSPORT_ONLY_ARM $name"
}

# Native is the exact control. Legacy is the original full-index retrieval
# reference. Repaired is strict-past, disjoint 8/12/16-byte transport.
python -u "$ROOT/train342_native.py" "${COMMON[@]}" \
  --out "$RUN_DIR/native.json" --checkpoint "$RUN_DIR/native.pt"
run_arm legacy --transport-original
run_arm repaired --transport-repair

echo "TRANSPORT_ONLY_ARMS_COMPLETE $RUN_DIR"
