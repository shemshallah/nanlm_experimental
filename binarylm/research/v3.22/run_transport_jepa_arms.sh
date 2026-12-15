#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_RAW:?Set TRAIN_RAW to the exact raw training corpus used by the matched JEPA run}"
: "${VALID_RAW:?Set VALID_RAW to the exact raw validation corpus used by the matched JEPA run}"
: "${PARENT_CKPT:?Set PARENT_CKPT to the exact consol366c parent checkpoint}"
: "${RUN_DIR:?Set RUN_DIR to an output directory}"
: "${SEED:?Set SEED to the exact seed used by the matched JEPA run}"
: "${START_BYTE:?Set START_BYTE to the exact starting byte offset used by the matched JEPA run}"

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
BANK_INDEX="${BANK_INDEX:-1}"
SIGNATURE_DIM="${SIGNATURE_DIM:-16}"
MEMORY_CHUNK_BYTES="${MEMORY_CHUNK_BYTES:-32}"
THREADS="${THREADS:-4}"

mkdir -p "$RUN_DIR"
CACHE="$RUN_DIR/transport365_cache"
MEMORY="$RUN_DIR/transport_jepa_latents.i8.npy"

echo "BUILDING_FROZEN_PARENT_LATENT_MEMORY"
python -u "$ROOT/build_transport_jepa_memory.py" \
  --scale "$SCALE" --device "$DEVICE" --backend "$BACKEND" \
  --raw "$TRAIN_RAW" --checkpoint "$PARENT_CKPT" --out "$MEMORY" \
  --chunk-bytes "$MEMORY_CHUNK_BYTES" --bank-index "$BANK_INDEX" \
  --signature-dim "$SIGNATURE_DIM" --threads "$THREADS"

common=(
  --scale "$SCALE" --device "$DEVICE" --precision "$PRECISION"
  --backend "$BACKEND" --parent "$PARENT_CKPT"
  --train "$TRAIN_RAW" --valid "$VALID_RAW"
  --steps "$STEPS" --batch "$BATCH" --chunk "$CHUNK"
  --start-byte "$START_BYTE" --eval-steps "$EVAL_STEPS"
  --save-every "$SAVE_EVERY" --seed "$SEED" --threads "$THREADS"
)

run_arm() {
  local name="$1"
  shift
  echo "START_ARM $name"
  python -u "$ROOT/train342_native.py" "${common[@]}" "$@" \
    --checkpoint "$RUN_DIR/$name.pt" --out "$RUN_DIR/$name.json"
  echo "FINISH_ARM $name"
}

# Matched to the supplied ARF experiment: scale 50, 4096 steps, batch 2,
# chunk 256, fp32, reference backend, eval 64, save 4096, seed 37901,
# start byte 0. All four arms share the same parent/corpus/stream/exposure.
# The legacy arm preserves Transport.read's full-index behavior as a
# historical reference; it is noncausal during training and not promotion-eligible.
run_arm original_transport \
  --transport-original --transport-jepa-cache "$CACHE"

run_arm repaired_transport \
  --transport-repair --transport-jepa-cache "$CACHE"

run_arm repaired_jepa_disabled \
  --transport-repair \
  --transport-jepa-memory "$MEMORY" \
  --transport-jepa-source-checkpoint "$PARENT_CKPT" \
  --transport-jepa-cache "$CACHE" \
  --transport-jepa-bank-index "$BANK_INDEX" \
  --transport-jepa-disable-adapter

run_arm full_transport_jepa \
  --transport-repair \
  --transport-jepa-memory "$MEMORY" \
  --transport-jepa-source-checkpoint "$PARENT_CKPT" \
  --transport-jepa-cache "$CACHE" \
  --transport-jepa-bank-index "$BANK_INDEX"

echo "ALL_FOUR_ARMS_COMPLETE"
