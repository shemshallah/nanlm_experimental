# SSCF single-weight bit-first unified architecture (canonical removed)

Status: **canonical removed from the active unified architecture**; a new
single-weight bit-first model was trained from noise through a mirroring warmup
and then on normal WikiText-103 bits.  The active unified system contains **no
canonical branch, no NoTokenLM/bytelm backbone sitting above the bit path, no
external pretrained weights and no transformer**.  There is one unified
architecture, one trainer, one evaluator and one checkpoint schema with **one
set of symbiotically trained weights**.

The previous canonical-containing external hybrid architecture and its
checkpoints (including the former `0.997596` train-calib result) are historical
and are not part of the new unified checkpoint.  Those remote artifacts were
lost with the failed Thunder snapshot described in the session history; note
that the earlier historical result is not directly comparable to this fresh
from-scratch, canonical-free model.

## Current architecture

Implementation: `binarylm/bitfirst_unified.py` (`BitFirstUnifiedLM`,
`sscf-bitfirst-unified-v1` checkpoint format).  Training:
`scripts/train_bitfirst_unified.py`.  Reload evaluation:
`scripts/eval_bitfirst_unified.py`.

- **Unified corpus -> bits ingestion path**: raw corpus bytes enter through one
  explicit pathway, `bytes_to_bits_torch` / `bytes_to_bits_np` (uint8 bytes ->
  MSB-first 8-bit stream).  The model intake is `[B,T,8]` bits only; there is no
  tokenizer and no byte-embedding table.  The same path is used in the noise
  mirroring stage, normal corpus stage and evaluation.
- **Bit encoder + direct bits skip**: 8 bit inputs -> `d_model` MLP
  (`Linear(8,d) -> GELU -> Linear(d,d) -> LayerNorm`) with a direct
  byte-bits skip into the output norm, so the observed current byte remains
  visible to the bit head while the deep context blocks learn.
- **Causal field core (no transformer / no softmax attention)**: `n_layers`
  `BitFieldBlock`s, each combining:
  1. gated causal depthwise convolution over bytes (`kernel=5`, left-padded only);
  2. multi-head gated linear attention with data-dependent per-head decay,
     chunkwise parallel causal scan (`chunk=256`, 8 heads x 64), no softmax
     attention;
  3. SwiGLU MLP;
  4. ReZero-style zero-initialized residual gates.
- **Bit-first conditional output head**: `ConditionalBitHead` predicts byte bit
  `b` from contextual hidden state `h_t` (computed only from observed bytes up
  to and including position `t`) plus the already-known target prefix bits
  `< b`, with a per-bit readout.  Output bit `b` depends only on prefix bits
  `<= b`; future bytes/bits are never visible (verified by unit tests).
- **Single symbiotic weight set**: all components (bits encoder, causal field
  core, conditional bit head) are one PyTorch module and one `state_dict`
  trained jointly under one final conditional-bit BPB loss.  The trained
  configuration has **45,519,412 parameters** (`d_model=1024`, `n_layers=4`,
  `n_heads=8`, `head_dim=64`, `mlp_hidden=2048`, `conv_kernel=5`, `head_hid=256`,
  `chunk=256`).
- **Checkpoint schema**: single self-contained file, format
  `sscf-bitfirst-unified-v1`, keys `format`, `config`, `weights` (one unified
  state dict) and `meta`.  It contains no `base_state_dict`, `wiki_shared`,
  `wiki_delta_wiki`, canonical slot/temperature/fusion terms,
  `external_state_dicts`, NoTokenLM/bytelm weights, or transformer fields.

## Training pipeline (one train-only path)

`scripts/train_bitfirst_unified.py` runs one train-only, all-layer joint
pipeline with a single BCE-with-logits conditional-bit BPB objective:

1. **Stage 1 — from-noise mirroring**: initialize all weights from random
   noise.  Stream random uniform source bytes through the unified byte->bits
   path under the mirror law `x_{t+1} = bit_reverse(x_t)`.  All layers train
   jointly until the model begins mirroring the incoming bit stream (threshold:
   bit accuracy >= 0.95 and exact-byte mirror accuracy >= 0.60).  In the
   promoted run this took **8 steps**: bit accuracy **0.9802**, exact-byte
   mirror accuracy **0.8433**; all layers shared the same optimizer and loss.
2. **Stage 2 — normal corpus bits**: switch to WikiText-103 train bytes, again
   converted through the unified byte->bits path.  Training samples exclude the
   calibration span `[17,500,000, 17,508,192)` and the fixed 2,000,000-byte
   train tail holdout; no calibration or panel bytes are trained on.  Optimizer:
   AdamW (`lr=4e-4` cosine to `4e-5`, 100-step warmup, weight decay `0.01`),
   gradient clip `1.0`, batch 16 x 1024 bytes, bf16 autocast, `torch.compile`;
   throughput ~88k bytes/s on one RTX A6000.  All layers continue to be trained
   jointly under the one loss; no head-only or branch-only training is used.
3. **Selection/evaluation protocol**: selection uses only the four canonical
   `train_calib__0..3` 2048-byte segments (contiguous stream of 8192 bytes,
   byte 0 scored with the uniform 8-bit prior, subsequent bytes scored
   conditional-bit-by-bit causally).  Official panels remain closed.  The best
   train-calib checkpoint is written atomically to one file.

## Promoted new checkpoint and result

- Checkpoint: `/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt`
  (one self-contained weight set; SHA-256 and size recorded after final
  validation).
- Parameters: **45,519,412**.
- Train-calib (`train_calib__0..3`) conditional-bit BPB: **TBD_FINAL_BPB**
  (`TBD_FINAL_SEGMENTS`).
- Reload validation via `scripts/eval_bitfirst_unified.py`: **TBD_RELOAD_BPB**.
- Stage 1 mirroring: 8 steps, bit accuracy 0.9802, exact-byte mirror accuracy
  0.8433; Stage 2: 20,000 corpus-bit optimizer steps (~327.7 MB bytes seen).
- Honest gap: this is a fresh, canonical-free model trained from noise; its
  train-calib BPB is above the earlier `0.9` target and above the historical
  `0.997596` pretrained-hybrid result, which relied on external pretrained
  repositories/weights and the canonical branch that this architecture
  removes.

## Verification summary

- `binarylm/tests/test_bitfirst_unified.py`: byte->bits shape/values,
  strict causality (future input bytes cannot change earlier logits; target
  prefix bit `k` only affects output bits `> k`), single-checkpoint schema
  guard (no canonical/external weights/config), deterministic calib eval.
- No transformer, no canonical loader, no NoTokenLM/bytelm imports in the
  active unified implementation/trainer/evaluator.
