# SSCF retrieval-memory research (hidden-state kNN memory)

Status: **active research direction after OctoField; positive but small**.

## Motivation

The canonical unified stack (50M frozen byte trunk + wiki experts + M3 feature
router) reaches Wiki-clean 1.210919829 BPB.  M3 already uses exact corpus
n-gram/matchmixer statistics, but those are byte-string retrieval signals.
A complementary retrieval channel is a **nonparametric hidden-state memory**:
retrieve training positions whose frozen canonical hidden states are nearest
to the current causal query state and aggregate their observed next bytes.

## Architecture

- Frozen canonical `HashContextStream50M_v3` produces 608-D causal hidden
  states (`out` 544 + delta-memory read 64) and frozen wiki-expert byte logits.
- Train-free memory datastore: random 2048-byte chunks from `wiki.train.raw`,
  excluding the calibration span `[17,500,000, 17,508,192)` and the fixed
  train-only holdout (last 2 MB).  Each position stores the normalized hidden
  key and observed next byte.
- Query segment positions retrieve top-k (64) cosine neighbors; similarity
  softmax weights aggregate neighbour next-byte one-hots into a byte
  distribution.
- Fusion with canonical base+wiki byte probabilities: linear or log-linear
  mixture over a grid of temperatures, k and strengths selected **only on
  `train_calib__0..3`** (optional M3-calib score used as a second candidate,
  selected against the raw-calib candidate on the train-only holdout).
- Combined byte probabilities are converted with the exact canonical
  conditional-bit conversion and replace the wiki-bit expert in the canonical
  M3 router.  Panels open only if the selected configuration improves the
  train-only holdout.

## Results

### Run 1: 2,096,128-position raw-key datastore (`shem42/nanlm-sscf-knn-memory`)

Selected on train-calib: `temp=0.02, k=32, linear, strength=0.1`.

- train-calib: 1.458930 -> **1.449323** (-0.009608)
- train-only holdout: 1.281548 -> **1.280761** (-0.000787)
- unified panels:
  - Wiki-clean **1.210406542** (canonical 1.210919829; -0.000513)
  - Wiki-noise **2.493557334** (canonical 2.493599272; -0.000042)
  - Dev-clean **2.342931390** (canonical 2.343416286; -0.000485)
  - Dev-noise **3.063486934** (canonical 3.063744793; -0.000258)

### Run 2: 8,384,512-position raw-key datastore

Selected on train-calib: `temp=0.02, k=64, linear, strength=0.2`.
M3-aware calibration selection picked `strength=0.5` and overfit (holdout
regressed to 1.308123), so the raw-calib candidate was retained by the
train-only holdout guard.

- train-only holdout: 1.281548 -> **1.280143** (-0.001405)
- unified panels:
  - Wiki-clean **1.208607376** (canonical 1.210919829; -0.002312)
  - Wiki-noise **2.493584514** (canonical 2.493599272; -0.000015)
  - Dev-clean **2.342455864** (canonical 2.343416286; -0.000960)
  - Dev-noise **3.063416243** (canonical 3.063744793; -0.000329)

### Rejected variants

- Centered-cosine keys: improved train-calib (-0.012204) but regressed
  train-only holdout (+0.001460); rejected, panels skipped.
- M3-calib strength=0.5 fusion: strong calibration gain but holdout
  regression; rejected by holdout guard.
- Raw-key kNN-only distribution is weak (~2.6-3.3 BPB); value is complementary
  small-weight blending with the frozen neural/blog distribution.

## Files

- `binarylm/sscf_retrieval_memory.py`: causal memory helpers (top-k
  aggregation, linear/log fusion, BPB, deterministic chunk sampling excluding
  calibration).
- `binarylm/sscf_metric_memory.py`: learned normalized query/key metric +
  differentiable in-batch kNN next-byte cross-entropy (active next step).
- `scripts/run_sscf_knn_memory.py`: train-free kNN memory experiment.
- `scripts/run_sscf_metric_memory.py`: learned metric + projected datastore.

All canonical artifacts and all groklm resources remain untouched.
