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

### Run 3: learned 128-D metric memory (8,384,512 positions)

A 608->512->128 normalized query/key MLP (377,472 params) was trained for
300s with differentiable in-batch kNN next-byte cross-entropy on train-only
chunks, then used to build a compact 128-D projected datastore (8.38M
positions). Fusion selected on train-calib:
`temp=0.05, k=64, linear, strength=0.2` (M3-calib candidate `strength=0.5`
again overfit and was rejected by the train-only holdout guard).

- train-calib: 1.458930 -> **1.451460**
- train-only holdout: 1.281548 -> **1.278786** (-0.002762; better than raw-key
  8.4M -0.001405)
- unified panels:
  - Wiki-clean **1.209111094** (canonical 1.210919829; -0.001809)
  - Wiki-noise **2.493588209** (canonical 2.493599272; -0.000011)
  - Dev-clean **2.342776418** (canonical 2.343416286; -0.000640)
  - Dev-noise **3.063570142** (canonical 3.063744793; -0.000175)

The learned metric improves the train-only holdout more than raw keys while
allowing a 4.4x smaller index (128-D vs 608-D keys).

## Promoted unified hybrid

`SSCFUnifiedRetrievalMemorySystem` (`sscf-unified-retrieval-memory-v1`) in
`binarylm/sscf_retrieval_unified.py` promotes this architecture inside the
unified system:

- canonical frozen 50M base + wiki experts + M3 feature contract/router remain
  unchanged;
- retrieval memory fuses with the base+wiki byte distribution before the exact
  canonical conditional-bit conversion, then becomes the wiki-bit expert in
  the unchanged M3 Bayesian router;
- total params: **51,050,552** = 50,673,080 canonical unified + 377,472
  learned metric encoder;
- promoted config: `key_kind=metric_mlp, key_dim=128, chunks=4096,
  chunk_bytes=2048, seed=252, topk=64, temperature=0.05, k=64, mode=linear,
  strength=0.2`; datastore is rebuilt deterministically from `wiki.train.raw`
  excluding `[17500000, 17508192)` and the last 2 MB train-only holdout, or
  loaded from a prebuilt `sscf-retrieval-index-v1` file;
- Kaggle checkpoint dataset `shem42/nanlm-sscf-retrieval-memory` contains
  `sscf_unified_retrieval_memory.pt`, config and reports; final panel
  verification is run via `scripts/eval_sscf_retrieval_unified.py`.

Not sub-1.0; this is the first protocol-clean retrieval-memory promotion with
all four panels improving over the canonical 50M unified baseline.

### Run 4: 16.77M-position learned metric memory (480s encoder training, selected prom)

Trained the same 377,472-param metric encoder for 480s on train-only chunks
(2,780 steps / 5,560 updates), built an 8,192-chunk projected datastore
(**16,769,024 positions**, 128-D fp16 keys ~4 GB), selected fusion on
train-calib (`temp=0.02, k=64, linear, strength=0.2`), and checked the
train-only holdout before opening panels.

- train-calib raw-calib selected: **1.450660** (base 1.458930)
- train-only holdout: 1.281548 -> **1.269534** (-0.012014)
- unified panels verified from exported checkpoint:
  - Wiki-clean **1.208419800** (canonical 1.210919829; -0.002500)
  - Wiki-noise **2.493558407** (canonical 2.493599272; -0.000041)
  - Dev-clean **2.342564344** (canonical 2.343416286; -0.000852)
  - Dev-noise **3.063306928** (canonical 3.063744793; -0.000438)

Promoted dataset `shem42/nanlm-sscf-retrieval-memory` version carries this
16.77M checkpoint (`retrieval_config`: `chunks=8192, seed=262`, metric_mlp
128-D, fusion `temp=0.02,k=64,linear,strength=0.2`).  The exported checkpoint
was reloaded independently on T4 (`shem42/nanlm-sscf-retrieval-eval`) and
reproduced every panel value exactly.

### Run 5: 33.54M-position learned metric memory (reusing 480s encoder)

Built a 16,384-chunk projected datastore (**33,538,048 positions**, 128-D
fp16 keys ~8 GiB) using the trained metric encoder (zero extra encoder
training) and train-only fusion selection:
`temp=0.02, k=64, linear, strength=0.3` (raw-calib; M3-calib `k=32,
strength=0.5` again lost on train-only holdout).

- train-calib raw-calib selected: **1.442698** (base 1.458930)
- train-only holdout: 1.281548 -> **1.259301** (-0.022247)
- unified panels:
  - Wiki-clean **1.206253469** (canonical 1.210919829; -0.004666)
  - Wiki-noise **2.493149042** (canonical 2.493599272; -0.000450)
  - Dev-clean **2.342509985** (canonical 2.343416286; -0.000906)
  - Dev-noise **3.063611984** (canonical 3.063744793; -0.000133)

Promoted dataset `shem42/nanlm-sscf-retrieval-memory` version carries this
33.54M checkpoint (`chunks=16384, seed=272`, metric_mlp 128-D, fusion
`temp=0.02,k=64,linear,strength=0.3`).  Independent unified verification
(`shem42/nanlm-sscf-retrieval-eval`, v3) reloaded the exported checkpoint,
rebuilt the 33.54M index from `wiki.train.raw`, and reproduced every panel
value exactly.  Retrieval memory scales
monotonically on the train-only holdout: raw 2.1M -0.0008 -> raw/metric
8.4M -0.0014/-0.0028 -> metric 16.8M -0.0120 -> metric 33.5M -0.0222.
Still far from the sub-1.0 goal; memory index size is now the T4 ceiling for
128-D fp16 keys.
