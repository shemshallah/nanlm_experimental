# OctoField SSCF-100M — warm-started dense recurrent field ensemble

Status: **research candidate (next 100M architecture after the dense-MoE hybrid)**.

## Motivation

The canonical `HashContextStream50M_v3` trunk is 50,032,258 parameters, but
**44,573,184 of those parameters are frozen lexical hash tables/byte embedding**
and only **5,459,074** are dense recurrent compute (3-layer GRU + 64x64
delta-rule memory + byte head).  The previous 100M hybrid added 49.25M random
MoE residual parameters and trained them from zero on 70 MB; its zero-init
heavy-tailed expert heads took tiny effective steps and the run improved
Wiki-clean by only 4e-5 BPB.

OctoField changes both the parameter allocation and the initialization:

- Keep the canonical frozen lexical embedding tables and canonical frozen
  wiki experts.
- Reallocate the ~49M new dense capacity to **9 complete dense field cores**
  (`DenseFieldExpert`, 5,459,074 params each), *each warm-started from the
  canonical pretrained dense core* rather than a random residual.
- Every field core computes its own byte logits and 608-D hidden state from the
  same frozen lexical embeddings, and the canonical frozen wiki experts are
  applied to that hidden state.  At initialization each expert therefore
  reproduces the canonical wiki bit predictor exactly (holdout 1.28155 BPB).
- Training uses **disjoint sequence partitions per expert** (expert-choice
  partition), so each of the nine fields gets full dense gradients from every
  assigned token and the fields diversify instead of collapsing to one
  solution.  At inference all fields are available for ensemble/Bayesian
  mixture scoring.
- Total canonical unified stack parameters:
  **50,032,258 base + 49,131,666 nine dense fields + 640,640 wiki experts
  + 182 m3 warm weights = 99,804,746 (~100M)**.

## Files

- `binarylm/sscf_field100m.py`: `DenseFieldExpert` (exact canonical dense core
  on precomputed frozen embeddings), warm-start builder, frozen embedding and
  wiki-expert helpers.
- `scripts/train_sscf_field100m.py`: train-only campaign on `wiki.train.raw`
  excluding calibration span `[17,500,000, 17,508,192)` and fixed 2 MB
  train-only holdout; saves best expert checkpoint by train-only holdout raw
  BPB.

Canonical `master` artifacts remain untouched.  The 50M and previous 100M
checkpoints stay available; OctoField is additive research.

## First 900s T4 run (train-only holdout selection)

- Unified parameters: **99,804,746** = 50,032,258 frozen canonical base +
  640,640 wiki experts + 182 m3 warm weights + 49,131,666 nine warm dense
  field experts (`99,804,564` before m3 warm weights in trainer print).
- Training: 838 optimizer steps, 0 skipped, ~900s, batch 144 x seq 512,
  partition mode (16 sequences per expert per step; each expert saw only
  ~6.8 MB of train bytes).
- Fixed 2 MB train-only holdout raw byte BPB is used for selection:
  - start (all experts equal canonical): **1.2815728**
  - final per-expert mean: **1.2844729** (individual experts 1.2824–1.2886)
  - final probability-mean ensemble: **1.2814438**
  - best probability-mean checkpoint (step 771): **1.2813245** (-0.000248)
  - geometric-mean ensemble worsened to 1.2844729, so geometry-based best
    selection retained the initial canonical state.
- Conclusion: warm-starting the dense cores fixed the zero-init starvation,
  but the 49.1M new dense parameters are still severely compute/data-limited
  (~1.3 bytes per new parameter in 900s).  This run does not improve the
  canonical Wiki-clean 1.2109 result meaningfully and is not a sub-1.0 claim.
- Added `SSCFUnifiedField100MSystem` / `make_unified_field100m_checkpoint`
  (`sscf-unified-field100m-v1`) and `scripts/eval_sscf_field100m.py` for final
  panel scoring after any future train-only selection.  No panel evaluation
  was run for this negative run because selection retained the canonical
  initial state.
