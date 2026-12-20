# SSCF Unified Hybrid 100M — pretrained 50M + dense MoE residual

Status: **research candidate (updated unified model)**. Canonical master 50M
artifacts remain read-only; the 100M model is built on PR #26 and is trained
in a separate Kaggle dataset/kernel.

## Architecture

The published 50M SSCF stack (`sscf_unified.py` / `sscf_unified.pt` + frozen
`bytectx50m_v3c.pt`) was already trained on ~1GB of WikiText bytes, so throwing
away that capacity and training a sparse 100M table model from random weights
was the wrong allocation.  The updated unified 100M model keeps the entire
pretrained 50M canonical stack frozen and adds a **~49.25M-parameter dense
Mixture-of-Experts residual adapter**:

- causal multi-scale depthwise convolution (dilations 1, 2) on the frozen
  608-D base hidden state;
- input features = hidden state + frozen canonical byte logits (608 + 256);
- top-2 router over **32 dense MLP experts** (864 -> 800 -> 800 -> 256);
- zero-initialized final expert projections: at initialization the adapter
  contributes **exactly zero residual**, so the unified score starts at the
  canonical hybridized 50M result (Wiki-clean **1.210919829**), not at a random
  8 BPB;
- total served parameters: **99,920,632** = 50,673,080 pretrained canonical +
  49,247,552 dense adapter;
- training loss uses byte cross-entropy + small differentiable MoE load-balance
  auxiliary term; only adapter parameters receive gradients; canonical weights
  and source are untouched.

`SSCFUnifiedHybrid100MSystem` in `binarylm/sscf_unified.py` loads the
`sscf-unified-hybrid100m-v1` checkpoint, reconstructs the canonical 50M
component against `bytectx50m_v3c.pt`, mounts the adapter, and runs the same M3
feature contract, Bayesian router, `predict_bits`, `score_segment`, and
`score_m2_bundle` evaluation path.

## Training protocol

`scripts/train_sscf_hybrid100m.py` trains only on `wiki.train.raw` excluding
the canonical calibration span `[17,500,000, 17,508,192)`, selects on a fixed
2,097,152-byte train-only holdout, and opens Wiki-valid/Dev panels only once
after selection for the final unified four-panel report.

## Measured baseline

Canonical 50M hybridized system (unchanged): Wiki-clean 1.210919829,
Wiki-noise 2.493599272, Dev-clean 2.343416286, Dev-noise 3.063744793.

The 100M dense-residual training result is reported in the PR/comment and
Kaggle `shem42/nanlm-sscf-100m-ckpt`; no sub-1.0 claim is made before that
measurement.
