# SSCF Lexical-Delta Lattice (research candidate, pre-training)

Status: **architecture candidate only**.  No trained checkpoint and no BPB
claim are included.  Canonical `binarylm/sscf_unified.py`,
`binarylm/sscf_unified.pt`, the frozen base checkpoint, optimizer history and
all evaluation panels are untouched.

## Why this branch exists

The canonical SSCF Unified v1 stack is the current production winner:

| panel | canonical BPB |
|---|---:|
| Wiki-clean | 1.2109 |
| Wiki-noise | 2.4936 |
| Dev-clean | 2.3434 |
| Dev-noise | 3.0637 |

The research trail on sidecars (PEMA, ETS, geometry, recursive, conditional,
symbiotic, residual memory, residual-transition, coalition arbitration,
context-conditioned and global-anchored arbitration, bit-first prior-gated
experts) has produced only `1e-4` to `1e-2` BPB movement.  The frozen 50M
trunk remains the dominant predictor.  Its recurring capacity is small
(544-wide 3-layer GRU with one 64x64 fast-weight associative memory), its
hash context signatures cover short byte offsets, and its lexical identity is
only implicit in hashed byte tables.

To have a credible path from **1.21 to under 1.0 Wiki-clean BPB**, the next
candidate must change the representational architecture rather than add
another scalar sidecar.

## Architecture

`binarylm/sscf_lattice.py` defines `LexicalDeltaLattice`, a causal,
non-transformer byte model with three new representational layers:

1. **Streaming lexical state machine** (`lexical_stream_ids`):
   - tracks a rolling hash of the current word prefix, the previous completed
     word hash and the current token length;
   - resets on non-word delimiters while preserving the completed word;
   - emits table indices for three lexical embedding tables;
   - is strictly causal and supports chunk-by-chunk state carry.

2. **Multi-scale gated causal convolution** (`CausalMultiScaleConv`):
   - parallel depthwise kernels at dilations `(1, 2, 4, 8)` (configurable);
   - carried left history for exact streaming;
   - gated SiLU residual projection.

3. **Multi-head chunked gated delta-rule memory** (`CausalDeltaMemory`):
   - projections to multiple heads, normalized keys/queries, learned decay and
     beta, and the canonical exact chunked delta-rule recurrence;
   - carried matrix state across chunks;
   - residual output scale initialized conservatively.

The default configuration is **101,784,456 parameters** (1024 hidden x 8 layers,
16 delta-memory heads x 64, lexical tables 262144 x 112), making this a genuine
100M-class trunk rather than the 50M-class canonical base.  Smaller configs are
available for CPU contract tests and matched scaling controls.  Output is the
usual 256-way next byte distribution; canonical bit-level scoring applies the
existing causal byte-to-conditional-bit conversion, which is unchanged.

## Causal/streaming contract

- An output at position `t` depends only on observed bytes at positions `<= t`
  and predicts byte `t + 1`.
- Changing a future byte cannot change earlier logits; tested for both the
  byte stack and lexical state.
- Splitting a sequence into arbitrary chunks and carrying the returned state
  matches full-sequence forward within floating-point tolerance; tested for
  convolution, delta memory and the full lattice.
- The module only reads the canonical `delta_rule_chunked` primitive from
  `binarylm/sscf_unified.py`; it never mutates canonical files or weights.

## Training and promotion protocol (not yet run)

1. CPU contract preflight: `python -m pytest -q binarylm/tests/test_sscf_lattice.py`.
2. Train only on `wiki.train.raw`, excluding the calibration span
   `[17,500,000, 17,508,192)` bytes, and select checkpoints on a disjoint
   train-only holdout.  Never select or tune on Wiki-valid or Dev panels.
3. Save a separate candidate checkpoint with config, data span hash,
   checkpoint hash and deterministic streaming parity metadata.
4. Evaluate the canonical four panels only after selection.  Promotion gate:
   - Wiki-clean BPB **below 1.0**;
   - no regression on Wiki-noise, Dev-clean or Dev-noise;
   - causal future-perturbation and streaming-parity tests pass;
   - canonical `sscf_unified.py` / `.pt` and base checkpoint hashes unchanged.
5. Keep this branch draft/disposable; do not merge or promote on architecture
   alone.

## Immediate next compute bet

The most informative first GPU campaign is a matched 100M-class training run
on `wiki.train.raw` (excluding the calibration span) with a fixed train-only
holdout, compared against a parameter-matched ablation lacking the lexical
embeddings and against the frozen canonical base on the same train-only
holdout.  Only a candidate that clears the train-only gate and then the
four-panel gate proceeds to checkpoint promotion.  This branch makes no claim
that the candidate has reached or will reach sub-1.0 without that campaign.

## Updated unified 100M integration

`binarylm/sscf_unified.py` now exposes `SSCFUnifiedLatticeSystem`
(`FORMAT = "sscf-unified-100m-v1"`) as the updated unified architecture:

- keeps the canonical M3 feature contract (`X`, `rawn`, `zbase`, evidence
  mask), multi-timescale Bayesian router configuration, and warm/online bit
  experts unchanged;
- replaces the byte-distribution evidence path with the causal
  `LexicalDeltaLattice` trunk (102M-class) and its blockwise conditional-bit
  conversion (`wiki_bit_logits_from_segment`);
- inherits the same segment scoring and `score_m2_bundle` evaluation contract,
  so a lattice checkpoint can be scored directly against canonical panels;
- `make_unified_lattice_checkpoint(...)` builds a self-contained
  `sscf-unified-100m-v1` checkpoint from lattice weights plus the canonical M3
  warm vector; the original `SSCFUnifiedSystem` 50M class is unchanged.

The CLI `self-test` auto-detects the checkpoint format and dispatches to the
100M unified class when appropriate.  `binarylm/tests/test_sscf_unified_100m.py`
covers checkpoint round-trip, parameter count, causal bit-logit conversion,
`predict_bits`, and `score_segment`.
