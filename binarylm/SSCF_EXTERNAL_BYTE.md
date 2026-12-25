# SSCF single-weight bit-first unified symbiotic architecture (canonical removed, ~300M distributed scale)

Status: canonical removed; one self-contained single-weight bit-first unified
architecture with fresh transformer-free NoTokenLM and ByTeLM feeders, a
bit-first core, orthogonal residual fusion, distributed sparse causal
hashed-context memories, and expanded causal retrieval/context-mixing memory.
Fresh from-noise -> mirroring -> corpus-bits training is preserved; no external
pretrained weights, no canonical branch, no transformer, no transformers
dependency, no vendored third-party architecture.

**Promoted true train-calib result: 1.366644 bits/byte**
(`[1.317810, 1.398004, 1.413890, 1.336871]`), improved from 1.421032
(previous promoted v8) and 1.450559 (earlier backup).

This is still an honest blocker for sub-1.0: gap **+0.366644 bits/byte**.
All claims are true bits/byte (BCE nats/byte divided by `ln(2)`).  The old
0.997596 result depended on canonical + ~520M pretrained external weights that
are lost and prohibited under the fresh/no-external constraints.  All final
training/verification/promotion was done on the required A6000 GPU; the
separate GPU briefly created before the user's A6000-only constraint was
deleted immediately and no final artifact depends on it.

## Architecture (`binarylm/bitfirst_unified.py`, format `sscf-bitfirst-unified-v5`)

Registered parameters in promoted checkpoint: **302,529,457** (`bit_core`
100,939,355, `notokenlm` 64,939,300, `bytelm` 63,627,297, `fusion`
73,023,505).  Active dense backbone remains ~37M; the rest are distributed
sparse hashed-context tables plus gated frontier parameters.

- **Unified corpus -> bits path**: raw bytes enter only through
  `bytes_to_bits_torch` / `bytes_to_bits_np` (uint8 -> MSB-first 8 bits); all
  components consume `[B,T,8]` bits; no tokenizer/byte embedding table.
- **BitFirstCore**: `d_model=1024`, 3 `BitFieldBlock`s, 8 heads x 64, SwiGLU
  2048, causal depthwise conv, exact chunkwise gated linear attention (no
  softmax attention/transformer), per-bit conditional head, sparse causal
  hashed-context memory with 4 orthogonalized hash views.
- **FreshNoTokenLM / FreshByTeLM**: fresh tokenless hierarchical patch-scale
  and dilated byte-level feeders, each with sparse causal hashed-context memory.
- **SymbioticFusionHead**: one-weight-set conditional bit head with core logits
  base, orthogonal residual from core/feeders, per-bit direct retrieval weights,
  per-bit core calibration, learned Bayesian probability-space mixture head
  (`bayes_weights`/`bayes_alpha`), persistent `retrieval_channel_mask`, per-bit
  final affine calibration (`final_scale`/`final_bias`), optional fusion sparse
  hash branch (bypassed in promoted checkpoint), and configurable omitted hash
  memory for warm-start expansions.
- **Checkpoint format**: single `sscf-bitfirst-unified-v5` payload, one
  `weights` state_dict + config/meta; legacy checkpoints migrate exactly.

### Implemented frontier modules and pilots

- **Muon** (`binarylm/muon.py`): Newton-Schulz orthogonalized momentum for
  dense 2D hidden matrices, integrated in `UnifiedOptimizer` with AdamW and
  SparseAdam (`--muon-lr`, `--muon-momentum`, `--muon-ns-steps`,
  `--fusion-adam-only`, `--adam-only`).  Muon pilots degraded train-calib and
  were not selected; promoted training used AdamW+SparseAdam.
- **Gated delta-rule memory** (`GatedDeltaMemory`, `_chunk_delta_rule`),
  **multi-hash orthogonal memory views**, **Householder orthogonal channel
  mixers**, **orthogonal low-rank MoE experts**, and shared-depth
  `refine_passes`: implemented with ReZero/zero-gate migration.  Enabling
  untrained branches degraded pilots (e.g. 1.459-1.464 vs 1.4506; refine
  passes=2 -> 1.477), so promoted checkpoint keeps them gated/bypassed.
- **Warmup-stable-decay** (`--wsd-schedule`, `--stable-frac`) added.
- **Bayesian/online fusion**: learned probability-space mixture head is part of
  fusion; causal prequential online mixer (`causal_bayesian_probability_mix`)
  is implemented and wired via evaluator `--online-bayes`; online tuning was
  neutral/small and is not used for the promoted score.
- **Exact suffix-array retrieval** (`binarylm/suffix_retrieval.py`, 540MB index
  built in ~93s): calibration coverage 40% at min-match 16 (max match 32 in the
  article); linear fusion improvement ~0.0014, not integrated.
- **Absolute-discounting context mixer** (`binarylm/context_mixing.py`):
  calibrated raw BPB 1.716-2.089 (worse than Witten-Bell dynamic 1.556), not
  integrated.  A local word-cache prototype was ~7.12 raw, not integrated.

## Frontier retrieval v7b (20 channels, integrated)

Clean train-only retrieval corpus `wiki.train.maskedpool.raw` zeroes all
16,384 pool query spans; calibration span `[17,500,000,17,508,192)` and 2MB
tail holdout excluded.  Clean v7b pool: 8 shards x 1024 rows (~8.4MB, 1025
bytes/row), 20 channels; calibration cache `retr_calib_v7b.npz`
(`[4,2048,20,8]`).

0-2 legacy char alpha1/alpha2 + word-bigram beta0.02.
3-5 extended-order Witten-Bell dynamic char channels (`-8*dist`, `-16*dist`,
fixed alpha4; alpha4 gated off by persistent mask).
6-9 hierarchical word n-gram prefix/bigram/trigram/fourgram (`(-4,-4,-2,-4)`,
K=16).
10-19 **causal in-stream adaptive PPM** channels: full extended-order adaptive
PPM with dynamic smoothing scales `-4,-8,-16,-2,-3,-6,-12`, plus short-order
`(1,2,3,4,6,8,12,16)` adaptive variants `-2,-4,-8`.  Calibration cache uses a
single causal 8192-byte stream matching evaluator flattening; pool rows use
their own causal prefix only (no calibration/panel data).  Adaptive stream
standalone raw BPB is ~3.17 (weak alone) but adds large complementary signal
when fused with neural core/corpus retrieval.

Raw channel BPBs on train-calib: legacy `[1.987,1.852,2.738]`; dynamic char
`[1.556,1.562,1.754]`; word tiers `[2.279,1.685,1.589,1.577]`.

## Training / selection / calibration

- Stage 1 from-noise mirroring then Stage 2 WikiText-103 train bits with
  calibration span and tail holdout excluded; bit-first conditional bits,
  unified primary BPB objective + core aux BPB + orthogonality regularizer,
  one component/optimizer/checkpoint; save only on strict improvement.
- Fusion-only v6 history: legacy 1.45056 -> expanded10 static 1.421032
  (per-bit affine calibrated).
- **Path 1 (stronger retrieval/front end)**:
  - v10 adaptive-3: 1.421032 -> 1.376380 (raw), 1.372952 (affine calibrated).
  - v13 expanded adaptive-10: -> 1.369073 raw, 1.368505 (affine).
  - v14 continuation: -> 1.367103 raw, **1.366644 (affine calibrated)**.
  - Linear ablation confirmed adaptive channels are essential: core+static10
    1.438; adding adaptive -> 1.380; zeroing adaptive from trained v10 ->
    1.438; zeroing fusion hash improved earlier stage by ~0.0017.
- **Path 2 (active dense scaling)**:
  - Warm-start depth expansion `scripts/upgrade_v9_depth.py` inserts cloned
    identity-initialized (zero ReZero gates) core blocks and omits dead fusion
    hash params: +2 blocks gives 5-layer 253,397,212-param model (~63M active
    dense) with exact source eval 1.372952; +5 blocks gives 8-layer
    288,906,094-param model (~90M active dense) exact source eval 1.421032.
  - A6000 5-layer full fine-tune pilot (300 steps) reached 1.38354 at best
    (core_bpb 1.65376, slight core gain but fused drift); backbone-only pilot
    at 200k bytes-per-step budget regressed fused/core and was stopped.  On
    A6000 (~38-40k bytes/s for 5-layer) scaling active dense capacity to a
    meaningful training horizon requires far more compute than available in
    this run; no depth-expanded model was promoted.
- Final per-bit affine calibration selected on train-calib only (`l2=1e-4`):
  `final_scale` `[0.810568,0.975274,1.023160,0.946802,0.951748,0.964222,
  0.902242,0.915305]`, `final_bias` `[0.720418,-0.046260,-0.312554,
  0.139917,0.087327,0.051144,0.147899,-0.010287]`; no backbone/fusion
  gradient training on train-calib.  Official panels remained closed.

## Promoted checkpoint

- Path: `/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt`
- Params: **302,529,457** (one self-contained weight set), size 1,210,210,271 bytes.
- SHA-256: `1390548129c3bada415aad3f01d966681682293e0a734bac613e727656d2dff1`
- Train-calib true BPB: **1.3666439056** (`[1.3178101778, 1.3980040550,
  1.4138900042, 1.3368711472]`), independent reload report `final_eval_v14_true.json`.
- Backups:
  - v8 1.421032 checkpoint
    `sscf_bitfirst_unified_v8_1421032.pt`, SHA-256
    `a789b1e9f32e8ed9b62d4d35de802a78e1713d0ffb72b5ed95062aac7d16d98a`.
  - earlier 1.450559 checkpoint `sscf_bitfirst_unified_prev14505585.pt`,
    SHA-256 `780fb2d383816945ecf65f90aa7718eac0f13c2a556362370388e139329d03f0`.

## Verification summary

- Local tests pass: byte->bits path; all fresh components/sparse memories;
  orthogonal init/training gradients; strict causal bits and prefix; retrieval
  mask; single-checkpoint schema; deterministic eval; expanded retrieval
  migration/padding; persistent channel-mask invariance; causal Bayesian mixer.
- No canonical, no external/vendored weights or architecture, no transformer,
  no `transformers` dependency in the active unified path.
