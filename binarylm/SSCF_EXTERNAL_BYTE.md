# SSCF single-weight bit-first unified symbiotic architecture (canonical removed, ~300M distributed scale)

Status: canonical removed; one self-contained single-weight bit-first unified
architecture (**302,528,017 parameters**) with fresh transformer-free NoTokenLM
and ByTeLM feeders, a bit-first core, orthogonal residual fusion, distributed
sparse causal hashed-context memories, and expanded causal retrieval channels.
Fresh from-noise -> mirroring -> corpus-bits training is preserved; no external
pretrained weights, no canonical branch, no transformer, no transformers
dependency, no vendored third-party architecture.

**Promoted true train-calib result: 1.421032 bits/byte**
(`[1.389592, 1.420802, 1.474415, 1.399320]`), improved from the previous
1.450559 bits/byte (segments `[1.419351, 1.438987, 1.509860, 1.434035]`;
old checkpoint backup SHA-256 is recorded below).

This is still an honest blocker for the requested sub-1.0 target: gap
**+0.421032 bits/byte**.  All claims use true bits/byte (BCE nats/byte divided
by `ln(2)`); the historical 0.997596 result depended on canonical + ~520M
pretrained external weights that are lost and prohibited under the current
fresh/no-external constraints.

## Architecture (`binarylm/bitfirst_unified.py`, format `sscf-bitfirst-unified-v5`)

Registered parameters: **302,528,017** (`bit_core` 100,939,355,
`notokenlm` 64,939,300, `bytelm` 63,627,297, `fusion` 73,022,065).  The active
dense backbone is still ~37M; the rest are distributed sparse hashed-context
tables plus gated frontier parameters.

- **Unified corpus -> bits ingestion**: raw bytes enter only through
  `bytes_to_bits_torch` / `bytes_to_bits_np` (uint8 -> MSB-first 8-bit stream);
  all components consume `[B,T,8]` bits; no tokenizer/byte embedding table.
- **BitFirstCore**: `d_model=1024`, 3 `BitFieldBlock`s, 8 heads x 64,
  SwiGLU 2048, causal depthwise conv, exact chunkwise gated linear attention
  (no softmax attention/transformer), per-bit conditional head, sparse causal
  hashed-context memory with 4 orthogonalized hash views.
- **FreshNoTokenLM / FreshByTeLM**: fresh tokenless hierarchical patch-scale
  and dilated/byte-level feeders, each with sparse causal hashed-context memory;
  they feed the core-conditioned orthogonal residual fusion.
- **SymbioticFusionHead**: shared one-weight-set conditional bit head with
  core_logits base, residual from core/NoTokenLM/ByTeLM features, per-bit
  direct retrieval weights, per-bit core calibration, learned Bayesian
  probability-space mixture head (`bayes_weights`/`bayes_alpha`, zero-gate
  legacy-safe), persistent retrieval-channel mask, per-bit final affine
  calibration (`final_scale`/`final_bias`), and optional fusion sparse hash
  branch (bypassed in promoted checkpoint by train-calib ablation).
- **Checkpoint format**: one `sscf-bitfirst-unified-v5` payload with one
  `weights` state_dict and config/meta; legacy checkpoints still migrate
  exactly (new branches zero-gated/bypassed, retrieval channels padded).

### Frontier modules implemented and evaluated

- **Muon** (`binarylm/muon.py`): Newton-Schulz orthogonalized momentum
  optimizer for dense 2D hidden matrices, integrated in `UnifiedOptimizer`
  with AdamW/SparseAdam and CLI flags `--muon-lr`, `--muon-momentum`,
  `--muon-ns-steps`; also `--fusion-adam-only` and `--adam-only`.  Muon pilots
  from the legacy checkpoint degraded train-calib BPB, so the promoted
  fine-tune used AdamW+SparseAdam; Muon remains available and tested.
- **Gated delta-rule memory** (`GatedDeltaMemory`, `_chunk_delta_rule`):
  exact chunkwise causal delta rule branch in every block; frontier modules
  are gated by `alpha_delta`/`alpha` and can be bypassed on legacy weights
  (`use_frontier=false`).  Enabling untrained branches and fine-tuning pilots
  did not beat the promoted score (e.g. earlier 1.459-1.464 vs 1.4506), so the
  promoted checkpoint keeps them zero-gated/bypassed while preserving the
  parameters in the single checkpoint.
- **Multi-hash orthogonal memory views**, **Householder orthogonal channel
  mixers** (`OrthoHouseholderMix`), **orthogonal low-rank MoE experts**
  (`OrthogonalLoRAExperts`), and optional shared-depth `refine_passes` are
  implemented with migration-safe zero gates; untrained `refine_passes=2`
  worsened to 1.477 and was rejected.
- **Warmup-stable-decay** (`--wsd-schedule`, `--stable-frac`) added; cosine+WSD
  available alongside the primary BPB loss.
- **Bayesian/online fusion**: learned probability-space Bayesian mixture head
  is part of the fusion module; causal online prequential Bayesian mixer
  (`causal_bayesian_probability_mix`) is implemented and wired into the
  evaluator via `--online-bayes`.  Tuned online mixing gave ~neutral/small
  change (best 1.427956 vs 1.4280 on the pre-affine candidate), so final
  promoted score uses the learned head + static per-bit affine calibration.
- **Exact suffix-array retrieval** (`binarylm/suffix_retrieval.py`): builds a
  train-only zeroed-corpus suffix array and queries exact long matches with
  conditional bit logits.  Calibration pilot: 40% coverage with min length 16
  (max match 32 in the calibrated article), linear fusion improvement only
  ~0.0014 bits/byte; not integrated into final 10-channel retrieval to avoid
  large pool precomputation for marginal gain.  Index construction succeeds on
  the 540MB corpus (~93s).
- **In-stream adaptive PPM** (`scan_adaptive`): fixed dynamic Witten-Bell
  smoothing; calibration raw standalone BPB 4.47-5.1 (weak), not integrated.

## Frontier retrieval v6 (10 channels, integrated)

Clean train-only retrieval corpus `wiki.train.maskedpool.raw` has all 16,384
pool query spans zeroed; calibration span `[17,500,000,17,508,192)` and 2MB
tail holdout excluded.  Training pool v6 has 8 shards = 8,192 rows (~8.4MB,
1025 bytes/row); calibration cache `retr_calib_v6.npz` has 10 channels:

0. legacy char context alpha=1 (orders 2,4,6,8,10,12,16)
1. legacy char context alpha=2
2. legacy word-bigram beta=0.02
3. char Witten-Bell dynamic smoothing (`-8*dist`) extended orders
   `(1,2,3,4,5,6,8,10,12,16,24,32)`
4. char dynamic smoothing `-16*dist` extended orders
5. char fixed alpha=4 extended orders — **gated off** by promoted checkpoint's
   persistent `retrieval_channel_mask` (train-calib ablation improved BPB)
6. word hierarchical prefix
7. word hierarchical bigram
8. word hierarchical trigram
9. word hierarchical fourgram (model params `(-4,-4,-2,-4)`, K=16)

Calibration standalone raw channel BPBs: legacy `[1.987, 1.852, 2.738]`;
new char `[1.556, 1.562, 1.754]`; word tiers `[2.279, 1.685, 1.589, 1.577]`.
A clean-pool diagnostic confirms zeroed self spans and no query self-leak.

## Training / selection / calibration

- Stage 1 from-noise mirroring (random noise under byte bit-reversal) then
  Stage 2 WikiText-103 train bits, calibration span and tail holdout excluded.
  `bytes_to_bits_torch` is the only corpus->bits path.
- Primary loss is one unified conditional-bit BPB objective plus core
  auxiliary BPB and orthogonality decorrelation; one optimizer facade
  (Muon/AdamW/SparseAdam) and one checkpoint save only on strict improvement.
- v6 fusion-only fine-tuning from the legacy checkpoint (`--expand-retrieval-channels 10`,
  frozen core/feeders, clean 8MB pool, AdamW dense, sparse lr mult 0.05-0.1):
  trial1 1.45056 -> **1.43729**; lower-LR continuation on all 8 shards ->
  **1.433086**; fusion sparse hash gate ablation -> **1.427983**;
  post-hoc per-bit affine logit calibration selected on train-calib only
  (`l2=1e-4`) -> **1.421032**.
- Full-model continuation (`--adam-only`, lr 2e-5) worsened to ~1.440 and was
  stopped/not promoted; trial2 checkpoint remains best.
- Final per-bit affine calibration: `final_scale` `[0.7175, 1.0728, 1.0799,
  1.0098, 0.9970, 1.0792, 1.0179, 1.0177]`, `final_bias` `[-0.1671, -0.0436,
  -0.2154, 0.1190, 0.0524, 0.0280, 0.1863, -0.0302]`; no backbone/fusion
  gradient training on train-calib was performed.  All selection/tuning used
  train-calib only; official panels remain closed.
- Independent reload evaluation (`scripts/eval_bitfirst_unified.py` with
  `retr_calib_v6.npz`) reproduces **1.4210324 bits/byte**; earlier loader
  migration exactness verified (old 1.4505585 preserved when frontier/fusion
  extensions are zero/bypassed).

## Promoted checkpoint

- Path: `/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt`
- Size/params: **302,528,017** params; one self-contained weight set.
- SHA-256: `a789b1e9f32e8ed9b62d4d35de802a78e1713d0ffb72b5ed95062aac7d16d98a`
- Train-calib true BPB: **1.421032428741455** (`[1.3895924091, 1.4208015203,
  1.4744153023, 1.3993200064]`); report `final_eval_v8_true.json`.
- Backup of previous promoted checkpoint:
  `/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified_prev14505585.pt`,
  SHA-256 `780fb2d383816945ecf65f90aa7718eac0f13c2a556362370388e139329d03f0`,
  true BPB 1.4505585.

## Verification summary

- `binarylm/tests/test_bitfirst_unified.py`: byte->bits; fresh components and
  sparse memories; orthogonal init/training gradients; strict causal bits and
  prefix; retrieval mask; single-checkpoint schema; deterministic eval;
  expanded retrieval migration/padding; persistent channel-mask invariance;
  causal online Bayesian mixer.
- No canonical, no external/vendored weights or architecture, no transformer,
  no `transformers` dependency in the active unified path.
