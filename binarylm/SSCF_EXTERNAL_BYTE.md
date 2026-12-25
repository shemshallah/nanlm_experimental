# SSCF single-weight bit-first unified symbiotic architecture (canonical removed, ~300M distributed scale)

Status: canonical removed; one self-contained single-weight bit-first unified
architecture with fresh transformer-free NoTokenLM and ByTeLM feeders, a
bit-first core, orthogonal residual fusion, distributed sparse causal
hashed-context memories, and expanded causal retrieval/context-mixing memory.
Fresh from-noise -> mirroring -> corpus-bits training is preserved; no external
pretrained weights, no canonical branch, no transformer, no transformers
dependency, no vendored third-party architecture.

**Promoted true train-calib result: 1.347408 bits/byte**
(`[1.300853, 1.385928, 1.388584, 1.314267]`), improved from 1.366644
(previous promoted v14), 1.421032 (v8) and 1.450559 (early backup).

This is still an honest blocker for sub-1.0: gap **+0.347408 bits/byte**.
All claims are true bits/byte (BCE nats/byte divided by `ln(2)`).  The old
0.997596 pre-snapshot result depended on canonical + ~520M pretrained external
weights that are lost and prohibited under the fresh/no-external constraints.
All promoted training/verification used only the A6000.

## Architecture (`binarylm/bitfirst_unified.py`, format `sscf-bitfirst-unified-v5`)

Promoted checkpoint: **302,862,265 parameters** (`bit_core` 100,939,355,
`notokenlm` 64,939,300, `bytelm` 63,627,297, `fusion` 73,356,313).  Active
dense backbone ~37M plus widened fusion residual; rest are distributed sparse
hashed-context tables and gated frontier parameters.

- **Unified bytes -> bits path**: raw bytes enter only through
  `bytes_to_bits_torch` / `bytes_to_bits_np`; all components consume `[B,T,8]`
  MSB-first bits; no tokenizer/byte embedding table.
- **BitFirstCore**: d_model=1024, 3 `BitFieldBlock`s, 8 heads x 64, SwiGLU
  2048, causal depthwise conv, exact chunkwise gated linear attention (no
  softmax attention/transformer), conditional per-bit head, sparse causal
  hashed-context memory with 4 orthogonalized hash views.
- **FreshNoTokenLM / FreshByTeLM**: fresh tokenless hierarchical patch-scale
  and dilated byte-level feeders with sparse causal hashed context memory.
- **SymbioticFusionHead**: core_logits base + orthogonal residual projections
  from core/feeders, per-bit direct retrieval weights, per-bit core calibration,
  learned Bayesian probability-space head, persistent `retrieval_channel_mask`,
  per-bit final affine calibration, optional fusion sparse hash branch
  (bypassed here), and now an optional **wide residual fusion MLP**
  (`--fusion-wide-hid`; zero-impact migration init).  Promoted model uses
  `fusion_wide_hid=512` (+333,808 fusion params, ~0.33M active dense).
- **Checkpoint format**: one `sscf-bitfirst-unified-v5` payload with one
  `weights` state_dict + config/meta; legacy checkpoints migrate exactly.

### Frontier features implemented / trialed

- **Muon** (`binarylm/muon.py`) integrated with AdamW/SparseAdam; pilots
  degraded score so promoted training uses AdamW+SparseAdam.
- **Gated delta-rule memory**, **multi-hash orthogonal memory views**,
  **Householder orthogonal channel mixers**, **orthogonal low-rank MoE
  experts**, shared-depth `refine_passes`: implemented with ReZero/zero-gate
  migration; untrained pilots degraded (e.g. 1.459-1.464 vs 1.4506; refine=2
  -> 1.477), so kept gated/bypassed.
- **Warmup-stable-decay** CLI schedule added.
- **Bayesian/online fusion**: learned probability-space head integrated;
  causal online prequential mixer wired via evaluator `--online-bayes`; online
  tuning was neutral/small and not used for promoted score.
- **Exact suffix-array long-context retrieval** (`binarylm/suffix_retrieval.py`):
  index built in ~93s; 40% coverage at min-match16 (max match32 on calib);
  linear fusion gain ~0.0014; not integrated.
- **Absolute-discounting context mixer** (`context_mixing.py`): raw 1.716-2.089
  worse than Witten-Bell dynamic 1.556; not integrated.  **PPM exclusion local
  scanner** tested raw 3.348 (D=0, Method C) vs current adaptive 3.171; not
  integrated.  **Local word cache** raw ~7.12; not integrated.

## Frontier retrieval v7b (20 channels, integrated)

`wiki.train.maskedpool.raw` zeroes all 16,384 original pool query spans;
calibration span `[17,500,000,17,508,192)` and 2MB tail holdout excluded.
Clean pool v7b: **12 shards x 1024 rows = 12,288 rows (~12.6MB, 1025 bytes/row)**
with exact 20-channel schema (shards0-7 original offsets0..8191; shards8-11
built from offsets8192..12287; static channels verified bit-exact against
existing shards).  Calibration cache `retr_calib_v7b.npz` shape `[4,2048,20,8]`.

0-2 legacy char alpha1/alpha2 + word-bigram beta0.02.
3-5 extended-order Witten-Bell dynamic char channels (-8*dist, -16*dist, alpha4
gated off by persistent mask).
6-9 hierarchical word n-gram prefix/bigram/trigram/fourgram ((-4,-4,-2,-4),K=16).
10-19 **causal in-stream adaptive PPM** channels: full extended-order dynamic
smoothing -4,-8,-16,-2,-3,-6,-12 plus short-order (1,2,3,4,6,8,12,16)
adaptive variants -2,-4,-8.  Calibration uses a causal 8192-byte stream; pool
rows use only their own row prefix (no calibration/panel data).

Raw train-calib channel BPBs: legacy `[1.987,1.852,2.738]`; dynamic char
`[1.556,1.562,1.754]`; word tiers `[2.279,1.685,1.589,1.577]`.

## Training / path-1 and path-2 findings

- **Path 1 — stronger retrieval + mixer**:
  - v14 adaptive-10 (A6000): 1.421032 -> 1.369073 raw -> 1.366644 calibrated.
  - **Hard-row clean-pool selection** (`scripts/build_hard_pool.py`): rank
    pool rows by raw static-retrieval BPB and select harder train-only rows
    (top50%: 6,144 rows; top25%: 3,072 rows; top10%: 1,229 rows).
  - **Wide residual fusion** trained on hard pools:
    - v15 wide512 + hard50 -> 1.354630 (raw; affine refit overfit, kept raw).
    - v17 hard25 continuation -> 1.351796.
    - v18 hard10 continuation -> 1.350740.
- **Path 2 — active backbone joint fine-tune** (v19/v20):
  - Joint full-model fine-tune of v18 wide model on hard25 pool (lr 5e-6 ->
    3e-6, AdamW+SparseAdam, retrieval mask=1) improved **both** core and
    fusion: core_bpb 1.65536 -> 1.6473, fused 1.35074 -> 1.34873 -> **1.347408**
    at step 600.
  - Warm-start depth expansion (`scripts/upgrade_v9_depth.py`) implemented
    cloned zero-gate extra blocks and optional slow-decay GLA biases:
    5-layer 253.4M total (~63M active) and 8-layer 288.9M total (~90M active)
    exact-init parity.  A6000 depth pilots did not beat promoted score
    (5-layer full 300 steps 1.38354; backbone-only pilot regressed) and were
    not promoted; meaningful deeper active training needs much longer A6000
    compute.
- **Calibration/protocol**: final promoted checkpoint is raw fine-tuned output
  (its existing per-bit affine remained best; re-fitting on train-calib
  worsened and was rejected).  Official panels were never opened.  One
  A6000-only constraint was honored; a temporary bad host whose Thunder GPU
  capacity lease stuck was deleted and a fresh A6000 was restored from snapshot
  before all promoted runs.

## Promoted checkpoint

- Path: `/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt`
- Params: **302,862,265**; size 1,211,542,827 bytes.
- SHA-256: `453f77520f2896950d19d558c250de8bb11d3169b1c908e4cc04eef3c3d53aa6`
- Train-calib true BPB: **1.3474080563** (`[1.3008526564, 1.3859283924,
  1.3885841370, 1.3142669201]`), report `final_eval_v20_true.json`.
- Backups:
  - v14 1.366644: `sscf_bitfirst_unified_v14_1366644.pt`, SHA-256
    `1390548129c3bada415aad3f01d966681682293e0a734bac613e727656d2dff1`.
  - v8 1.421032: `sscf_bitfirst_unified_v8_1421032.pt`, SHA-256
    `a789b1e9f32e8ed9b62d4d35de802a78e1713d0ffb72b5ed95062aac7d16d98a`.
  - early 1.450559: `sscf_bitfirst_unified_prev14505585.pt`, SHA-256
    `780fb2d383816945ecf65f90aa7718eac0f13c2a556362370388e139329d03f0`.

## Verification

- Local tests pass: byte->bits; fresh components/sparse memories; orthogonal
  init/gradients; strict causal bits/prefix; retrieval masks; single-checkpoint
  schema; deterministic eval; expanded retrieval migration/padding; persistent
  channel mask; causal online Bayes mixer.
- No canonical, no external/vendored weights or architecture, no transformer,
  no `transformers` dependency in the active unified path.
