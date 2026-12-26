# SSCF single-weight bit-first unified symbiotic architecture (canonical removed, ~300M distributed scale)

Status: canonical removed; one self-contained single-weight bit-first unified
architecture with fresh transformer-free NoTokenLM and ByTeLM feeders, a
bit-first core, orthogonal residual fusion, distributed sparse causal
hashed-context memories, and expanded causal retrieval/context-mixing memory.
Fresh from-noise -> mirroring -> corpus-bits training is preserved; no external
pretrained weights, no canonical branch, no transformer, no transformers
dependency, no vendored third-party architecture.

**Promoted true train-calib result: 1.318030 bits/byte**
(`[1.267432, 1.362706, 1.359273, 1.282709]`), improved from 1.347408 (v20),
1.321912 (v29), 1.319504 (v32), 1.366644 (v14), 1.421032 (v8) and 1.450559
(early).

This is still an honest blocker for sub-1.0: gap **+0.318030 bits/byte**.
All claims are true bits/byte (BCE nats/byte divided by `ln(2)`).  The old
~0.94/0.91 external-hybrid numbers depended on prohibited/lost ~520M external
pretrained weights (NoTokenLM-Gen-5.5 + bytelm-local64), a canonical base, and
cached static warm features for fixed panels; they are not fresh unified
results (see "Why the old external ~0.94/0.91 result is not comparable").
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

## Promoted checkpoint (current; only checkpoint kept)

See the final "Promoted checkpoint (v32 ...)" section below for the single
current best checkpoint.  Older promoted checkpoints and backups were pruned
per instruction.

## Verification

- Local tests pass: byte->bits; fresh components/sparse memories; orthogonal
  init/gradients; strict causal bits/prefix; retrieval masks; single-checkpoint
  schema; deterministic eval; expanded retrieval migration/padding; persistent
  channel mask; causal online Bayes mixer; causal online context mixing front
  end (bit mixer, count-level corpus/local mixer, top-level online residual).

## Online context-mixing front end + v7d features (v21-v24)

A new causal online context-mixing stack was built and integrated directly in
the single unified module **`binarylm/bitfirst_unified.py`** (no separate
runtime files; A6000 only; train-calib selection only; panels never opened):

- **Unified online mixer (`scan_online_mixer` / `online_residual_mix` /
  `scan_corpus_local_mix` / `build_v7d_features`)**: PAQ-style bit-level AdaGrad logistic mixer
  over base logits plus local experts: 6 gapped/sparse byte contexts including
  lowercase, contiguous order-1/order-2 byte contexts, 4 bit-context count
  experts (orders 0..3), a longest-match continuation expert over up to 8
  recent candidates, and bias.  Mixer weights are selected by bit position and
  causal buckets (previous-byte class/parity/hash, match length/flag, prefix)
  with optional uniform-over-base initialization (kills the zero-logit cold
  start).  Standalone calibration raw BPB improved from old **1.47276** to
  **1.46444** (uniform base init, lr 0.09) and **1.44960** when 12 count-level
  corpus+local channels are supplied as base experts (class buckets, lr 0.04).
- **Count-level corpus/local mixer (`scan_corpus_local_mix`)**: context mixer combining
  exact train-corpus next-byte counts (masked pool corpus; calib span + 2MB
  holdout excluded) with strictly causal in-stream local counts at orders
  1..32 using Witten-Bell-style interpolation (4 local weights x 3 dynamic
  alpha scales).  Optimized sparse/dense C++ scanner expands the order
  recurrence into sparse contributions; strict calibration equivalence max
  abs diff 4.8e-7 vs the original implementation.  Raw best single channel
  1.54128.
- **Top-level residual mixer (`online_residual_mix`)**: strictly prequential AdaGrad
  logistic residual mixer over fused logit, bit-core logit and selected
  retrieval/local expert logits, indexed by bit position x previous-byte class
  (5 classes); initialized to identity on the fused logit, reset per stream,
  no persisted parameters.  On v21 logits it improved 1.34394 -> 1.33662.
- **v7d feature schema (40 channels)** on top of v7b's 20: +12 count-local
  corpus/stream channels + 8 online-mixer channels (4 bucketed mixer modes +
  raw match/lowercase/order1/order2 experts).  Hard-pool v7d = same train-only
  hard25 selection (3,072 rows, 3.15MB); calibration cache
  `retr_calib_v7d.npz` uses one flat 8192-byte causal stream for adaptive /
  count-local / online-mixer channels and per-segment static scans (matching
  v7b cache semantics).  `binarylm.bitfirst_unified.build_v7d_features`
  rebuilds all 40 channels deterministically and was verified **bit-identical (max abs diff 0.0)** to
  the cached calibration tensors, making the promoted checkpoint
  self-contained/reproducible without cached features.

### Progression (train-calib true BPB, bits/byte)

- v20 promoted wide joint baseline: **1.347408** (302,862,265 params).
- v21 v7c online-mixer fusion-only (R25): **1.343944** (600 steps).
- v22 v7c joint fine-tune (R25): **1.343197** (300 steps).
- v23 v7d fusion-only (R40): **1.341786** (800 steps; params 302,865,145).
- v24 v7d joint fine-tune (R40): **1.341099** training eval (reloaded base
  **1.341111**); with promoted causal top-level online residual mixer
  (masked to v7b20 + raw local experts 36..39, lr 0.015, 5 class buckets):
  **1.3339989185**; segments `[1.287975, 1.376170, 1.376184, 1.295667]`.
  The residual improves the reloaded base by **0.007112 bits/byte** and
  lowers the promoted v20 score by **0.013409 bits/byte**.  Excluding localmix
  (20..31) and neural mixer-mode (32..35) channels from the top-level residual
  was selected on train-calib because the base fusion already consumes them;
  the residual's channel mask/lr/buckets are stored in checkpoint meta under
  `eval_postprocess` and applied automatically by
  `scripts/eval_bitfirst_unified.py`.

## Temporal retrieval fusion architecture refinement (v25-v34)

The fusion head was upgraded again entirely inside
`binarylm/bitfirst_unified.py` with a **causal bit-time temporal retrieval
encoder** (`TemporalRetrievalBlock` + `SymbioticFusionHead._temporal_features`):

- Flattens the 8 conditional bits of every byte into a strictly causal
  byte-major bit-time sequence (`step=(t,b)` precedes `(t,b+1)`), and builds
  per-bit features from masked retrieval channel logits, core logit, mask,
  target prefix bits `< b` (zeroed beyond `b`), and channel summary statistics
  (mean/std/max/min).  No future bit or future-byte retrieval logits are
  visible; `target bit b` independence and future causality verified.
- **Short-range stage**: dim 96, 2 causal dilated depthwise-conv + SwiGLU
  blocks with dilations `[1,2,4,8,16,32]` bits, ReZero gates initialized at 0.
- **Long-range stage**: optional 2 further blocks with dilations
  `[64,128,256,512,1024]` bits (zero-impact initialized, added by v26).
- **Side channels**: zero-initialized projections of the observed input byte
  bits and the fusion hidden state into the temporal encoder, broadcast across
  the byte's 8 bit-time steps (added by v27).
- Temporal state is fused via zero-initialized per-bit projections into the
  fusion hidden (`temp_h_proj`), a bounded residual (`temp_out`), and a masked
  softmax attention mixture over core + retrieval logits (`temp_attn` /
  `temp_attn_scale`).  At initialization the branch is exactly zero-impact:
  loading a pre-temporal checkpoint reproduces its logits bit-for-bit
  (parity maxdiff 0.0 on GPU/CPU tests).
- **Parallel wide temporal branch (v29)**: optional dim-192 branch (2 short
  blocks `[1..32]` + 2 long blocks `[64..2048]` bits) with extra per-channel
  probability features (`sigmoid(retr)`) and its own zero-initialized
  input/hidden side projections and fusion/attention readouts.  All wide
  params are zero-impact at initialization (parity maxdiff 0.0).
- **Dead-parameter pruning (v29)**: the unused fusion sparse hash table
  (`fusion.hash_mem`, `hash_proj`, `alpha_hash`: **72,804,113 params**) was
  removed from the model with exact logit parity; total params dropped from
  303,652,217 to **233,831,944** while active fusion capacity increased from
  ~0.79M temporal to ~4.33M active fusion params (wide branch 2,983,840).
- All parameters remain in the one unified `state_dict` and one checkpoint
  schema.

### v25-v29 progression (train-calib true BPB, bits/byte)

- v25 short temporal encoder from v24 (fusion-only, lr 4e-5, 800 steps):
  base **1.332316** training eval (reloaded **1.332323**); with prior residual
  mask **1.327712**.  Gain over v24 base **0.00878**.
- v26 + long-range stage from v25 (600 steps, lr 3e-5): base **1.329108**
  (best step 400; later steps slightly worse, best retained).
- v27 + input-byte/hidden side channels from v26 (500 steps, lr 3e-5): base
  **1.327214** training eval (reloaded **1.327221**); with tuned causal
  residual mixer (mask = static channels 0..9 with channel 5 off + raw local
  experts 36..39, lr 0.015, 5 class buckets): **1.3235619068**; segments
  `[1.275118, 1.367813, 1.364670, 1.286648]`.
- v28 joint fine-tune from v27 degraded (step 300 1.327681) and was rejected;
  v24/v27 residual mask tuning selected static+raw4 (excluding adaptive
  10..19, localmix 20..31, and neural mixer modes 32..35) on train-calib.
- Gain of v27 base over v24 base: **0.01388**; promoted v27 residual score
  lowers v24 promoted score by **0.010437** and v20 by **0.023846**.
- v29 parallel wide temporal (dim192, long dilation to 2048) from v27 with
  dead fusion hash pruned (fusion-only, 600-step schedule, best step 400,
  lr 3e-5): base **1.3249886** reloaded (**1.3249848** training eval);
  with static+raw4 causal residual (lr 0.015): **1.3219115734**; segments
  `[1.273394, 1.365867, 1.362314, 1.286071]`.  This is a further **0.002230**
  base / **0.001650** residual gain over promoted v27 while reducing total
  params by **69,820,273**.
- v30 active-capacity expansion pilot: warm-start depth to 8 core layers + 2
  NoTokenLM/2 ByTeLM layers + frontier delta-memory/MoE active (294,702,736
  params, ~60M extra dense active capacity, identity-init parity 0.0).
  Backbone-only training on raw corpus + hard25 at lr1e-4 degraded
  train-calib (step 100: 1.341673, core_bpb 1.6695); rejected. Dense depth
  dumping into the small hard-pool fine-tune regime causes forgetting;
  backbone scaling needs longer, carefully regularized full-corpus training.
- v32 expanded-memory pool: built train-only top-50% **hard50 v7d** pool
  (6,144 rows, 6.3MB, 40-channel causal schema; `scripts/build_v7d_hard50.py`)
  and continued fusion-only training from v29 (best step 500): base
  **1.322311** training / **1.322314** reloaded, with causal residual
  **1.3195041418**; segments `[1.268940, 1.363988, 1.361022, 1.284066]`.
  Gain over promoted v29: base **0.002671**, residual **0.002407**.
- **Ultra long-context neural memory branch (zero-impact)**: added a third
  parallel causal bit-time branch inside `SymbioticFusionHead`
  (`temp_ultra_*`): dim **256**, 2 `TemporalRetrievalBlock`s with geometric
  long dilations `[1,4,16,64,256,1024,2048,4096]` bits, **causal window
  memory averages** at `[64,256,1024,4096]` bits via cumsum, extra per-channel
  probability features, and zero-initialized input/hidden side projections,
  fusion/attention readouts (3,574,876 new active params; total 237,406,820).
  Initialization parity exact; bit/future causality verified.
- **Full clean-pool v7d memory built**: batched builder
  `scripts/build_v7d_full_clean.py` produced all **12 shards x 1,024 = 12,288
  rows** with 40 channels (16GB).  Uniform full-pool training from v32 (v33)
  degraded train-calib at step 100/200 (1.3283/1.3273 vs 1.3223), confirming
  easy-row dilution; rejected.  Hard50 preserves the hard distribution.
- **v34 ultra branch on hard50** from v32 (fusion-only, 500 steps, lr 3e-5):
  base **1.320234** training / **1.320242** reloaded; with causal residual
  **1.3180298805**; segments `[1.267432, 1.362706, 1.359273, 1.282709]`.
  Gain over v32: base **0.002077**, residual **0.001474**.  Lower-lr
  continuation v35 (step 100: 1.320251) did not beat v34 and was stopped.
- **Fresh dense long-context neural branch (v37-v43)**: added a genuinely
  dense fresh byte-stream branch in `binarylm/bitfirst_unified.py`:
  `DenseLongContextBranch` = width **768**, **8** `DenseLongBlock`s
  (causal depthwise conv k=5 + chunked **GatedLinearAttention** + SwiGLU
  hidden 1792, each ReZero-gated with no inactive frontier/delta/MoE code),
  fresh conditional-bit head (hid 256), and fused residual output.  Dense
  branch parameters **59,188,322**; total **296,595,142** (~300M).  Hidden
  mode used a zero-init output projection; logit-residual mode gates
  `out_alpha * ConditionalBitHead(hidden, target_prefix)` with a zero-init
  `res_gate` and a nonzero fresh head, giving exact zero-impact parity while
  keeping `d(loss)/d(gate)` non-dead.  Bit-prefix/future causality and parity
  verified locally.
- **Speed-optimized training paths**: added full-corpus branch-LM path and
  cached-frozen-base-logit residual path plus conditional dropout.  Measured
  A6000 throughput: dense branch LM **~60.9k bytes/s**, cached residual
  **~55-60k bytes/s**, online base-forward residual **~34k bytes/s**, versus
  ~7.4k bytes/s for the earlier hidden-injection full path; base-logit cache
  for 6,144 hard50 rows built in 96s (12,288 full-clean rows in 192s).
  Eval cadence used train-calib only throughout.
- **v37/v38/v39 hidden-residual rejection**: injecting the dense branch into
  bit-core hidden space (`h_core += h_res`) while base/fusion were frozen
  degraded train-calib (v37 step100 **1.332963** raw+hard25; v38 step100
  **1.321358** hard50; v39 core-only branch full-calib **1.321648** at step200
  and **1.324479** at step400 despite training core loss dropping).  Hidden
  space injection misaligned with frozen fusion and was removed from the
  promoted path.
- **v40 dense logit-residual branch**: pretrained the logit-mode dense branch
  alone on full train-only corpus streaming (2,500 steps x 32 x 1024 bytes =
  **81.92 MB**, lr 2e-4, bf16, 60.9k bytes/s); branch standalone train-calib
  BPB improved from random to **1.8686068** (eval every 200 steps;
  exact full-model gate=0 parity preserved at **1.320234**).  Then aligned
  residual logits on hard50 with cached frozen base logits (branch gated,
  lr 1e-4, 3,600 planned): best step 300 base **1.3188428879**; it then
  overfitted (step400 1.319652, step700 1.322210) and was stopped; exhausted
  best preserved.  With causal online residual: **1.316850662**.
- **v41 full-clean-pool residual rejection**: continuing residual training on
  all 12,288 clean-pool rows with cached base logits, dropout 0.15, lr 5e-5
  degraded immediately (step100 **1.31945**, step400 **1.31929**, step500
  **1.31944** vs v40 1.318843); rejected.
- **v42 dropout-regularized hard50 residual (promoted)**: from the v40
  full-corpus pretrain checkpoint, residual training on hard50 cached base
  logits with branch residual dropout **0.15**, lr **5e-5**, wd 0.05, best
  step 400: base **1.3184293509** training / **1.3184372187** reloaded;
  with causal online residual **1.3166590929**; segments `[1.264668, 1.362031,
  1.358882, 1.281054]`.  Reloaded base gain over promoted v34 base:
  **0.001805 bits/byte**; promoted online-residual gain: **0.001371**.
  Continuation v43 (dropout 0.25, lr 2e-5) degraded at step100/200
  (**1.320140 / 1.322406**) and was rejected.
- **Honest remaining gap**: promoted **1.316659 bits/byte** is still
  **+0.316659** above 1.0; dense branch saw ~82MB full-corpus pretrain plus
  ~13MB residual alignment, far below multi-GB pretraining scale, and core
  dense BPB remains ~1.6475.  No sparse lookup table was added in v37-v43.

## Why the old external ~0.94/0.91 result is not comparable

Earlier `sscf-unified-external-byte-v1` reports (`external_unified_v5_verified_report.json`,
`full_v5_mix_rebuilt_report.json`) scored **wiki_valid_clean 0.9391–0.9397**
and **train_calib mean 1.0544–1.0549** (some individual FineWeb segments
~0.89–0.91; FineWeb means ~1.10–1.23). Those 570.8M-parameter checkpoints were
NOT the fresh unified model:

- 520.1M params were two **external pretrained backbones** (NoTokenLM-Gen-5.5
  168.9M + bytelm-local64-350m ~351M) with multiple fine-tuned/entropy views;
  the old canonical SSCF path was 50.7M more. Both external weights are now
  prohibited and lost.
- They used an **M3 static warm feature expert** and cached fusion features for
  the fixed Wiki/dev panels; the FineWeb eval caveat explicitly notes those are
  not reconstructable for arbitrary segments.
- They used a Bayesian tier router over multiple external neural views and
  fusion experts; evaluation panels/segments were fixed known streams.

The current fresh unified architecture (v42) is **296,595,142** all-fresh
params: 237.4M base bit-first core/feeders/fusion plus a **59,188,322**-param
dense long-context byte branch (768x8 GLA/conv/SwiGLU + conditional-bit head,
logit residual with zero-init gate), trained from noise with no external
weights and no canonical branch.  The base checkpoint (v34) was kept frozen;
the dense branch was pretrained on 81.92MB of full-corpus streaming and then
residual-aligned on the hard50 v7d 6,144-row train-only pool.  Its main
missing pieces are:
(1) far more full-corpus dense pretraining — `core_bpb` is still ~1.6475 and
the branch alone reaches 1.8686 standalone after only 82MB, while old
external raw neural views were ~1.1–1.2;
(2) multi-view neural expert diversity and calibrated router over them;
(3) cached/static warm panel priors (not reproducible causally, intentionally
dropped); and (4) longer regularized training with more diverse residual
data (hard50 overfits after ~300-400 residual steps; full-clean dilution
degraded).  Closing the remaining gap honestly requires scaling fresh dense
backbone training on the full 516MB train-only corpus many times over —
not reinstating the old external weights or sparse lookup tables.

## Promoted checkpoint (v42 dense logit-residual + full-corpus pretrain)

- Path: `/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt`
- Version: `v42-dense-logit-residual-1316659`; params **296,595,142**
  (`bit_core` 100,939,355 + `notokenlm` 64,939,300 + `bytelm` 63,627,297 +
  `fusion` 7,900,868 + dense `long_branch` 59,188,322);
  file size **1,186,655,986 bytes**.
- SHA-256: `d254a6fc51b4151220056d19c9d8691bee0e209c508ba08a47ee2aaa3aca7ad2`
- Base fused BPB (no residual): **1.3184372187** reloaded / **1.3184293509**
  training eval; segments `[1.265517, 1.364128, 1.359302, 1.284801]`.
- Promoted BPB (with causal online residual): **1.3166590929** (`[1.2646685,
  1.3620310, 1.3588824, 1.2810543]`), report `final_eval_v42_true.json`;
  base report `eval_v42_base.json`.
- Dense branch config: width 768, 8 layers, 8 heads x 64, SwiGLU hidden 1792,
  conv k=5, GLA chunk 256, conditional-bit head hid 256, dropout 0.15,
  logit-residual gate -0.0150639; mode logits (zero-impact parity at init).
- Backups: **pruned per instruction** — only the single current best
  checkpoint `sscf_bitfirst_unified.pt` is kept; all older checkpoint copies
  and old snapshots were removed.
- `eval_postprocess` checkpoint meta stores `online_residual=True`,
  `lr=0.015`, `buckets=5`, and the 40-channel residual mask
  (`[1]*5,0,[1]*4` at 0..9, zeros 10..35, ones 36..39); auto-selected v7d
  calibration cache is `/home/ubuntu/work/retr_calib_v7d.npz`; if the cache is
  absent the evaluator rebuilds exact v7d features via
  `binarylm.bitfirst_unified.build_v7d_features`.  End-to-end evaluation with
  a fresh cache path previously reproduced the cached result exactly
  (`final_eval_v24_nocache.json`), and the v7d builder is unchanged.
