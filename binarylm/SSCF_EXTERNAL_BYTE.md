# SSCF single-weight bit-first unified symbiotic architecture (canonical removed, 300M distributed scale)

Status: canonical removed; single-weight bit-first unified architecture at
**299,830,170 parameters (~300M)** combining fresh transformer-free NoTokenLM
and ByTeLM feeders, bit-core-conditioned orthogonal residual fusion, distributed
sparse causal hashed-context memories, and a scaled 3-channel causal
char-context + word-bigram retrieval memory.  Trained from noise through
mirroring and then WikiText-103 bits.

**Important correction:** an earlier version of `evaluate_train_calib_bpb`
reported conditional-bit cross entropy in **nats/byte** without dividing by
`ln(2)`.  It is now fixed to report true **bits/byte**.  The real best
train-calib score of the promoted checkpoint is **1.450559 bits/byte**, not
sub-1.0.  This is an honest blocker: the fresh from-noise, no-external-weights
constraint has not yet reached the sub-1.0 target.

## Architecture (`binarylm/bitfirst_unified.py`, format `sscf-bitfirst-unified-v5`)

Total **299,830,170** parameters distributed across the whole system:

| Component | Params | Active dense stem | Sparse causal memory |
|---|---:|---:|---:|
| `BitFirstCore` | 98,497,082 | 34,488,873 | 8,000,000 x 8 = 64.0M |
| `FreshNoTokenLM` | 64,813,593 | 811,528 | 8,000,000 x 8 = 64.0M |
| `FreshByTeLM` | 63,501,590 | 1,099,525 | 7,800,000 x 8 = 62.4M |
| `SymbioticFusionHead` | 73,017,881 | 216,840 (+24 retrieval weights) | 9,100,000 x 8 = 72.8M |

- **Unified corpus -> bits ingestion**: raw bytes enter only through
  `bytes_to_bits_torch` / `bytes_to_bits_np` (uint8 -> MSB-first 8-bit stream);
  all components consume `[B,T,8]` bits; no tokenizer/byte embedding table.
- **BitFirstCore** (`d_model=1024`, 3 `BitFieldBlock`s, `n_heads=8`,
  `head_dim=64`, `mlp_hidden=2048`, `conv_kernel=5`, chunk 256): bit encoder +
  direct bits skip; gated causal depthwise conv + multi-head gated linear
  attention (chunkwise causal scan, no softmax attention/transformer) + SwiGLU
  MLP + ReZero gates; sparse causal hashed-context memory integrated into the
  core; `ConditionalBitHead` emits base conditional bit logits from causal
  hidden state and target prefix bits `< b` only.
- **FreshNoTokenLM** (`d_model=256`, local tokenless block, causal patch scales
  `(4,16)`, patch linear memories, `chunk=256`): fresh tokenless hierarchy, no
  upstream code/weights, no transformers; plus sparse causal hashed-context
  memory (`offsets (0,1,2,3,7,11,15)`).
- **FreshByTeLM** (`d_model=256`, byte-level multi-dilation block
  `(1,2,4,8)` + causal patch scale 8): fresh byte-level feeder plus sparse
  causal byte-suffix memory (`offsets 0..8`).
- **SymbioticFusionHead**: orthogonal-initialized projections + orthogonality
  decorrelation regularizer (`ortho_weight=0.2`); bit-core base logits plus
  residual from core/NoTokenLM/ByTeLM features, masked target prefix bits `< b`,
  bit position, core bit logit, retrieval channel bit logits, per-bit direct
  retrieval mixing weights (`retr_linear`, zero-init), and its own sparse causal
  fusion-context memory.  Core remains the base output; no feeder overrides the
  bit system.  Sparse memories use `sparse=True` embeddings + `SparseAdam`
  (`sparse_lr_mult=0.3`); dense params use AdamW.
- **Frontier causal retrieval memory** (nonparametric, frozen, full 540MB
  train-only WikiText corpus index excluding calibration span
  `[17,500,000,17,508,192)` and 2,000,000-byte tail holdout; strictly causal
  bit logits):
  - char-context memory orders `(2,4,6,8,10,12,16)` alpha 1.0 and alpha 2.0
  - word-bigram memory `word_K=16`, beta 0.02
  - clean retrieval training pool: **16.8MB** (`16,384` train-only rows x 1025
    bytes, 16 shards, ~1.6GB features), with all pool query spans zeroed from
    the retrieval corpus to remove self-leakage (previous 1MB pool did not
    exclude query spans and miscalibrated fusion).  25% of training rows use
    retrieval features (mask=1), others mask=0; calibration features cached.
- **One weight set**: one `BitFirstUnifiedLM`, one `state_dict`
  (`bit_core.*`, `notokenlm.*`, `bytelm.*`, `fusion.*`), one optimizer facade
  (AdamW dense + SparseAdam sparse), one primary conditional-bit BPB loss +
  core auxiliary BPB + orthogonality regularizer, one checkpoint.

## Training pipeline (`scripts/train_bitfirst_unified.py`)

1. Stage 1 from-noise mirroring: random bytes under `x_{t+1}=bit_reverse(x_t)`;
   all components jointly trained; achieved step 6, bit acc 0.964, exact 0.743.
2. Stage 2 corpus bits: WikiText-103 train bytes, calibration/holdout excluded,
   batch 16 x 1024, bf16, `torch.compile`, joint training with clean retrieval
   pool; ~55-67k bytes/s on A6000.  Also added optional train-only
   neighbor-article adaptation (tested; but overfit/worsened and was not kept).
3. Protocol: selection/eval only train-calib `train_calib__0..3` (contiguous
   4x2048, byte0 uniform prior, strict causal conditional bits), true bits/byte.

## Promoted new checkpoint and true result

- Checkpoint: `/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt`
  (one self-contained 1,199,384,083-byte weight set; SHA-256
  `780fb2d383816945ecf65f90aa7718eac0f13c2a556362370388e139329d03f0`).
- Parameters: **299,830,170**.
- **True train-calib conditional-bit BPB: 1.450559 bits/byte**
  (`[1.419351, 1.438987, 1.509860, 1.434035]`).
- Reload validation via `scripts/eval_bitfirst_unified.py` (with fixed true
  units): `1.4505585 bits/byte`; report
  `/home/ubuntu/work/final_eval_true.json`.
- Core-only true BPB on the same checkpoint: ~1.656 bits/byte (nats value
  1.1477 / ln2); fusion + clean retrieval improves to 1.4506.
- Honest gap: **+0.4506 bits/byte above the requested sub-1.0 target**.  The
  earlier 0.997596 pre-snapshot result depended on canonical plus 520M
  pretrained external NoTokenLM/bytelm weights, which were lost with the failed
  snapshot and are excluded by the fresh-implementation/no-external-weights
  requirement.  Reaching sub-1.0 from noise needs either substantially more
  active frontier modeling/compute (long multi-epoch training on faster GPU) or
  relaxing the no-external/pretrained constraint.

## Verification summary

- `binarylm/tests/test_bitfirst_unified.py`: byte->bits path; fresh components
  and sparse memories; orthogonal init; strict causality; retrieval mask=0;
  finite orthogonality loss and non-zero gradients into all components/tables;
  one-checkpoint schema guard; deterministic eval.
- No canonical, no vendored/external NoTokenLM/ByTeLM code or weights, no
  `transformers` dependency, no transformer in active unified path.
