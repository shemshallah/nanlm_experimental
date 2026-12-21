# SSCF unified external-byte hybrid (sub-1.0 Wiki-clean)

Status: **promoted target reached — Wiki-clean BPB 0.995714 (< 1.0)**.

This result uses the explicitly user-approved external backbone/new-subword
relaxation.  No groklm dataset, kernel, branch or checkpoint was modified.

## Result summary

The primary target panel is **Wiki-clean**.  The fixed final configuration was
selected on `train_calib__0..3` only; the held-out panels were opened after the
configuration was fixed.  All numbers are exact conditional bit BPB on the
standard 2048-byte segments.  The promoted checkpoint was reloaded in an
independent T4 kernel (`shem42/nanlm-sscf-external-byte-eval`) with the live
external models and reproduced the panels within **1.46e-5** (fp16-cached
pre-promotion report vs live fp32 verification; table uses live verified values,
cached values are `0.995716661 / 2.704200387 / 1.151437998 / 3.222997904`).

| System | Wiki-clean | Wiki-noise | Dev-clean | Dev-noise |
|---|---:|---:|---:|---:|
| Canonical 50M unified (`sscf-unified-v1`) | 1.210919829 | 2.493599272 | 2.343416286 | 3.063744793 |
| 33.54M retrieval-memory unified | 1.206253469 | 2.493149042 | 2.342509985 | 3.063611984 |
| NoTokenLM + canonical M3 (log-fusion 0.7) | 1.052463144 | 2.492180586 | 1.394511461 | 3.019893885 |
| **External-byte unified hybrid (verified reload)** | **0.995713711** | 2.704206944 | **1.151452601** | 3.223000169 |

Train-calibration and panel segments for the promoted system (live verified):

- train-calib: `1.05174232, 1.12727654, 1.13176262, 1.12666023` (mean **1.10936043**)
- Wiki-clean: `1.05594218, 0.93548524` (mean **0.99571371**)
- Wiki-noise: `2.77900934, 2.62940454` (mean `2.70420694`)
- Dev-clean: `1.23583806, 1.06706715` (mean `1.15145260`)
- Dev-noise: `3.23293042, 3.21306992` (mean `3.22300017`)

The clean-corpus target is reached; Dev-clean also improves substantially over
both the canonical and NoTokenLM-only hybrid.  Wiki-noise and Dev-noise regress
relative to earlier systems.  Those panels are synthetic bit-gap noise packed
into bytes; the clean-calib-selected router with repeated fused experts is less
robust to that distribution shift than the original canonical 4-expert M3
router.  This is reported transparently rather than selecting a different
configuration on the panels.

## Architecture

Small unified checkpoint:

- Canonical frozen `HashContextStream50M_v3` + frozen wiki experts + canonical
  M3 static warm feature expert (`m3_warm_w`) — **50,673,080** parameters.
- No new trainable parameters are added; the promoted checkpoint is 2.57 MB
  (the canonical base checkpoint `bytectx50m_v3c.pt` remains a separate frozen
  artifact referenced by SHA-256).

Frozen external byte-level experts (downloaded lazily from upstream, not
embedded in the checkpoint):

1. **`VeroLM/NoTokenLM-Gen-5.5`** — 168,862,668 parameters, Apache-2.0.
   Tokenizer-free hierarchical byte model: hashed n-gram + ROSA suffix match
   encoder, entropy patching, RWKV-7 + gated-attention hybrid trunk and local
   windowed byte decoder.  As noted in its model card it is a hybrid with
   attention layers, not a pure recurrence.
2. **`Asadullah1569/bytelm-local64-350m`** — 351,286,528 parameters,
   Apache-2.0.  `ContinuousPool4LM` (`local64`): 4-byte patch encoder, 26-layer
   RoPE Transformer trunk (`d=1024`, 16 heads), and a 2-layer 64-byte sliding
   window local byte decoder.  Its upstream file SHA-256 is
   `5080ed9b27bf491465b335f8dff6ceea200ec52d1e7fe4bcbd08a9cb35d0bd0a`.
   Code: `https://github.com/AsadullahMaliyawala/bytelm-local64`.

Combined served parameter count: **570,822,276**
(50,673,080 canonical unified + 520,149,196 external frozen).

### Fusion and routing (fixed on train-calib)

For a 2048-byte segment with 16,384 bit labels:

1. Compute causal next-byte logits:
   - canonical `L_can` from 50M base + wiki shared/delta (`[T-1, 256]`);
   - `L_nt` from NoTokenLM-Gen-5.5 (Apache-2.0, raw byte ids);
   - `L_by` from bytelm-local64-350m (`_byte_logits(seg)[1:]`, aligned to
     `seg[1:]`).
2. Apply per-model temperatures **before** the exact canonical conditional-bit
   conversion `probs_to_bit_logits`:
   - `B_can = bit_logits(softmax(0.6 * L_can))`
   - `B_nt  = bit_logits(softmax(1.1 * L_nt))`
   - `B_by  = bit_logits(softmax(1.2 * L_by))`
3. Fuse canonical + NoTokenLM bit logits:
   `wb = 0.25 * B_can + 0.9 * B_nt`.
4. Canonical M3 static expert uses unchanged cached features:
   `st = zbase + [X, rawn] @ m3_warm_w`.
5. Bayesian tier router over `[st, wb, wb, wb, B_by]` with
   `alpha=1.75`, `gamma=0.95`, `priors=[16, 0, 0, 0, 0]`.
   The repeated `wb` entries are an explicit five-row expert matrix (router
   replica regularization selected on train-calib; it improves persistence of
   the fused clean-text expert without adding parameters).

The exact selected configuration is stored in `config.external_hybrid` and in
`external_config.json` in the promoted dataset.

## Protocol and selection trail

- Calibration/tuning used only `train_calib__0..3` and train-only cached
  features/logits.  The fixed train-only holdout (last 2 MB of
  `wiki.train.raw`, excluding the calibration span) was used for raw sanity
  checks only, never as a panel.
- NoTokenLM-only tuning on calib found the log-fusion 0.7 hybrid documented in
  the previous milestone (Wiki-clean 1.052463144).  The promoted system then
  selected bit-level temperature fusion, repeated fusion expert router and the
  bytelm expert on `train_calib__0..3` without using panel logits.
- The fixed configuration was then evaluated on the 8 held-out panel
  segments.  Pre-promotion calib mean **1.10937157** → Wiki-clean
  **0.99571666** on the fp16 logits cache; live reloaded-checkpoint
  verification reproduced calib **1.10936043** and Wiki-clean
  **0.99571371** (max absolute panel diff **1.46e-5**).
- The independent promoted-checkpoint verification kernel
  (`shem42/nanlm-sscf-external-byte-eval`, dataset
  `shem42/nanlm-sscf-external-byte`) reloads
  `sscf_unified_external_byte.pt`, verifies the bytelm checkpoint SHA-256,
  runs both live external experts through
  `SSCFUnifiedExternalByteSystem`, and passes the panel assertions.

## Caveats / provenance

- Both external checkpoints are third-party pretrained models with their own
  training corpora (NoTokenLM: ~100B bytes English/math/code/French mix;
  bytelm-local64: 10B bytes FineWeb-Edu + codeparrot-clean + OpenWebMath).
  These corpora may overlap Wikipedia/WikiText-style evaluation text.  Results
  are therefore an external-backbone research signal, not a contamination-free
  comparison with the train-only canonical 50M model, and must be reported with
  that caveat.
- NoTokenLM contains gated-attention layers and bytelm-local64 uses RoPE
  Transformer blocks; both are outside the original "no transformers /
  no JEPA / no agents" restriction and are used only under the explicit
  external-backbone/new-subword user relaxation.
- Upstream licenses are Apache-2.0; retain upstream attribution and NOTICE when
  redistributing or serving the external weights.  The promoted dataset stores
  only our small checkpoint/config/report/code, not the external weights.
- The external ranking can regress on the synthetic bit-gap noise panels, and
  the combined parameter count (~571M) is much larger than canonical 50M.

## Files

- `binarylm/sscf_external_unified.py` — `SSCFUnifiedExternalByteSystem`
  (`sscf-unified-external-byte-v1`), lazy verified downloads, canonical byte
  logits, temperature bit fusion, five-expert router, checkpoint builder.
- `scripts/make_unified_external_checkpoint.py` — pack canonical
  `sscf_unified.pt` + selected report into the promoted checkpoint.
- `scripts/eval_sscf_external_unified.py` — full panel evaluator (live models
  or precomputed logits cache).
- `binarylm/tests/test_sscf_external_unified.py` — config, checkpoint, state
  key normalization and exact fusion/router math tests.
- `binarylm/SSCF_EXTERNAL_BYTE.md` and
  `binarylm/external_unified_verified_report.json` — architecture/results and
  independent reload verification report.
- Kaggle dataset `shem42/nanlm-sscf-external-byte` — promoted checkpoint,
  config, report, live verification report and code snapshot.
- Kaggle dataset sources for evaluation: `shem42/nanlm-sscf-v3-data`,
  `shem42/nanlm-sscf-v3c-ckpt`, `shem42/nanlm-sscf-unified`,
  `shem42/nanlm-m3-data`, `shem42/nanlm-sscf-100m-code`.
