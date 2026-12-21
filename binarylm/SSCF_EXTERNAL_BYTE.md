# SSCF unified external-byte hybrid (compute multipliers + train-only fine-tune)

Status: **promoted Wiki-clean BPB 0.957073808 (< 1.0)**.

This result uses the explicitly user-approved external backbone/new-subword
relaxation.  No groklm dataset, kernel, branch or checkpoint was modified.

## Result summary

The primary target panel is **Wiki-clean**.  The final configuration was
selected on `train_calib__0..3` only; the held-out panels were opened once after
the configuration was fixed.  All numbers are exact conditional bit BPB on the
standard 2048-byte segments.  The promoted checkpoint was loaded in a T4 kernel
(`shem42/nanlm-sscf-external-byte-eval-v2`) with the live fine-tuned and
external models; the table uses live verification values.

| System | Wiki-clean | Wiki-noise | Dev-clean | Dev-noise |
|---|---:|---:|---:|---:|
| Canonical 50M unified (`sscf-unified-v1`) | 1.210919829 | 2.493599272 | 2.343416286 | 3.063744793 |
| 33.54M retrieval-memory unified | 1.206253469 | 2.493149042 | 2.342509985 | 3.063611984 |
| NoTokenLM + canonical M3 (log-fusion 0.7) | 1.052463144 | 2.492180586 | 1.394511461 | 3.019893885 |
| External-byte v1 (theta compute views, no fine-tune) | 0.995713711 | 2.704206944 | 1.151452601 | 3.223000169 |
| **External-byte v2 (compute views + train-only fine-tune)** | **0.957073808** | 2.701457024 | 1.181342065 | 3.231317401 |

The promoted checkpoint was reloaded in a second independent T4 verification
kernel (`shem42/nanlm-sscf-external-byte-verify-v2`) with live external models;
all panel values reproduced with **max absolute diff 0.0**.

Train-calibration and panel segments for the promoted system (live verified):

- train-calib: `1.01098037, 1.08851385, 1.09579504, 1.07291508` (mean **1.06705108**)
- Wiki-clean: `1.01560950, 0.89853811` (mean **0.95707381**)
- Wiki-noise: `2.77403831, 2.62887573` (mean `2.70145702`)
- Dev-clean: `1.27075016, 1.09193397` (mean `1.18134207`)
- Dev-noise: `3.24299335, 3.21964145` (mean `3.23131740`)

Wiki-clean improves by **-0.03864** vs external-byte v1 and reaches the
sub-1.0 target with margin.  Wiki-noise is essentially unchanged (-0.00275);
Dev-clean and Dev-noise regress by +0.02989 / +0.00832 vs v1 (still far below
the canonical baseline).  No panel-driven re-selection was performed.

## Compute multipliers

### 1. Entropy-patching threshold (inference compute scaling)

NoTokenLM-Gen-5.5 is a tokenizer-free hierarchical model whose frozen entropy
patcher chooses patch boundaries.  Lowering `config.theta` at inference creates
more closed patches and therefore more trunk compute per byte.  On train-calib
raw byte BPB for the upstream model:

| theta | calib raw BPB | holdout raw BPB |
|---:|---:|---:|
| 2.4163 (upstream default) | 1.25568 | 1.25997 |
| 2.0 | 1.24291 | 1.24836 |
| 1.6 | 1.23955 | 1.24416 |
| 1.2 | 1.24001 | 1.24212 |
| 0.6 | 1.24374 | 1.25233 |

The same weights can be evaluated at multiple theta views and used as separate
router experts, adding diversity without adding parameters.  Bytelm-local64's
sliding local decoder window can similarly be varied at inference (window 48
slightly beat the trained 64 for calib, while 96+ degraded sharply).

### 2. Train-only full-parameter fine-tuning

`VeroLM/NoTokenLM-Gen-5.5` was fine-tuned for 2400 AdamW steps (batch 2 x 2048
bytes, lr 1e-5 cosine to 2e-6, warmup 30, grad clip 1.0, weight decay 0.01) on
raw bytes from the **train-only** prefix `[0, 17,500,000)` of `wiki.train.raw`.
That prefix excludes the calibration span `[17,500,000, 17,508,192)` and the
fixed 2 MB train-only holdout; no panel bytes were used.

Best checkpoint was step 2100, selected only on `train_calib__0..3` raw byte BPB:
**1.255680 → 1.129311** (holdout raw 1.25997 → ~1.073).  This is a full
168,862,668-parameter state dict saved as a separate 675,526,371-byte artifact
(`notokenlm_wiki_ft_best.pt`, SHA-256
`d08b7fab78a8f5d1b8a4f5534d01acffad3a65cafad6a8d6a225dbeb634c589f`).  After
fine-tuning, theta=1.8 gave calib raw 1.116319 (holdout 1.068158) and theta=1.6
gave calib raw 1.118071 (holdout 1.067152); both views are kept.

## Architecture

Small promoted checkpoint (`sscf_unified_external_byte.pt`, 2.57 MB):

- Canonical frozen `HashContextStream50M_v3` + frozen wiki experts + canonical
  M3 static warm feature expert (`m3_warm_w`) — **50,673,080** parameters.
- Config `external_hybrid` (version 3) selects the external views, fusion
  experts and router; no external weights are embedded.
- `DEFAULT_EXTERNAL_HYBRID_CONFIG` in `binarylm/sscf_external_unified.py` is
  updated to this exact promoted v3 architecture (new checkpoints built with
  `make_unified_external_checkpoint(..., external_config=None)` now use it).
  The earlier single-view v1 config is retained as
  `LEGACY_EXTERNAL_HYBRID_CONFIG` for backward compatibility/report conversion.

Frozen/downloaded external models:

1. **`VeroLM/NoTokenLM-Gen-5.5`** — 168,862,668 parameters, Apache-2.0.
   Tokenizer-free hierarchical byte model: hashed n-gram + ROSA suffix match
   encoder, entropy patching, RWKV-7 + gated-attention hybrid trunk and local
   windowed byte decoder.  As noted in its model card it is a hybrid with
   attention layers, not a pure recurrence.  Promoted checkpoint uses the
   train-only fine-tuned state dict above and two shared-weight views at
   theta=1.8 and theta=1.6.
2. **`Asadullah1569/bytelm-local64-350m`** — 351,286,528 parameters,
   Apache-2.0.  `ContinuousPool4LM` (`local64`): 4-byte patch encoder, 26-layer
   RoPE Transformer trunk (`d=1024`, 16 heads), and a 2-layer sliding window
   local byte decoder; upstream file SHA-256
   `5080ed9b27bf491465b335f8dff6ceea200ec52d1e7fe4bcbd08a9cb35d0bd0a`.
   View override: `local_window=48`.

Combined served parameter count: **570,822,276**
(50,673,080 canonical unified + 520,149,196 external frozen; shared-weight
views are counted once).

### Fusion and routing (fixed on train-calib)

For a 2048-byte segment with 16,384 bit labels:

1. Canonical base+wiki byte logits are temperature-scaled by `0.6` before exact
   canonical conditional-bit conversion (`probs_to_bit_logits`).
2. Fine-tuned NoTokenLM views are evaluated at theta 1.8 (`notokenlm_ft18`) and
   theta 1.6 (`notokenlm_ft16`), sharing one loaded model; their byte logits
   are temperature-scaled by `0.9` before bit conversion.
3. Bytelm-local64 is evaluated with `local_window=48` and bit temperature
   `1.25`.
4. Two fused bit experts are formed:
   - `wb_ft18 = 0.05 * B_can + 1.15 * B_ft18`
   - `wb_ft16 = 0.05 * B_can + 1.15 * B_ft16`
5. Canonical M3 static expert remains unchanged:
   `st = zbase + [X, rawn] @ m3_warm_w`.
6. Bayesian tier router over
   `[st, wb_ft18, wb_ft18, wb_ft18, by48, wb_ft16, wb_ft16]` with
   `alpha=1.75`, `gamma=0.95`, `priors=[32, 0, 0, 0, 0, 0, 0]`.
   Repeated fused entries are an explicit seven-row expert matrix selected on
   train-calib; they regularize persistence without adding parameters.

## Protocol and artifacts

- Calibration/tuning used only `train_calib__0..3` and train-only bytes/cached
  features; panels were evaluated after fixing the configuration.
- Earlier rejected/explored directions recorded in the PR: preview/codegen
  NoTokenLM variants (no router gain), static MLP stacker (improved raw bit
  fusion but not the Bayesian router), MambaByte probe (abandoned), centered
  kNN keys and aggressive M3-calib retrieval fusion (holdout guard rejected).
- Kaggle datasets:
  - promoted small checkpoint/config/report/code:
    `shem42/nanlm-sscf-external-byte`
  - fine-tuned NoTokenLM weights (separate, Apache-2.0 upstream):
    `shem42/nanlm-notokenlm-wiki-ft-weights`
  - data/base/M3 sources: `shem42/nanlm-sscf-v3-data`,
    `shem42/nanlm-sscf-v3c-ckpt`, `shem42/nanlm-m3-data`
- Kaggle kernels:
  - fine-tune: `shem42/nanlm-notokenlm-wiki-ft`
  - fine-tune theta probe: `shem42/nanlm-notokenlm-wiki-ft-probe`
  - promoted live panel evaluation: `shem42/nanlm-sscf-external-byte-eval-v2`
  - promoted live reload verification: `shem42/nanlm-sscf-external-byte-verify-v2`
  - prior v1 verification: `shem42/nanlm-sscf-external-byte-eval`
- Repository files:
  - `binarylm/sscf_external_unified.py` — multi-view/fine-tuned
    `SSCFUnifiedExternalByteSystem` (`sscf-unified-external-byte-v1`)
  - `scripts/train_notokenlm_wiki_ft.py` — train-only fine-tune script
  - `scripts/make_unified_external_checkpoint.py` — pack config/report
  - `scripts/eval_sscf_external_unified.py` — live/cached evaluator
  - `binarylm/tests/test_sscf_external_unified.py` — config/checkpoint/math/
    multi-view/fine-weight resolution tests
  - `binarylm/external_unified_v2_panel_report.json` — live T4 panel report
  - `binarylm/external_unified_v2_verified_report.json` — independent reload
    verification (exact match, max diff 0.0)
  - `binarylm/external_unified_verified_report.json` — prior v1 verification

## Caveats / provenance

- Both external backbones are third-party pretrained models with their own
  training corpora (NoTokenLM: ~100B bytes English/math/code/French mix;
  bytelm-local64: 10B bytes FineWeb-Edu + codeparrot-clean + OpenWebMath), and
  the fine-tune used train-only Wiki bytes.  These corpora may overlap
  Wikipedia/evaluation text; results are an external-backbone research signal,
  not a contamination-free comparison with a train-only canonical 50M model.
- NoTokenLM contains gated-attention layers and bytelm-local64 uses RoPE
  Transformer blocks; both are outside the original "no transformers / no JEPA
  / no agents" restriction and are used only under the explicit
  external-backbone/new-subword user relaxation.
- Upstream licenses are Apache-2.0; retain upstream attribution and NOTICE
  when redistributing/serving external weights.  Fine-tuned weights derive from
  NoTokenLM under Apache-2.0 and are hosted separately from the small promoted
  checkpoint.
- Wiki-clean is strongly improved; Dev-clean/Dev-noise regress slightly vs the
  prior v1 checkpoint and the noise panels remain far above 1.0.
