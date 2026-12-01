# Context-length arms

## Motivation

The 80B primary (v17) trains with 64-bit BPTT windows. A natural next lever is
the training context: longer windows let gradients cross more bits, while
shorter windows may reduce drift and improve local byte generation.

All arms use the same seed-1003 `cumulative_v2` corpus, the same initial
checkpoint, and the same bits-per-update (262,144):

| Context | Batch lanes | Bits/step |
| ---: | ---: | ---: |
| 32 | 8192 | 262,144 |
| 64 | 4096 | 262,144 |
| 128 | 2048 | 262,144 |
| 256 | 1024 | 262,144 |
| 512 | 512 | 262,144 |

The 1B arms use a 50M-bit warmup, peak LR 1.5e-3, cosine to 1e-4. The 10B arms
use the same schedule as the primary stages.

## 1B sweep

All numbers are from the final checkpoint, evaluated on the native context
(`min(512, context)`) with the seed-1003 validation draw. Teacher BPB and
free-run accuracy are on the fixed held-out passage; byte top-1 is the in-run
clean-text probe.

| Context | Train loss @800M | Val BPB | Val acc. | Clean byte top-1 | Teacher BPB | Free-run acc. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.789042 | 0.846583 | 0.616077 | 0.3333 | 0.104825 | **0.614 ± 0.064** |
| 64 | 0.788976 | 0.846317 | 0.616162 | 0.3333 | 0.104816 | 0.595 ± 0.086 |
| 128 | 0.790662 | 0.846405 | 0.616172 | 0.3021 | 0.105054 | 0.606 ± 0.078 |
| 256 | 0.788426 | **0.846005** | 0.616250 | **0.3438** | 0.105216 | 0.624 ± 0.084 |
| 512 | 0.790216 | **0.845931** | **0.616292** | 0.3125 | **0.104434** | 0.595 ± 0.071 |

No context wins everything. The spread in validation BPB is only **0.00065**,
and teacher BPB spans 0.1044–0.1052. At 1B bits, context length is a weak
lever.

## 10B head-to-head

The decisive comparison uses the same v17 checkpoint, the same seed-1003
training file (SHA-256 `6956d7d7…`, byte-identical to the v17 corpus), the same
10B budget and schedule. Only the context changes.

| Metric | v17, ctx64, 80B | ctx64, 90B | ctx32, 90B |
| --- | ---: | ---: | ---: |
| Train loss | 0.78984 | **0.78906** | 0.79192 |
| Val BPB | 0.84653 | 0.84623 | **0.84616** |
| Val accuracy | 0.61612 | **0.61628** | 0.61606 |
| Clean byte top-1 | 0.3333 | 0.3229 | **0.3438** |
| Mixed byte top-1 | 0.0521 | 0.0417 | **0.0625** |
| Teacher BPB | 0.10470 | **0.10464** | 0.10706 |
| Free-run acc. | 0.586 ± 0.082 | **0.600 ± 0.076** | 0.560 ± 0.100 |
| Byte dict., 30 samples | 0.866 | 0.903 | **0.926** |
| Fixed-text byte top-1 | 0.48434 | **0.48466** | 0.48009 |

Byte-level top-p generation with 4-byte n-gram blocking (no greedy), 30 samples
over five prompts, three seeds and two temperatures:

| Model | Printable | Rep4 | Dictionary hit |
| --- | ---: | ---: | ---: |
| v17, ctx64, 80B | 1.000 | 0.000 | 0.866 |
| ctx64, 90B | 1.000 | 0.000 | 0.903 |
| ctx32, 90B | 1.000 | 0.000 | **0.926** |

Representative ctx32 samples at T=0.3:

- `The ` → `string of the structure for that`
- `In the beginning, ` → `and of the considered coupling f`
- `Memory is ` → `and anderbit of the considered c`

## Interpretation

Context 32 is **not better overall**. It wins validation BPB by 0.00007 and
dictionary hit by 0.023, but loses training loss, teacher-forced BPB,
free-running bit accuracy and the fixed-text byte readout.

The apparent generation gain over v17 (0.866 → 0.926) was mostly the extra 10B
of training. The matched ctx64 control also rises to 0.903; context 32 adds only
about 0.023 dictionary hit, at the cost of worse likelihood and readout.

The 64-bit context remains the primary. Context 32 is a generation-tilted
branch, not a replacement. The earlier 10B ctx64 control was lost when a
sandbox terminated; it was rerun on a new GPU sandbox against the
byte-identical corpus, which is the run reported here.

## Files

- `ctx64_10b_final.pt` — 89.99B-bit standard-context control (the v18 primary).
- `ctx64_10b_report.json`, `ctx64_10b_train.log` — run record.
- `ctx64_10b_eval.json` — final val/text/drift evaluation.
- `ctx32_10b_final.pt`, `ctx32_10b_report.json`, `ctx32_10b_train.log`,
  `ctx32_10b_eval.json` — context-32 branch.
- `ctx64_vs_ctx32_bytegen.json` — matched 30-sample generation comparison.
- `byte_baseline_ctx64_10b.json`, `byte_baseline_ctx32_10b.json` — fixed-text
  independent-bit readout.
- `ctx_eval_{32,64,128,256,512}.json` — 1B sweep evaluations.
