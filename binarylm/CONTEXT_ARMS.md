# Context-length arms

## Motivation

The 80B primary (v17) trains with 64-bit BPTT windows. A natural next lever is
the training context: longer windows let gradients cross more bits, while
shorter windows may reduce drift and improve local byte generation. This note
records a controlled sweep from the v17 checkpoint.

All arms use the same seed-1003 `cumulative_v2` corpus, the same initial
checkpoint, and the same bits-per-update (262,144):

| Context | Batch lanes | Bits/step |
| ---: | ---: | ---: |
| 32 | 8192 | 262,144 |
| 64 | 4096 | 262,144 |
| 128 | 2048 | 262,144 |
| 256 | 1024 | 262,144 |
| 512 | 512 | 262,144 |

The 1B arms use a 50M-bit warmup, peak LR 1.5e-3, cosine to 1e-4. The 10B arm
uses the same schedule as the primary stages.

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
lever: 32/64 are best on teacher BPB, 256/512 on validation BPB, and 32/256 on
clean-byte readout.

## 10B at context 32

A full 10B continuation from v17 at context 32 completed:

- **89,987,743,744 lifetime bits / 254,462 updates**
- Training loss **0.79192** (v17: 0.78984)
- Val BPB **0.84616** / acc **0.61606** (v17: 0.84653 / 0.61612)
- Clean byte top-1 **0.34375** (v17: 0.33333); mixed 0.0625 (v17: 0.0521)
- Teacher BPB **0.10706** (v17: 0.10470)
- Free-run **0.560 ± 0.100** (v17: 0.586 ± 0.082)

Byte-level top-p generation with 4-byte n-gram blocking (no greedy), 30
samples over five prompts, three seeds and two temperatures:

| Model | Printable | Rep4 | Dictionary hit |
| --- | ---: | ---: | ---: |
| v17, context 64 | 1.000 | 0.000 | 0.866 |
| ctx32, 90B | 1.000 | 0.000 | **0.926** |

Representative ctx32 samples at T=0.3:

- `The ` → `string of the structure for that`
- `In the beginning, ` → `and of the considered coupling f`
- `Memory is ` → `and anderbit of the considered c`

More valid words and more phrase-like fragments, but still not grammatical:
the model still emits malformed tokens (`anderbit`) and has no sentence
planning.

## Interpretation

At 10B, context 32 trades likelihood for local generation:

- validation BPB and clean-byte readout improve slightly;
- dictionary hit improves materially (0.866 → 0.926 over 30 samples);
- teacher-forced BPB and free-running bit accuracy get worse.

That is a **generation-oriented branch**, not a replacement for the 64-bit
primary. The comparison is also confounded by the extra 10B of training: v17 is
an 80B model, ctx32 is a 90B model.

The decisive control — the same 10B block at context 64 — was running and had
reached 5.2B bits (interim val 0.84652, loss 0.79251) when the Molab sandbox
terminated. A 256-bit 10B arm also died at ~2B bits. The checkpoints and final
metrics for those controls were not recoverable. The 1B sweep remains the clean
same-budget comparison; the 10B context question is therefore **unresolved**.

## Files

- `ctx32_10b_final.pt` — 89.99B-bit context-32 checkpoint.
- `ctx32_10b_report.json`, `ctx32_10b_train.log` — run record.
- `ctx32_10b_eval.json` — final val/text/drift evaluation.
- `ctx32_bytegen_eval.json` — v17 vs ctx32 byte generation (2 seeds).
- `byte_baseline_ctx32.json` — fixed-text independent-bit readout.
- `ctx_eval_{32,64,128,256,512}.json` — 1B sweep evaluations (native context).
