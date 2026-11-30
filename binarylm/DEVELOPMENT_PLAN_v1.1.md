# NaNGenesis v1.1 — cumulative developmental environment

This document integrates the 10-billion-bit assessment into the experimental
plan and records what v1.1 actually implements. The guiding change is simple:

> Stop replacing one environment with the next. Keep every layer present, and
> give the deepest banks a reason to hold information across progressively
> longer noise gaps.

The learner still sees only a packed binary stream. There are no labels,
delimiters, token IDs, source IDs, or externally assigned bank roles.

---

## 1. Cumulative sensory environment

v1.0 trained six environments sequentially. v1.1 builds one **cumulative**
stream in which every block is assigned to one of eight layers. The proposed
initial distribution is:

| Layer | Target block share | Measured payload share (10B probe) |
| --- | ---: | ---: |
| Cryptographic noise | 50% | 0% (pure noise) |
| Abstract binary patterns | 5% | 4.22% |
| Recurring binary compositions | 5% | 0.25% |
| Subwords | 5% | 3.66% |
| Wordlists | 5% | 3.52% |
| Phrases | 5% | 3.39% |
| Sentences | 10% | 6.43% |
| Paragraphs | 15% | 14.06% |

The block shares are exact; the payload shares are lower for sparse layers
because a structured block still contains internal noise. Overall the 10B
stream is **35.5% structured payload / 64.5% random bits**. That is the
measured sensorium, not an assumed one.

Implementation: `binarylm/corpus/cumulative.py`, builder:
`scripts/build_cumulative.py`.

### Long-range recurrence

The recurring layer plants a motif, a random gap from one of five bands, and
the motif again (optionally with 1–3 flipped bits). This is the pressure that
pure noise cannot provide: the observations on either side of the gap are
statistically dependent.

| Band | Gap range |
| --- | ---: |
| 1 | 32–128 bits |
| 2 | 128–512 bits |
| 3 | 512–2,048 bits |
| 4 | 2,048–8,192 bits |
| 5 | 8,192–32,768 bits |

Motifs are 32–256 bits and are 45% abstract bit patterns, 55% word/subword/
sentence fragments. Repetitions are 2–4; 20% of non-initial repetitions carry
1–3 bit flips. The recurring layer is deliberately sparse in payload terms
(0.25% of total bits) but supplies thousands of long-gap binding events across
a 10B stream.

---

## 2. Bank-by-bank density geometry (v1.0 checkpoint)

The v1.0 final checkpoint was analysed with
`scripts/bank_analysis.py`. The probe uses 262,144 byte-boundary states from
held-out text and performs a causal readout ablation on 8.4M validation bits.

| Bank | Eff. rank / 16 | Spectral entropy | Activity var | Mean gate | Half-life (bits) | ACF 8 bytes | ACF 32 bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | 6.124 | 0.654 | 0.1033 | 0.139 | 4.6 | 0.012 | 0.015 |
| abstract_u | 5.584 | 0.620 | 0.0436 | 0.064 | 10.4 | 0.136 | 0.059 |
| abstract_v | 5.602 | 0.621 | 0.0248 | 0.073 | 9.1 | 0.233 | 0.153 |
| deep_p | 2.640 | 0.350 | 0.0197 | 0.038 | 17.9 | 0.190 | 0.143 |
| deep_r | 3.088 | 0.407 | 0.0056 | 0.017 | 41.7 | 0.519 | 0.290 |

Causal readout ablation (positive Δ means the bank contributes):

| Ablation | bits/bit | Δ vs baseline |
| --- | ---: | ---: |
| baseline | 0.4167 | — |
| memory | 0.5625 | **+0.1458** |
| abstract_u | 0.4432 | +0.0265 |
| abstract_v | 0.4203 | +0.0036 |
| deep_p | 0.4207 | +0.0039 |
| deep_r | 0.4185 | +0.0018 |
| all banks | 0.4797 | +0.0629 |

Cross-bank CKA:

| | memory | abstract_u | abstract_v | deep_p | deep_r |
| --- | ---: | ---: | ---: | ---: | ---: |
| memory | 1.000 | 0.606 | 0.355 | 0.213 | 0.055 |
| abstract_u | 0.606 | 1.000 | 0.619 | 0.406 | 0.232 |
| abstract_v | 0.355 | 0.619 | 1.000 | 0.766 | 0.271 |
| deep_p | 0.213 | 0.406 | 0.766 | 1.000 | 0.426 |
| deep_r | 0.055 | 0.232 | 0.271 | 0.426 | 1.000 |

Interpretation:

- The hierarchy is **differentiating**: persistence increases monotonically
  from the fast memory bank (4.6-bit half-life) to `deep_r` (41.7 bits), and
  `deep_r` has the highest lagged autocorrelation.
- The hierarchy is **not yet causally integrated**. The fast memory bank
  dominates the readout (+0.146 bits/bit); the deep banks contribute little on
  held-out clean text. This is exactly the question the assessment raised.
- `abstract_v` and `deep_p` are highly overlapping (CKA 0.766), while
  `memory` is nearly orthogonal to `deep_r` (0.055). The system may be
  consolidating adjacent banks around shared modes rather than building five
  independent registers. The cumulative environment is designed to test this.

Full report: `BANK_ANALYSIS_v10.md`.

---

## 3. Experimental sequence

| Stage | Exposure | Objective | Status |
| --- | ---: | --- | --- |
| Retention | 10B | Cumulative mixture vs sequential phases | **running in v1.1** |
| Differentiation | 25B | Bank-specific geometry under one cumulative sensorium | planned |
| Hierarchy | 50B | Causal long-duration memory | planned |
| Composition | 100B | Unfamiliar linguistic combinations | planned |
| Saturation | 250B+ | Limits of the 11,217-parameter foundation | planned |

### Matched horizon ablation

The v1.0 run used 5,718 optimizer updates for 10B bits. v1.1 runs the same
cumulative stream at two gradient horizons with the same lanes and optimizer
cadence:

| Run | Window | Gradient accumulation | Bits/update | Updates per 10B |
| --- | ---: | ---: | ---: | ---: |
| `run_cum512` | 512 | 4 windows | 12.58M | 794 |
| `run_cum2048` | 2,048 | 1 window | 12.58M | 794 |

Both initialise from the v1.0 final checkpoint and use the same cumulative
corpus, learning rate, and update cadence (one optimizer step per window).
This isolates the effect of gradient horizon from the environment change.

---

## 4. Compute calculator

At the measured v1.0 throughput of 19.05 Mbit/s (sequential phases, 512-bit
horizon), excluding evaluation and data preparation:

| Additional exposure | Blackwell time |
| --- | ---: |
| 10B bits | 8.75 min |
| 50B bits | 43.7 min |
| 100B bits | 1.46 h |
| 500B bits | 7.29 h |
| 1 trillion bits | 14.58 h |

The 2,048-bit horizon run measures about 15.9 Mbit/s, so its calculator is
about 20% slower: 10B ≈ 10.5 min, 100B ≈ 1.75 h, 1T ≈ 17.5 h.

---

## 5. Verification of the assessment checklist

| Check | Evidence |
| --- | --- |
| LR schedule uses the full run, not a smoke-test cap | `Trainer._lr` now uses `scheduler_bits` or the sum of the phase budgets; `--max-bits` only stops the run. In the full 2,048-bit run, LR at 7.06B bits is 0.00037 on a 10B cosine, not the minimum. |
| AdamW moments inherited | At 6.05B bits the cumulative checkpoint's optimizer step is 6,199 = 5,718 inherited + 481 new. `load_weights` now raises visibly if the optimizer load fails and prints the loaded step. |
| Lifetime counters cumulative | New `lifetime_bits` / `lifetime_updates` fields are written to every row, eval, checkpoint, and final summary. `scripts/backfill_lifetime.py` adds them to the 2,048-bit run that started before the fix. |
| Recurrent state persists between windows | `Trainer.run` carries `self.state` and `self.prev` across windows; `tests/test_state_carry.py` proves two windows match one concatenated run. |
| Earlier layers and noise remain present | The cumulative builder assigns exact shuffled block counts across all eight layers; the 10B manifest records the counts and measured payload fractions. Noise is 50% of blocks and remains present throughout. |
| Package import warning | `binarylm/__init__.py` no longer imports `.train` eagerly; `python -m binarylm.train` runs without the runpy warning. |

### Scheduler detail

The 4-update smoke test that reached `min_lr` did so because the old code used
`max_bits` as the cosine duration. The full runs pass no `max_bits`; their
duration is the phase total (10B). The new `--scheduler-bits` option lets a
smoke test keep the full schedule while stopping early.

### Optimizer detail

The cumulative run inherited the v1.0 model *and* its AdamW moments. The
optimizer step counter is the clean proof: 5,718 inherited steps plus 481 new
steps = 6,199 at the 6.05B-bit checkpoint. The v1.1 code no longer swallows an
optimizer-load exception.

---

## 5. What v1.1 adds

- `binarylm/corpus/cumulative.py` — cumulative layered environment and
  long-range recurrence.
- `scripts/build_cumulative.py` — train/validation cumulative streams.
- `scripts/bank_analysis.py` — effective rank, spectral entropy, activity,
  gate half-life, lagged autocorrelation, CKA, causal readout ablation.
- `scripts/alphabet_probe.py` — linear and cluster probes of the internal
  byte/letter code.
- `--init-from` in the trainer — continue development from inherited weights
  without resuming the old phase schedule.
- `--no-phase-geometry` — force one global horizon for the matched ablation.
- New checkpoints/reports for `run_cum2048` and `run_cum512`.

## 6. Claims and limitations

- The cumulative distribution is a proposed initial sensorium, not an
  empirically optimised mixture. The measured payload shares are reported
  above.
- The recurring layer is sparse; its effect on the deep banks is an open
  question, not a demonstrated capability.
- The bank analysis is diagnostic. A low causal contribution from a deep bank
  does not prove it is useless; it may be a slowly integrating substrate for
  future phases.
- Single seed, one GPU, fixed recipe. No scaling-law claim.
