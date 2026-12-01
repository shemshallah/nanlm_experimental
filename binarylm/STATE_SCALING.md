# State scaling

## Motivation

The 11k primary plateaued at a validation BPB of ~0.846 and a teacher-forced
BPB of ~0.105. The recurrent state is only **128 dimensions** (48 GRU units +
five 16-unit banks). This note tests whether widening that state is the missing
lever.

## Widening method

`scripts/widen_state.py` expands a checkpoint's GRU from `h` to `k*h` units:

- block 0 keeps the exact old weights and readout;
- blocks 1..k-1 are copies of the old GRU with small noise, zero bank-0 input
  and zero readout weights;
- all blocks are independent at initialization, so the widened model reproduces
  the source logits exactly (max difference ~1e-6);
- training can then learn cross-block weights and new readout weights.

The model is a dense GRU, so the stored parameter count grows quadratically even
though the new blocks start sparse. Compute cost tracks the dense width.

## 1B width sweep

All arms start from the 90B v18 checkpoint, use the same seed-1003 corpus,
262,144 bits/update, a 50M-bit warmup and a fresh optimizer for 1B bits.
Validation is the seed-1003 val set; teacher BPB and free-run are on the fixed
held-out passage.

| Hidden | State | Params | 1B time | Val BPB | Teacher BPB | Clean byte top-1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 128 | 11,217 | 91s | 0.84603 | 0.10521 | 0.3229 |
| 96 | 176 | 33,969 | 89s | 0.84251 | 0.09485 | 0.3438 |
| 144 | 224 | 70,545 | 133s* | 0.84027 | 0.08515 | 0.3646 |
| 192 | 272 | 120,945 | 139s* | 0.83831 | 0.07994 | 0.3958 |
| 240 | 320 | 185,169 | 164s* | 0.83606 | 0.07892 | **0.4167** |
| 288 | 368 | 263,217 | 189s* | 0.83516 | 0.07705 | 0.3854 |
| 384 | 464 | 460,785 | 125s | 0.83026 | 0.07489 | 0.4167 |
| 480 | 560 | 713,649 | 150s | 0.82841 | 0.07219 | 0.3750 |
| 576 | 656 | 1,021,809 | 196s | 0.82724 | 0.07067 | 0.3646 |
| 768 | 848 | 1,804,017 | 267s | 0.82606 | 0.06639 | 0.3854 |
| 960 | 1040 | 2,807,409 | 341s | **0.82600** | 0.06902 | 0.3854 |
| 1152 | 1232 | 4,031,985 | 499s | 0.82741 | **0.06540** | 0.3542 |

\*The 144–288 timings were measured while another training job shared the GPU;
384+ are solo. The clean scaling is the 384–1152 sequence.

## Where it turns

**Validation BPB peaks at 960 hidden / 1040 state / 2.8M parameters.** At 1152
hidden (1232 state, 4M params) it regresses to 0.82741. Training loss is still
falling at 1152 (0.7342 at 800M) while validation rises: the 1B adaptation is
overfitting.

Teacher BPB is noisier: 768 is 0.06639, 960 is 0.06902, 1152 is 0.06540. The
fixed passage is small; validation BPB is the more reliable ceiling.

**The efficiency knee is 192–240 hidden (121k–185k parameters).** Up to 192,
each +100k parameters buys ~0.010–0.045 teacher BPB. After 192 the return falls
to ~0.001–0.002, then ~0.0005 beyond 576.

## 10B results

Two full 10B continuations from v18 were run at fixed widths:

| Metric | v18, 11k, 90B | state-176, 100B | state-240, 100B |
| --- | ---: | ---: | ---: |
| Parameters | 11,217 | 33,969 | 185,169 |
| Train loss | 0.78906 | 0.76899 | **0.74160** |
| Val BPB | 0.84623 | 0.83919 | **0.82933** |
| Val accuracy | 0.61628 | 0.61950 | **0.62353** |
| Teacher BPB | 0.10464 | 0.08186 | **0.06855** |
| Free-run acc. | 0.586 ± 0.082 | 0.613 ± 0.073 | **0.683 ± 0.035** |
| Fixed-text byte top-1 | 0.48466 | — | **0.60960** |
| Byte dict. hit (30 samples) | 0.903 | 0.909 | **0.956** |

The state-240 model is the strongest model produced so far: teacher BPB falls
**35%** relative to the 11k 90B model, free-run accuracy becomes both higher and
much more stable, and fixed-text byte top-1 rises from 0.485 to 0.610.

### More bits at 240 (100B → 110B)

A second 10B block at the same 240 width:

| Metric | 100B | 110B |
| --- | ---: | ---: |
| Train loss | 0.74160 | **0.73833** |
| Val BPB | 0.82933 | **0.82892** |
| Teacher BPB | 0.06855 | **0.06623** |
| Free-run acc. | 0.683 ± 0.035 | 0.641 ± 0.075 |
| Fixed-text byte top-1 | 0.6096 | **0.6140** |
| Byte dict. hit | **0.956** | 0.924 |

Likelihood and fixed-text readout still improve slightly, but generation
dictionary hit regresses. The 100B checkpoint is the better generator; the
110B checkpoint is the better predictor. Another 10B at 240 is low-yield —
this is the speed-oriented stopping point.

Samples at T=0.3 (100B):

- `The ` → `constraints on the corresponding`
- `The ` → `continuum formulation of constra`
- `The ` → `algebraic structure for the case`
- `The ` → `conformal field theories and to `

## What we are trading per

- **Per parameter:** 11k → 185k buys teacher BPB 0.1052 → 0.0789 (25%) and val
  BPB 0.8460 → 0.8361. 185k → 4M buys another 0.0789 → 0.0654 (17%) at **22×**
  the parameters.
- **Per 1B of training:** 91s at 11k, 164s at 185k, 196s at 1M, 341s at 2.8M,
  499s at 4M. The last 2× of width roughly doubles the adaptation time.
- **At 10B bits:** state-240 reaches roughly the 1B state-768/960 quality level.
  Bits and width are substitutes.

## Recommendation

- **Efficient frontier:** 240–320 state (185k–263k params). It captures most of
  the gain and is fast enough for repeated 10B stages.
- **Absolute ceiling at 1B adaptation:** 960 hidden / 1040 state / 2.8M params.
  Beyond that, validation degrades.
- **Do not widen past 960 without more data or regularization.** The 1152 arm
  has more capacity but worse validation.
- The next useful test is **more bits at 240** (the user's chosen speed point),
  not more width.

## Files

- `state240_10b_final.pt` — 100B total bits, 185k params, state 320.
- `state176_10b_final.pt` — 100B total bits, 34k params, state 176.
- `state{144,192,240,288,384,480,576,768,960,1152}_1b_final.pt` — width sweep.
- `state_bytegen.json` — matched 30-sample generation for 90B/176/240.
- `byte_baseline_state240.json` — fixed-text independent-bit readout.
- `scripts/widen_state.py` — exact block widening.
