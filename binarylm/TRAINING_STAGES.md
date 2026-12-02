# Primary training stages and the 11k-parameter question

## Completed stages

| Stage | Lifetime bits | Updates | Train loss | Val BPB | Val acc. | Teacher BPB | Free-run acc. | Byte dict. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v13 | 39.989B | 63,732 | 0.7941 | — | — | 0.1208 | 0.625 | 0.587* |
| v14 | 49.989B | 101,878 | 0.79254 | 0.84792 | 0.61557 | 0.1199 | 0.670 | 0.892 |
| v15 | 59.989B | 140,024 | 0.79419 | 0.84822 | 0.61550 | 0.1084 | 0.536 ± 0.079 | 0.891 |
| v16 | 69.988B | 178,170 | 0.79028 | 0.84881 | 0.61503 | 0.1051 | 0.531 ± 0.062 | 0.847 |
| v17 | 79.988B | 216,316 | 0.78984 | 0.84653* | 0.61612* | 0.1047 | 0.586 ± 0.082 | 0.826 |
| v18 | 89.988B | 254,462 | 0.78906 | 0.84623* | 0.61628* | 0.1046 | 0.600 ± 0.076 | 0.903 |

\*v13 byte dictionary was measured with bit-level sampling, not the later
byte-level decoder; it is not directly comparable.

\*v17 and v18 validation are on the fresh seed-1003 corpus draw, so their
BPB/accuracy are not directly comparable to the seed-1002 v16 validation. The
fixed-text readout below is comparable across checkpoints.

The third +10B (60B→70B) was relaunched on a new sandbox with a fresh seed-1002
corpus and completed at **69,988,253,696 bits / 178,170 updates**. The earlier
attempt was lost when the previous sandbox terminated. The fourth +10B
(70B→80B) used a fresh seed-1003 `cumulative_v2` draw and completed at
**79,987,998,720 bits / 216,316 updates**. The fifth +10B (80B→90B) returned
to the standard 64-bit context and completed at **89,987,743,744 bits /
254,462 updates**.

Free-running accuracy is now reported as the mean and standard deviation over
five sampling seeds on the same held-out passage. The single-seed values used
earlier were misleading: v15's 0.680 was a lucky draw. The five-seed means are
much lower and do not improve monotonically.

## Within-run shape

The 10B blocks have the same shape:

- cold-start first window ~0.91–0.92;
- ~0.80 at 1–2B bits;
- ~0.79 by 5B;
- final 0.7891–0.794.

None of the second through fifth 10B blocks produced a new loss regime.

## Extrapolation

Treating the completed stages as points:

- **Training loss:** 0.7941 → 0.7925 → 0.7942 → 0.7903 → 0.7898 → 0.7891.
  The slope is effectively zero within corpus-draw noise. A 100B projection is
  **0.789 ± 0.002**; no phase transition is supported.
- **Validation BPB:** 0.8479 → 0.8482 → 0.8488 on the seed-1002 draw, then
  0.8465 on the fresh seed-1003 draw. The apparent v17 improvement is mostly a
  different validation set; do not read it as a gain. Projection **0.848 ±
  0.001**.
- **Teacher-forced BPB (fixed passage):** 0.11265 → 0.10934 → 0.10841 →
  0.10514 → 0.10470 → 0.10464. The last two 10B blocks moved by 0.00044 and
  0.00006 total, versus 0.0033 in the earlier strong blocks. The curve is
  essentially flat; a 100B projection is **~0.1045 ± 0.001**.
- **Fixed-text byte readout:** on the same 4M-bit text bin, independent-bit
  byte top-1 moved 0.4815 (v16) → 0.4843 (v17) → **0.4847** (v18), and CE
  1.9797 → 1.9665 → 1.9605. A small but consistent improvement.
- **Free-running accuracy (5 seeds):** 0.540 ± 0.041 → 0.581 ± 0.052 →
  0.536 ± 0.079 → 0.531 ± 0.062 → 0.586 ± 0.082 → 0.600 ± 0.076. There is
  **no monotonic gain**; the last three means are within about one standard
  error. The mean stays near 0.56–0.60 with large seed variance.
- **Byte-level dictionary hit:** 0.892 → 0.891 → 0.847 → 0.826 → 0.903. The
  swing is corpus-draw/decoder variance; there is no monotonic generation
  gain.
- **In-run clean-text byte top-1:** 0.333 → 0.354 → 0.333 → 0.323. Noisy, no
  trend.

The honest extrapolation is a plateau in loss, validation and generation
stability, with teacher-forced likelihood now essentially flat. The fourth and
fifth 10B blocks are the strongest evidence yet that the same stream and
architecture have saturated. More bits are unlikely to change the qualitative
behavior.

## Does it exceed what 11k parameters should allow?

The primary model has **11,217 parameters**, a **128-dimensional recurrent
state** (48 GRU + 5 × 16 bank dimensions), and a **64-bit raw history
window**. Per bit it performs roughly 11k multiply-accumulates; over 90B bits
that is ~9.9 × 10^14 operations. The parameters are the program; the state,
buffer and data are the runtime.

The apparent “beyond 11k” capability has four sources:

1. **Stateful computation.** The 128-dim state is updated at every bit. It can
   implement counters, integrators, finite-state machines, copy and
   multi-timescale filters without storing those behaviors as separate
   parameters.
2. **Explicit short-term memory.** The 64-bit window lets the model copy
   recent bits directly; the banks add slower state. The A→B delta experiments
   add a separate fixed-size associative state.
3. **Massive structured data.** 90B bits of noise, motifs, relations and text
   is a huge training signal for an 11k-parameter program. The model learns a
   compressed statistical program for this stream.
4. **Inductive bias.** Binary next-bit prediction, GRU, slow banks and the
   cumulative curriculum constrain the solution; the model does not need to
   represent general language or reasoning.

The generation evidence keeps this in perspective: local byte/word structure
is strong (dictionary hit ~0.89, byte accuracy ~0.40 vs 0.004 random), but
free-running generation drifts to ~0.68 bit accuracy and produces word salad,
not sentences. There is no evidence of planning, compositional reasoning or
general language ability. The model is a small stateful statistical program
with a large runtime state and a very large training set; it is not a hidden
large model.

To get capability beyond this plateau, the likely levers are **more state or
context**, **a byte-level head**, **selective memory/operators**, or
**additional parameters**—not simply another 10B bits of the same stream. The
10B blocks are useful for stability and slow improvement, but the metrics say
the 11k-parameter architecture has largely extracted what this curriculum
offers.

## Longer context

The longer-context arms were run from the 70B checkpoint on the 1B
low-noise generation corpus:

| Arm | Window | Batch | Loss | Val BPB | Val acc. | Byte dict. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| genmix-128 | 128 | 2048 | 0.6552 | 0.84674 | 0.62027 | 0.860 |
| genmix-256 | 256 | 1024 | 0.64970 | 0.84304 | 0.62099 | 0.840 |
| genmix-512 | 512 | 512 | 0.65584 | 0.84188 | 0.62138 | 0.868 |

Longer training context improves clean-text validation monotonically
(0.8467 → 0.8430 → 0.8419), but byte-level generation dictionary hit is noisy
and does not show a clean gain. The 512 arm is the best of the generation
arms, but still below the 60B primary's 0.891. There is no qualitative jump.

All generation decoding used byte-level top-p with 4-byte no-repeat blocking;
no greedy decoding.

## Byte-level head fed by the binary state

A 256-way byte head was trained on the frozen 512-context binary arm:

- input: 128-dim collective state (GRU hidden + five bank outputs) at a byte
  boundary;
- head: LayerNorm → Linear(128,64) → GELU → Linear(64,256), **25,152
  parameters**;
- data: 500M clean text bits, 3 epochs;
- validation: **2.216 nats/byte** (≈3.20 bits/byte), byte accuracy **0.386**.

Generation from this head is pseudo-English and weakly follows the prompt:

- `In the beginning, ` → `tend Hind Y, Herendindas Y:fonte`
- `Memory is ` → `angredereleding Honderintenconding`
- `The ` → `s Y, Honderengen Hotengans Thong`

This is worse than the bit-product byte decoder, which uses the model's eight
next-bit logits directly and reaches a dictionary hit of ~0.89 with valid text.
Feeding a **compressed 128-dim recurrent state** into a byte softmax loses too
much byte-level information. The head also adds more parameters (25k) than the
entire binary base (11k), yet does not improve composition.

The single-state head was followed by a causal attention head over the
**sequence** of 128-d states. That readout is competitive and better:

| Byte readout | History | Byte top-1 | Byte CE |
| --- | ---: | ---: | ---: |
| Bit-product baseline | 64 B | 0.4819 | 1.9775 |
| Single state, 25k head | 1 state | 0.386 | 2.216 |
| Attention | 128 B | 0.5286 | 1.6500 |
| Attention | 256 B | 0.5372 | 1.6123 |
| Attention | 512 B | 0.5449 | 1.5804 |
| Joint attention | 64 B | 0.5574 | 1.5337 |

The single-state bottleneck is temporal compression, not just state dimension.
See `BYTE_ATTENTION.md` for the full comparison and the joint-training
tradeoff.


## Context-length branch

A controlled 1B sweep from v17 compared BPTT contexts 32, 64, 128, 256 and
512 at the same bits-per-update. The spread was small: native-context val BPB
0.84593–0.84658, teacher BPB 0.10443–0.10522. No context won every metric.

The decisive 10B head-to-head used the same v17 checkpoint, the same seed-1003
corpus (identical SHA-256), the same schedule and the same 10B budget. Only the
context changed:

| Metric | v17, ctx64, 80B | ctx64, 90B | ctx32, 90B |
| --- | ---: | ---: | ---: |
| Train loss | 0.78984 | **0.78906** | 0.79192 |
| Val BPB | 0.84653 | 0.84623 | **0.84616** |
| Val accuracy | 0.61612 | **0.61628** | 0.61606 |
| Teacher BPB | 0.10470 | **0.10464** | 0.10706 |
| Free-run acc. | 0.586 ± 0.082 | **0.600 ± 0.076** | 0.560 ± 0.100 |
| Byte dict. (30 samples) | 0.866 | 0.903 | **0.926** |
| Fixed-text byte top-1 | 0.48434 | **0.48466** | 0.48009 |

Context 32 is **not better overall**. It wins validation BPB by 0.00007 and
dictionary hit by 0.023, but loses training loss, teacher-forced BPB,
free-running accuracy and the fixed-text byte readout. The apparent generation
gain over v17 (0.866 → 0.926) was mostly the extra 10B of training: the
matched ctx64 control also rises to 0.903.

The 64-bit context remains the primary. Context 32 is a generation-tilted
branch, not a replacement. See `CONTEXT_ARMS.md`.


## State-scaling branch

The 11k plateau was largely a **state-capacity** limit, not a data or objective
limit. Widening the GRU from 48 to 96/144/192/240/... units, initialized by
exact block duplication from v18, produced a monotonic 1B improvement:

| Hidden | State | Params | Val BPB | Teacher BPB |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 128 | 11k | 0.84603 | 0.10521 |
| 96 | 176 | 34k | 0.84251 | 0.09485 |
| 192 | 272 | 121k | 0.83831 | 0.07994 |
| 240 | 320 | 185k | 0.83606 | 0.07892 |
| 576 | 656 | 1.02M | 0.82724 | 0.07067 |
| 960 | 1040 | 2.81M | 0.82600 | 0.06902 |
| 1152 | 1232 | 4.03M | 0.82741 | 0.06540 |

Validation peaks at **960 hidden / 1040 state / 2.8M parameters**; 1152
overfits at 1B adaptation. The efficiency knee is **192–240 hidden** (121k–185k
parameters).

A 10B continuation at 240 hidden reached **val 0.82933, teacher BPB 0.06855,
free-run 0.683 ± 0.035, fixed-text byte top-1 0.6096**. A second 10B block
(110B total) reached **val 0.82892, teacher BPB 0.06623, fixed-text byte top-1
0.6140**, but generation dictionary hit fell from 0.956 to 0.924. That is a
**37%** teacher-BPB reduction relative to the 11k 90B model. The 11k primary lineage
remains v18 at 90B; the state models are a separate architecture branch. See
`STATE_SCALING.md`.


## Bit-focal token branch

A separate architecture keeps the bank/GRU bit encoder as the raw intake but
moves prediction to 16k BPE tokens. Every token contributes four bit states to
causal cross-attention at every layer, with per-layer gates and noise.

First run: 26.0M params, 6.7M tokens of FineWeb, 3,600 frozen-bit steps plus a
150-step bit-encoder fine-tune. Held-out: **8.71 bits/token (~2.12 bits/byte),
13.1% token accuracy**. The bit fine-tune did not move the token loss; data and
token-model scale are the bottleneck.

Sample: `The  The Presseter for the year in the "ECwithrel" and many of the
potential is some ways with a case, a top of the city is created...`

A 47.6M / 8-layer version trained on 232.7M chars / 70.4M tokens from all 21
sources reached **8.81 bits/token, 13.5% token accuracy** — the same loss on a
much harder, 10x more diverse corpus. The sample is more varied but still not
coherent. Data scale remains the limit.

See `BITFOCAL.md`. The 11k/185k binary primary lineage is unchanged.
