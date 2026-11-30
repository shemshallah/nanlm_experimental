# Primary training stages and the 11k-parameter question

## Completed stages

| Stage | Lifetime bits | Updates | Train loss | Val BPB | Val acc. | Teacher BPB | Free-run acc. | Byte dict. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v13 | 39.989B | 63,732 | 0.7941 | — | — | 0.1208 | 0.625 | 0.587* |
| v14 | 49.989B | 101,878 | 0.79254 | 0.84792 | 0.61557 | 0.1199 | 0.670 | 0.892 |
| v15 | 59.989B | 140,024 | 0.79419 | 0.84822 | 0.61550 | 0.1084 | 0.536 ± 0.079 | 0.891 |
| v16 | 69.988B | 178,170 | 0.79028 | 0.84881 | 0.61503 | 0.1051 | 0.531 ± 0.062 | 0.847 |

\*v13 byte dictionary was measured with bit-level sampling, not the later
byte-level decoder; it is not directly comparable.

The third +10B (60B→70B) was relaunched on a new sandbox with a fresh seed-1002
corpus and completed at **69,988,253,696 bits / 178,170 updates**. The earlier
attempt was lost when the previous sandbox terminated.

Free-running accuracy is now reported as the mean and standard deviation over
five sampling seeds on the same held-out passage. The single-seed values used
earlier were misleading: v15's 0.680 was a lucky draw. The five-seed means are
much lower and do not improve monotonically.

## Within-run shape

The 10B blocks have the same shape:

- cold-start first window ~0.91–0.92;
- ~0.80 at 1–2B bits;
- ~0.79 by 5B;
- final 0.792–0.794.

The second 10B did not produce a new loss regime.

## Extrapolation

Treating the three completed stages as points:

- **Training loss:** 0.7941 → 0.7925 → 0.7942. Slope is effectively zero
  within corpus-draw noise. A 70B and 100B projection is **0.793 ± 0.002**;
  no phase transition is supported.
- **Validation BPB:** 0.8479 → 0.8482. Projection **0.848 ± 0.001**.
- **Teacher-forced BPB:** 0.11265 → 0.10934 → 0.10841 → 0.10514. This is the
  one metric with a consistent trend, roughly **−0.00025 per billion bits**;
  a 100B projection is **~0.1035**. The model is becoming a better
  teacher-forced next-bit predictor.
- **Free-running accuracy (5 seeds):** 0.540 ± 0.041 → 0.581 ± 0.052 →
  0.536 ± 0.079 → 0.531 ± 0.062. There is **no monotonic gain**; the mean is
  flat around 0.55 with large seed variance. Better teacher-forced likelihood
  is not translating into stable autoregressive generation.
- **Byte-level dictionary hit:** 0.892 → 0.891 → 0.847. The 70B drop is
  corpus-draw/decoder variance; there is no monotonic generation gain.
- **Clean-text byte top-1:** 0.333 → 0.354. Small, noisy improvement.

The honest extrapolation is a plateau in loss and generation stability, with a
slow teacher-forced likelihood improvement. More bits of the same cumulative
stream at the same architecture are unlikely to change the qualitative
behavior.

## Does it exceed what 11k parameters should allow?

The primary model has **11,217 parameters**, a **128-dimensional recurrent
state** (48 GRU + 5 × 16 bank dimensions), and a **64-bit raw history
window**. Per bit it performs roughly 11k multiply-accumulates; over 60B bits
that is ~6.7 × 10^14 operations. The parameters are the program; the state,
buffer and data are the runtime.

The apparent “beyond 11k” capability has four sources:

1. **Stateful computation.** The 128-dim state is updated at every bit. It can
   implement counters, integrators, finite-state machines, copy and
   multi-timescale filters without storing those behaviors as separate
   parameters.
2. **Explicit short-term memory.** The 64-bit window lets the model copy
   recent bits directly; the banks add slower state. The A→B delta experiments
   add a separate fixed-size associative state.
3. **Massive structured data.** 60B bits of noise, motifs, relations and text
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
