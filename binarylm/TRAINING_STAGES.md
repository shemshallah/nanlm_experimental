# Primary training stages and the 11k-parameter question

## Completed stages

| Stage | Lifetime bits | Updates | Train loss | Val BPB | Val acc. | Teacher BPB | Free-run acc. | Byte dict. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v13 | 39.989B | 63,732 | 0.7941 | — | — | 0.1208 | 0.625 | 0.587* |
| v14 | 49.989B | 101,878 | 0.79254 | 0.84792 | 0.61557 | 0.1199 | 0.670 | 0.892 |
| v15 | 59.989B | 140,024 | 0.79419 | 0.84822 | 0.61550 | 0.1084 | 0.680 | 0.891 |
| v16 | 60→70B | interrupted | — | — | — | — | — | — |

\*v13 byte dictionary was measured with bit-level sampling, not the later
byte-level decoder; it is not directly comparable.

The third +10B (60B→70B) was launched on a fresh seed-1002 corpus. The Molab
sandbox terminated (HTTP 410) during the run; its checkpoint is not
recoverable. The v15 59.989B checkpoint is safe in the v1.15 release.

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
- **Free-running accuracy:** 0.625 → 0.670 → 0.680. The gains are
  diminishing: +0.045, then +0.010. A saturating projection is **0.685–0.690**
  at 70B–100B.
- **Byte-level dictionary hit:** 0.892 → 0.891. Flat.
- **Clean-text byte top-1:** 0.333 → 0.354. Small, noisy improvement.

The honest extrapolation is a plateau, not a capability jump. More bits of the
same cumulative stream at the same architecture are unlikely to change the
qualitative behavior.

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

The prepared longer-context arms are:

- `run_genmix_256`: 1B low-noise bits, window 256, batch 1024, lr 3e-4.
- `run_genmix_512`: 1B low-noise bits, window 512, batch 512, lr 3e-4.

They were queued behind the interrupted third +10B and did not run. They need
a new GPU sandbox. The commands are in the repository history and are ready to
launch.
