# Generation tests: bit level, byte level, adaptation and drift

The primary model is a bit-level next-bit predictor. Generation is hard:
errors compound, and the model was trained on a cumulative stream with 45%
noise. These tests establish the baseline and the first decoder improvements.
No greedy decoding is used.

## 1. Bit-level sampling

Prompt as UTF-8 bits, sample each next bit, decode bytes with replacement.
5 prompts, seeds 1–3, temperatures 0.6/0.8, 32 bytes.

| Model | Printable | Dict. hit | Rep4 | Replacement | BPB | Byte acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 39.99B | 0.842 | 0.587 | 0.017 | 2.07 | 0.2708 | 0.3765 |
| 49.99B | 0.858 | 0.636 | 0.006 | 1.47 | 0.2741 | 0.4000 |

Samples are word-like but incoherent; greedy becomes printable but loops.

## 2. Byte-level top-p decoding, no greedy

At each byte, all 256 candidate bytes are scored by running the model over
their eight bits. A nucleus is sampled from the byte scores, with a repetition
penalty over recent bytes. This guarantees valid printable ASCII and removes
bit-level invalid-byte drift.

Primary 49.99B, 5 prompts, seeds 1–2, temperatures 0.3/0.5, 32 bytes:

- printable **1.000**
- letters **0.855**
- dictionary hit **0.892**
- four-gram repetition **0.021**
- replacement characters **0**

Examples:

- `The ` → `consideration of the such discus`
- `The ` → `consideration for the standing f`
- `The ` → `of consideration of the energy o`
- `Memory is ` → `and for the invariant superconsi`
- `Memory is ` → `and for the invariant allowing o`

This is a major surface improvement: valid words, no invalid bytes, much higher
dictionary hit. It is still local word salad, not sentence-level composition.

Beam search (beam 4, non-greedy) is printable but collapses to loops such as
`construction of the construction`; top-p with repetition penalty is better.

## 3. Text-only adaptation

A clean text-only bitstream was built from the same raw sources (UTF-8 bytes,
no noise, no relational layers) and used to fine-tune the 49.99B primary for
500M bits at window 128.

- Final clean-text validation: **0.37874 bits/bit**, accuracy **0.87773**
- Teacher-forced text probe: clean-context byte top-1 **0.365**, mixed **0.0625**
- Byte-level top-p generation: printable 1.000, letters 0.819, dictionary hit
  **0.737**, repetition 0.040

Adaptation improved clean-text BPB but **did not improve generation** over the
primary: dictionary hit fell from 0.892 to 0.737. The adapted model overfits
common clean-text fragments and loses some of the primary's lexical diversity.
500M bits at 1,907 updates is a short adaptation, not a replacement for the
cumulative lineage.

## 4. Teacher-forced vs free-running drift

A held-out validation passage (conformal field theory) was used with a 16-byte
prompt and 512 generated bits.

| Model | Teacher acc. | Free-running acc. | Teacher BPB |
| --- | ---: | ---: | ---: |
| 39.99B | 0.965 | 0.625 | 0.1208 |
| 49.99B | 0.957 | **0.670** | 0.1199 |
| Text-adapt | 0.932 | 0.686 | 0.1730 |

The 10B continuation improves free-running stability (0.625 → 0.670) and the
teacher-forced BPB slightly. The drift curve shows the 39.99B model collapsing
to ~0.44–0.53 bit accuracy after 350 generated bits; the 49.99B model stays
around 0.59–0.72. The text-adapted model is stable but has worse teacher BPB.

## 5. N-gram blocking and the low-noise arm

Byte-level top-p with a 4-byte no-repeat block was run on the 60B primary and
on a 1B low-noise generation arm. No greedy decoding.

| Model | Printable | Letters | Dict. hit | Rep4 |
| --- | ---: | ---: | ---: | ---: |
| Primary 60B | 1.000 | 0.844 | 0.891 | 0.000 |
| Low-noise arm | 1.000 | 0.833 | 0.860 | 0.000 |

N-gram blocking removes four-gram loops and produces more varied fragments:

- Primary 60B: `construction of the conformal de`, `gauge are consider completed cor`, `and of the obtained models to an`
- Low-noise arm: `constraints model the singular a`, `the formalistic string of space`, `the string and theory of this of`

The low-noise arm does not clearly beat the primary on dictionary hit and still
produces malformed fragments. N-gram blocking solves repetition, not
composition.

## 6. What this establishes

- The model has strong local byte/word structure: byte accuracy 0.40 vs ~0.004
  random; byte-level dictionary hit 0.89.
- Byte-level top-p decoding is the right first decoder: it removes invalid
  bytes and produces real words.
- There is no sentence-level coherence yet. The 64-bit window (8 bytes), the
  45% noise share, the 11k-parameter model, and independent local decoding all
  limit composition.
- Clean-text adaptation alone does not solve generation; it can reduce lexical
  diversity.
- The 10B continuation improves free-running stability, not just surface
  statistics.

## 7. Next

1. **Diverse beam / coherence-aware decoding.** Top-p is local; add a
   sentence-level score or a byte n-gram diversity penalty.
2. **Longer context or byte-level head.** The current model sees 8 bytes; a
   byte-level recurrent head or a larger window is needed for phrase planning.
3. **Clean-text adaptation with a lower LR, more data and regularization.**
   500M bits is too short and overfits common fragments.
4. **Train on text with less noise for a dedicated generation arm**, keeping the
   cumulative primary separate.
5. **Evaluate on held-out text with BPB, byte accuracy, repetition and human
   readability**, not samples alone.


## 8. Byte attention over state sequences

A causal transformer over the **sequence** of 128-d binary states at byte
boundaries is the readout that works. Full held-out text:

| Byte readout | History | Byte top-1 | Byte CE |
| --- | ---: | ---: | ---: |
| Bit-product baseline | 64 B | 0.4819 | 1.9775 |
| Single state, 25k head | 1 state | 0.386 | 2.216 |
| Attention | 128 B | 0.5286 | 1.6500 |
| Attention | 256 B | 0.5372 | 1.6123 |
| Attention | 512 B | 0.5449 | 1.5804 |
| Joint bit + byte attention | 64 B | 0.5574 | 1.5337 |

Joint training gives the best local composition: 3-gram hit 0.397 versus
0.16–0.32 for bit decoders, but 4-gram hit is still only ~0.03. Samples at
temperature 0.3:

- `The ` → `state for the continues of this producti`
- `In the beginning, ` → `and I was to her and, I said too my face`
- `The theory of ` → `the proposed theory of this because in t`
- Attention 512 B, `The ` → `state for the string of this constructio`

This is phrase- and clause-level improvement, not sentence planning. The
single-state bottleneck was temporal compression; attention over states fixes
part of it. See `BYTE_ATTENTION.md`. No greedy decoding was used.


## 9. Context-32 branch

Matched 30-sample byte-level generation (five prompts, three seeds, two
temperatures, 4-byte n-gram blocking):

| Model | Printable | Rep4 | Dictionary hit |
| --- | ---: | ---: | ---: |
| v17, ctx64, 80B | 1.000 | 0.000 | 0.866 |
| ctx64, 90B control | 1.000 | 0.000 | 0.903 |
| ctx32, 90B | 1.000 | 0.000 | **0.926** |

Most of the apparent context-32 generation gain was the extra 10B of training:
the matched 64-bit control also improves to 0.903. Context 32 adds only ~0.023
dictionary hit, while losing teacher-forced BPB (0.10706 vs 0.10464),
free-running bit accuracy (0.560 vs 0.600) and fixed-text byte top-1 (0.48009
vs 0.48466). The 64-bit context remains the primary; context 32 is a
generation-tilted branch. See `CONTEXT_ARMS.md`.


## 10. State-scaled generation

Widening the recurrent state to 320 dimensions (185k parameters) and continuing
for 10B bits produced the best generation so far:

| Model | Params | Byte top-1 | Dict. hit | Rep4 |
| --- | ---: | ---: | ---: | ---: |
| v18, 11k, 90B | 11,217 | 0.4847 | 0.903 | 0.000 |
| state-176, 100B | 33,969 | — | 0.909 | 0.000 |
| state-240, 100B | 185,169 | 0.6096 | **0.956** | 0.000 |
| state-240, 110B | 185,169 | **0.6140** | 0.924 | 0.000 |

Samples at T=0.3:

- `The ` → `constraints on the corresponding`
- `The ` → `continuum formulation of constra`
- `The ` → `algebraic structure for the case`

The fragments are still not sentences, but the byte-level readout and word
validity improve substantially. See `STATE_SCALING.md`.
