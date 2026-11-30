# Generation test: primary 39.99B vs 49.99B

The primary model is bit-level. Generation feeds a UTF-8 prompt as bits, then
samples the next bit autoregressively from the Bernoulli logit. The generated
bits are decoded back to UTF-8 with replacement for invalid sequences.

This is the first generation test, not a claim of fluent text generation.

## Setup

- Checkpoints: `run_v13_10b_64/final.pt` (39.99B) and
  `run_v14_10b_cont/final.pt` (49.99B).
- Prompts: `The `, `In the beginning, `, `Memory is `, `It is a truth `,
  `When the `.
- Seeds 1, 2, 3; temperatures 0.6 and 0.8; 32 bytes per continuation.
- Greedy run: temperature 0.01.
- Teacher-forced score on:
  `The history of human knowledge is a history of memory and of the tools that carry it.`

## Metrics

| Model | Sampling | Printable | Dict. hit | Rep4 | Replacement chars | BPB | Byte acc. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 39.99B | T=0.6/0.8 | 0.842 | 0.587 | 0.017 | 2.07 | 0.2708 | 0.3765 |
| 49.99B | T=0.6/0.8 | 0.858 | 0.636 | 0.006 | 1.47 | 0.2741 | 0.4000 |
| 39.99B | greedy | 1.000 | 0.947 | 0.568 | 0.00 | — | — |
| 49.99B | greedy | 1.000 | 0.860 | 0.407 | 0.00 | — | — |

The 10B continuation improves surface statistics: more printable output,
higher dictionary hit rate, fewer invalid bytes and less four-gram repetition.
Teacher-forced BPB is essentially flat; byte accuracy improves from 0.3765 to
0.4000. The model has strong local byte/word structure—random byte accuracy is
~0.004.

## Samples

39.99B, T=0.6/0.8:

- `The ` → `of the anal potentially genera o`
- `The ` → `of vagheries, we quarbree dess m`
- `The ` → `produced memary the condited and`
- `In the beginning, ` → `states of higher`
- `Memory is ` → `production +�C)\x03`

49.99B, T=0.6/0.8:

- `The ` → `of we conserved with resule the `
- `The ` → `of vae ence invariants formula m`
- `The ` → `produced memary tomucimants dark`
- `In the beginning, ` → `superstable conf`
- `Memory is ` → `the present obta`

Greedy:

- 39.99B `The ` → `consider construction of the con`
- 39.99B `In the beginning, ` → `and and and and and and and and `
- 49.99B `The ` → `considered are and and and and a`
- 49.99B `In the beginning, ` → `the consideration of the conside`

## What this establishes

- The model has learned local English morphology and word statistics; the
  samples are not random bytes.
- Sampling produces diverse but incoherent fragments; greedy produces
  printable but repetitive loops.
- Free-running generation drifts. The 64-bit window, the 45% noise share of the
  cumulative stream, and independent bit sampling all limit coherence.
- The 10B continuation improves surface quality and byte accuracy, not
  long-range composition.

## Next

1. **Byte-level beam/constrained decoding.** Score all 256 byte patterns under
   the model and keep a beam; this prevents invalid bytes and reduces drift.
2. **Text-only adaptation phase.** Fine-tune on clean text with a low noise
   share for generation, while preserving the primary representation.
3. **Larger generation context.** The 64-bit window is 8 bytes; a longer window
   or a byte-level head is needed for sentence-scale coherence.
4. **Repetition penalty / top-p at byte level** to address greedy loops.
5. **Free-running drift curve.** Compare teacher-forced vs free-running bit
   accuracy over positions to quantify compounding error.
