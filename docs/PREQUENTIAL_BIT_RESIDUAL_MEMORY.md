# Prequential Bit-Residual Memory

Status: isolated research implementation; no canonical model/checkpoint changed.
Base lineage: universal corpus adapter branch, based on canonical master
`5d89875e4518d9f5f34acdd2d63a2fd3c1a43be9`.

## Hypothesis

Exact next-byte frequency retrieval did not provide complementary information
to final SSCF predictions. This experiment stores a different signal: the
incumbent's signed conditional-bit prediction residual, indexed by exact
preceding-byte context and the already-observed prefix of the current byte.

For bit (b), with target (y_b\in\{0,1\}) and incumbent probability
(p_b=\sigma(z_b)), store (r_b=y_b-p_b). A lookup returns accumulated
signed residual, absolute residual and support. The correction is

[
p'_b=\operatorname{clip}\left(p_b+
\lambda\frac{n}{n+\tau}\frac{\sum r_b}{n},
\epsilon,1-\epsilon\right).
]

It is bounded in probability space and converted back to a logit. Zero support
is an exact identity operation. The key includes the context bytes, bit index,
and observed prefix bits; later target bits cannot affect earlier-bit keys.

## Leakage contract

This is the central scientific constraint. A residual memory built from
in-sample predictions of a model that has already trained on those targets is
not accepted as evidence of generalizable error correction.

The builder requires one of two explicit protocols:

- `prequential`: each prediction was emitted before its corresponding target
  was used for an optimizer update.
- `disjoint`: the residual source partition was never used to train the
  checkpoint that generated the logits.

The code checks that the protocol is declared and records source/checkpoint
SHA-256 fingerprints. It cannot independently prove the history behind a
caller-supplied declaration. Provenance must be established by the runner and
audited. In particular, the current SSCF Wiki-trained checkpoint must not be
used to generate residuals from Wiki train and then label them disjoint.

## Implementation

- `binarylm/prequential_residual_memory.py`: exact state-key construction,
  residual aggregation, lookup, bounded correction, controls and metrics.
- `binarylm/test_prequential_residual_memory.py`: prefix causality, identity
  fallback, sorted-key persistence, provenance rejection and control metrics.
- `scripts/build_prequential_residual_memory.py`: builds an NPZ residual table
  from a prediction artifact with `contexts`, `targets`, and `logits`.

Input prediction artifact:
- `contexts`: uint8 [N,C], C in [1,6]
- `targets`: uint8 [N]
- `logits`: finite float [N,8], causal predictions before observing each
  target byte.

## Evaluation gates

Compare incumbent, true residual memory, sign-destroyed residual control, and
mismatched-context control on the same aligned rows. Calibrate only on a
permitted train-only calibration stream that is itself excluded from memory
construction. Report clean/noise panels, support bins, coverage, and fraction
of individual bit predictions whose probability error actually decreases.

No promotion based on a single aggregate. Require clean improvement, no
regression on canonical noise/dev panels, and the true residual memory to beat
both controls. Keep canonical SSCF source and weights untouched.

## Current limitation / next integration step

This commit implements the memory and its correctness tests, not a model-runner
hook that emits pre-update logits. The next required piece is an instrumented
prequential pass in the actual SSCF training lineage (or a verified disjoint
source/checkpoint pair). Do not run the builder against ordinary in-sample
Wiki predictions. Until the prediction artifact is produced with auditable
ordering, there is no valid GPU efficacy experiment to report.
