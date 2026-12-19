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

## Held-out SSCF runner

`scripts/evaluate_sscf_prequential_residual_memory.py` now connects the
memory to the real `SSCFUnifiedSystem.predict_bits` path. It uses the final
routed conditional-bit logits, not an individual expert's outputs.

The runner builds the memory only from `wiki_valid_clean__0`, with a four-byte
preceding context, then excludes that source window from all reported evaluation
rows. It evaluates the other Wiki-valid clean/noise and dev clean/noise windows.
Correction strength and support scale are selected on the four train-only
calibration windows. It writes source, checkpoint, base-checkpoint, and m2
SHA-256 fingerprints plus the selected grid and per-segment controls.

Example:

```bash
PYTHONPATH=. python scripts/evaluate_sscf_prequential_residual_memory.py \
  --m2-data /content/data/m2_data.npz \
  --wiki-train /content/data/wiki.train.raw \
  --wiki-valid /content/data/wiki.valid.raw \
  --dev-file /content/data/dev.txt \
  --base-checkpoint /content/checkpoints/bytectx50m_v3c.pt \
  --sscf-checkpoint /content/checkpoints/sscf_unified.pt \
  --out /content/adapter/results/t4-prequential-residual-memory.json \
  --device cuda
```

**Provenance caveat:** this is a disjoint-window design only if the supplied
`wiki.valid.raw` file was genuinely excluded from the training history of the
SSCF checkpoint and its adapters. The runner records hashes but cannot prove
that historical fact. Verify the checkpoint's training manifest before
accepting the result. The source window and its paired noisy variant are both excluded from evaluation: the noisy variant is synthesized from the same underlying clean source bytes. The remaining paired clean/noisy windows are retained as distinct benchmark panels.

## Remaining limitation

The repository now has the aggregation implementation, correctness tests, and
an end-to-end SSCF evaluation runner. The runner also reports panel means and a fail-closed promotion gate: Wiki-clean below 1.10 BPB, no regression on any reported panel, and a win over both sign-destroyed and mismatched-context controls. The source window and its paired noisy derivative are excluded. No GPU efficacy result has yet been run.
Do not interpret this as a promotion or as evidence that residual memory
improves BPB. If validation-source disjointness cannot be established, the
runner must not be used to make a scientific claim; the next alternative is
capture of genuinely pre-update predictions in the original SSCF training
loop.


## Temporal residual field

The same source partition can also be represented as chronological blocks of
causal residual state. `binarylm/temporal_residual_field.py` stores
per-state, per-block signed residual, absolute residual, and support. At query
time it applies exponential recency weighting and a signed-coherence gate.
The coherence is the absolute weighted signed residual divided by the weighted
absolute residual: alternating directions cancel, while a persistent
direction remains available for correction.

Fractional effective support is intentional under decay. The correction
preserves the weighted residual mean and uses fractional support only in the
confidence factor; it must not accidentally divide the mean by one when
effective support is below one.

The end-to-end runner now evaluates static and temporal memories on the same
source, calibration windows, evaluation windows, and final SSCF logits. Each
method selects its own fusion settings from the same train-only calibration
set. Temporal controls include block-sign destruction and context mismatch.
The promotion gate requires temporal BPB below 1.10 on Wiki-clean, no panel
regressions, a win over both temporal controls, and a strict win over static
residual memory on every reported panel. This is intentionally difficult to
pass; no architecture is promoted on complexity or one-panel gains.

The source clean window and its paired noisy derivative are removed through a
tested exclusion helper before any evaluation loop. The runner also asserts
the exclusion contract in the saved result by reporting the excluded pair.
