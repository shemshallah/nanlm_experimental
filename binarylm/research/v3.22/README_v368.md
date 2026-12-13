# v3.68 — Symbiotic native + associative evidence

This branch layers a bounded transport-integrity signal into the existing
v3.67 prequential router. It preserves the gated native student and all
v3.63 evidence experts, while making the v3.65 transport index expose its
prediction-time support features to arbitration.

## Promoted configuration

- Gated student checkpoint published as Kaggle v5: weights hash prefix
  d71d1c17. Preserve the artifact and report as an immutable 4,096-step
  milestone; keep optimizer lineage with the native checkpoint.
- Router temperature: 0.7.
- Router reliability decay: 0.97.
- Contextual3 remains the robustness anchor.
- Transport365 remains an expert, never an unconditional output.

The temperature/decay values are promoted defaults based on the supplied
matched four-panel sweep. Explicit route arguments remain available for
controlled ablations.

## Symbiotic transport-integrity gate

The transport index already emits three retrieval horizons (short, medium,
long), each with:
- retrieval log-odds,
- normalized log support for the selected suffix matches.

The third feature channel is currently the log of normalized probability
mass, which is identically zero. The integrity gate deliberately ignores
it; it is not treated as a count or coverage measurement.

The Integrated transport wrapper now exposes those features to
RobustEvidence. The new symbiotic368.transport_integrity_bias computes a
bounded, prediction-time adjustment from:
- support for each horizon,
- agreement among the three retrieval horizons.

Only transport expert logits receive this adjustment. Native, contextual,
dictionary, and calibrated experts are unchanged. The adjustment is bounded
to +/-0.175 at the default strength. The router still predicts before it
observes the target, and its reliability state is updated only afterward.
Generation continues to freeze online reliability updates.

This is a first integrity heuristic, not a trained corruption detector.
High-support retrieval from a repeated or adversarial pattern can still be
wrong. It must earn promotion through clean/noisy held-out panels and
generation checks; do not assume it fixes all suffix-index corruption.

## Validation required

1. Python compile and router causality/split/freeze tests.
2. Transport365 cache and prediction parity tests.
3. Symbiotic gate boundedness, realistic support-range sensitivity, cross-horizon disagreement, and finite-output tests.
4. T4 evaluation on the gated student with fresh evidence acquisition.
5. Clean/noisy Wiki and dev panels, additional non-overlapping held-out
   segments, generation quality, host RSS, and GPU memory.
6. Compare contextual3, transport365, robust367 baseline, and symbiotic368.

No claim is made here that a T4 run has occurred or that BPB below 1.5 has
been achieved. The target is to reduce BPB while retaining no-regression
robustness, not to optimize a single clean panel.

## Next major training direction

After the hybrid gate is validated, continue the gated native student from
its saved optimizer state. Then consider a native auxiliary objective that
predicts transport support/reliability and contextual novelty, allowing
the trunk to learn when associative evidence is useful. Train this only from
causal, train-split features and compare against a matched native control.
