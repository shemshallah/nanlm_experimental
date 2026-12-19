# Segment-local online hierarchical residual memory

## Purpose

Test whether the useful online residual signal generalizes when exact causal
states are sparse. This is deliberately separate from the fixed Wiki-valid
source-memory protocol.

## Protocol

Each segment begins with an empty memory. For each byte, bits are processed
MSB first. A bit is predicted using only earlier observations. Immediately
after that prediction, the observed bit updates the residual memory. The
stored residual is always target minus the incumbent probability, not target
minus the corrected probability; the adaptive correction therefore cannot
train on its own intervention.

The exact-context baseline uses hierarchy widths `(2,)`. The hierarchical
candidate uses `(4, 2, 1, 0)`: four-byte context, two-byte suffix, one-byte
suffix, then context-free bit-index/observed-prefix state. The first eligible
level meeting minimum support and signed-coherence thresholds is selected.
The context-free level is a final fallback, not a separately trained model.

## Required comparison

Evaluate exact online baseline and hierarchical candidate independently on
each train-calibration segment and each of all eight canonical panel segments.
Reset state at every segment boundary. Tune only on train-calibration segments.
Do not exclude any Wiki-clean, Wiki-noise, Dev-clean, or Dev-noise panel from
the segment-local experiment. Report panel means and individual segments.

The first gate is recovery: the exact online baseline must reproduce the
previous segment-local online static result under the same logits, context
width, strength, count scale, support rule, and evidence gate. Only after that
matches should the hierarchical candidate be interpreted.

## Promotion criteria

Hierarchy must beat the exact online baseline on held-out clean panels, beat
its controls, and not regress either noise panel. A gain from broader fallback
alone is insufficient if a context-mismatch control obtains the same gain.
No checkpoint or canonical model weights are modified.

## Reproduction gate

The runner's default online calibration grid includes the previously selected
strength 0.2 and count scale 64. The exact two-byte mode is evaluated on both
Dev-clean windows. The report sets `online_exact_recovery_gate` only when its
Dev-clean mean delta is at most -0.0040 BPB (the previously reported result was
-0.004542). If this gate is false, `hierarchy_interpretation_valid` is false:
do not claim the hierarchy helped or hurt until the exact protocol's support
and evidence-gate settings have been reconciled with the prior diagnostic.
