# Segment-local online hierarchical residual memory

## Purpose

Test whether the useful online residual signal generalizes when exact causal
states are sparse. This is deliberately separate from the fixed Wiki-valid
source-memory protocol.

## Protocol

Each segment begins with an empty memory. For each canonical byte, bits are
processed MSB first. A bit is predicted using only earlier observations.
Immediately after that prediction, the observed bit updates the residual
memory. The stored residual is always target minus the incumbent probability,
not target minus the corrected probability; the adaptive correction therefore
cannot train on its own intervention.

The exact-context baseline calls the original implementation in
`binarylm/online_residual_memory.py` directly with pinned
`context_bytes=2`, `strength=0.2`, `count_scale=64`, and
`max_correction=0.15`. The canonical evidence mask
`(ex >= 12) | (rss > 0.05)` gates both corrections and memory updates; every
bit is still scored (loss is not masked). Full raw byte streams provide
causal keys, and a key with one prior observation is eligible. The exact
baseline is checked against the previously reported T4 reference on all four
canonical panels and both sign-destroyed and mismatched-context controls.

The hierarchical candidate uses widths `(4, 2, 1, 0)`: four-byte context,
two-byte suffix, one-byte suffix, then context-free bit-index/observed-prefix
state. It keeps the identical masked event stream, incumbent residual updates,
causal update order, full-stream causal keys, and incumbent probability base;
only the context width that supplies a correction differs. The first eligible
level (`t >= width` and at least one prior masked observation in its state) is
selected. The context-free level is the final backoff fallback, not a
separately trained model.

Calibration uses only `train_calib__0..3` over `strength in {0.1, 0.2, 0.4}`
and `count_scale in {32, 64, 128}`. No validation or Dev panel is used for
selection.

## Stage gates and reporting

Stage A is the exact-reference recovery gate. The runner compares all four
exact panel means and both controls to the pinned original T4 result with a
`1e-4` BPB tolerance. If this gate fails, the hierarchy is not evaluated and
the report is marked invalid.

`scripts/check_online_exact_parity.py` reproduces Stage A directly from the
saved T4 canonical logits and cached m2 evidence arrays before any hierarchy
campaign is interpreted.

Stage B reports per-panel and per-segment results, controls, and per-level
`selected_events`, `coverage`, `mean_support_when_selected`,
`bpb_contribution`, and `stored_states`. Positive `bpb_contribution` means a
BPB reduction; summing levels equals `-delta_bpb`.

A hierarchy result is rejected when it fails Stage A, fails to beat both
controls on any panel, fails to beat the exact reference on either clean
panel, regresses either noise panel relative to the incumbent, or is dominated
by the context-free level. Context-free dominance means the width-0 absolute
BPB contribution is a strict majority of the summed absolute contributions of
all levels on any panel; the runner reports the share and dominated panels.

No checkpoint or canonical model weights are modified, and PR #20 remains a
draft research candidate.
