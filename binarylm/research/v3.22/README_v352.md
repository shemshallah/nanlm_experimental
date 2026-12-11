# v3.52 — Learned hierarchical temporal abstraction
v3.49 and v3.51 running at publication. v3.47 contextual Newton and
v3.48 long trajectories replicated at both scales, but are online
prediction/sequence acquisition, not learned hierarchical representations.
This experiment uses actual v3.40 50M/128M weights (4,194,304 cumulative
training bits each), checksum verified and frozen. No old v3.43
interfaces transplanted to changed representations. Train only new field.

128 fast and 128 slow coordinates. Observation-dependent time constants
2..64 and 16..2048 bits, respectively. Fast update consumes native causal
features, forecast log odds, actual observation, error and surprise.
Slow update also consumes updated fast field. Both are read one bit later.
No segmentation labels, tokenizer or word boundaries. Diagonal affine
scan via associative doubling. Zero readout preserves parent predictions.
Local parameter-matched control retains identical learned candidates,
gates and decoder but removes accumulation beyond previous observation.
Normalization reduces amplitude confound, not identical dynamics.
Fast/slow/both read lesions; both-disabled retains learned feedforward
correction. No claim of emergent semantics. Training truncated across
256-bit chunks, recurrent state carried except stage boundary.

Four full-size CPU jobs. 1,048,576 bits per arm, clean then noisy
half, reset at boundary. New legacy excerpt starts 5,500,000;
4096 steps, seed35201. Same data/init across modes. Direct affine
reference and finite gradients; native parity, frozen fingerprints,
gradient flow into both clocks/projections, causal/normalization/split
including warm state. Dev and checksum-pinned WikiText valid clean/noisy,
external offsets eighth and five-eighth; validation reused, not test.
Save trained extension deltas, report real parameter counts and clock
ranges. No GPU changes or full-model v3.52 results yet.
