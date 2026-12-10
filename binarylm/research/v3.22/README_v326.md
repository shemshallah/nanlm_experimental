# v3.26: predictive depth ensemble
Native v3.22 candidate, independent of unpromoted v3.23-v3.25 changes.
Instead of small activation residuals, each bank emits a complete next-group
distribution through the existing shared tied decoder. The group-level mixture
is normalized before the inherited eight-phase conditional bit lattice.
The fixed arm (named uniform) allocates 10% to each of banks 1-5 and 50% to
bank 6; this is uniform within earlier banks, not all six. The adaptive arm
uses the same prior plus a learned contextual 1052-to-6 router. Its initial
weights exactly match the fixed arm. Parent bypasses the ensemble. Active
arms deliberately do NOT preserve the parent prediction at initialization.
All three have the same registered parameter count, including the 6312
router parameters (inactive in parent/fixed). Expected 50,215,701 and
128,014,917 parameters. Fixed-wide 128M initialization, not live growth.
The extra shared decoder work is not compute-matched to parent.
Strict prefix/streaming/normalization checks and first router gradient are
asserted at both full sizes. Post-training lesion switches off the mixture.
No extra persistent state. 262,144 training bits per arm, 1024 steps,
65,536 ordinary evaluation bits and 32,768 clean lesion bits. Same seed and
legacy corpus files; no independent document-level deduplication, no new
training results or promotion at commit. The longer exposure changes random
start selection relative to v3.23-v3.25, so compare within v3.26.
CPU only; no micro-models, no checkpoints, no GPU verification.
