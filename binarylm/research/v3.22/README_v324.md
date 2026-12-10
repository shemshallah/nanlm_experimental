# v3.24 — Prefix-causal associative operator transport

Independent native v3.22 candidate; v3.23 feedforward transport remains experimental
and is not activated here. No promotion or results at commit. The normal per-bank
resonance, four forgetting clocks, corrective update and feedforward paths remain.

For group t and bank i, the existing corrective solver supplies a callable read
operator R_i(t, q), equivalent to the causal prefix memory. The local arm reads
both its modal and raw sensory query through its own operator. The cross arm
evaluates its raw query through the immediately preceding bank's prefix operator
(same completed group), then combines that result with its ordinary read.
Bank 0 uses the local alternative in both arms. The gate is a bounded signed
conditional mixture with 3 learned coefficients per head: intercept, modal/raw
alignment and agreement between two reads. All gate coefficients initialize to
zero. The raw query is learned by the ordinary model, not fixed hand-coded data.
Gradient can propagate through the preceding associative solver; no detached
transport, no added persistent state, no target observation from a future group.
The existing solver's lower triangular prefix mask is essential. A final-chunk
memory applied to earlier rows would be invalid. This is adjacent-bank transport,
not an unrestricted cyclic graph or an autonomous structural allocator.

72 added registered parameters at both scales, expected 50,209,461 and 128,008,677.
Matched local and cross arms use the same extra read and same gate structure.
The v3.23 disabled parent runs use the same seed, train stream and budget, with
24 inert scalars instead of 72; this is a cross-workflow baseline, not perfectly
parameter-count-identical. Within this experiment the arms match exactly.
64-bit input parity/causality/split/normalization checks run at both full sizes
with nonzero gates for causal checks. First-update gate-gradient and finite
optimization checks are enabled. After training, a clean evaluation with
transport disabled measures reliance, not retrained ablation performance.
65,536 noise-augmented bits and 256 updates per arm; 32,768 normal evaluation
bits plus 16,384 lesion bits. Legacy corpus, one seed, CPU, no independent
document-level deduplication or GPU validation. Not a language-scale run.
No micro-model tests. No checkpoint saved. CUDA/mixed precision not verified.
