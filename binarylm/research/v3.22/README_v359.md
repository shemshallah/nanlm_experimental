# v3.59 — Learned predictive error geometry
First v3.57 50M result: tolerant source support 94.7% vs 24.1%
exact, clean WikiText 2.830148 vs consolidated 2.836873 BPB; noisy
dev slightly regressed. No promotion. v3.56, v3.57 128 and v3.58
pending. Use frozen promoted v3.54 on actual v3.40 weights.

Four trainable 32-dimensional normalized signed address fields
derive from native causal features and native, trajectory, context,
and consolidated log odds. Read past prediction residuals through
a differentiable strict-prior delta-rule solve with four decay
rates (.9,.99,.999,.9999). State acquisition driven by genuine
observed x minus parent probability. No exact raw tags. The model
learns similarity according to prediction-error usefulness rather
than Hamming distance. One shared feature projector, per-head
local prototype and read router. Local control uses exactly the
same trainable parameters and computes the same memory update,
but omits associative read. Associative arm adds it before
readout; final gain initialized zero. Learned state detached
across chunks and may drift with address updates. Within chunk,
gradients flow through prior genuine residual associations.
Frozen parent unaffected; no claim of intrinsic semantic emergence.

All-observed strict triangular prior (not inclusive read),
direct recurrence comparison in float64, causality, split,
normalization, finite gradient checks. Hypothetical activity
reads acquired memory but does not decay or write it; protected
parent snapshot unchanged. Native trunk still advances.
Four full-size CPU jobs, 524288 genuine training bits per arm
from checksum-pinned WikiText TRAIN offset 24000000, clean then
noisy half with state reset, 2048 updates. Same data/init and
parameter count within scale. Evaluate matched parent law and
extension on dev and WikiText VALID clean/noise (32768 bits
per segment, not the earlier 65536; compare within this run).
Associative read lesion on clean dev/WikiText. Four unconstrained
temperature1 prompts. Report gains, actual trainable count and
gradients; save delta only. No independent held-out test, no
GPU checkpoint changes. New results pending.
