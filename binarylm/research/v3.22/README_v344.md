# v3.44 — Cross-context predictive equivalence

Developmental promotion: v3.43 persistent residual memory is the default
parent for CPU research, using actual trained delta artifacts with their
exact v3.39 trunk. Preserve posterior as an external-validation candidate.
No replacement of v3.41 GPU trainer or user's running GPU checkpoint.
v3.43 four successful jobs: native dev clean loss
50M .377846 -> .344992 residual, .349512 posterior;
128M .377166 -> .346034 residual, .350939 posterior.
WikiText validation clean posterior .459615/.458065; residual
.463229/.461128, base .515302/.511221. Both variants improve all four
paired native panels over frozen parent. Residual best clean dev at both
sizes; posterior best external validation. Raw-only and 1024-reset
lesions regress clean dev at both sizes. No independent test re-use.
v3.40 50M clean native .348592 after 4,194,304 bits, 128M pending at
publication. User-reported T4 acceptance successful; separate lineage.

v3.43 exact tags can share experience only inside one sensory context.
v3.44 instead builds two soft learned partitions of native phase-key
and persistent-corrected log odds, 32 classes each, 2 different
softmax sharpnesses. Each past event contributes assignment-weighted
count, forecast residual and Bernoulli curvature. Query reads by its
assignment dot product. Exact 256-tag raw 8-bit history table, 2 heads
x 256 x 32 x 3 FP32 = 196608 acquired scalar moments (~0.79 MB/lane).
No collision, bounded state. Exclusive prefix accumulation, no target
leakage. All mode reads all past events; cross mode subtracts ALL
events with the same raw eight-bit history, both carried and within
chunk. This is a deliberately stringent transfer test, not evidence
of language concepts: different 8-bit tags may share shorter suffixes.
Residual prediction uses the frozen persistent-corrected law, not
its own corrected law. Regularized curvature denominator +4, bounded
logit innovation and zero-initialized learned gain. Two-way learned
router. 3311 new parameters (50*64 + (50+4)*2 + 2 + 1). Stored assignments can
become stale during training; fixed-coordinate statistics at eval.
Uniform-partition lesion removes learned geometry but retains same
router and gain, not a retrained or compute-matched control.
Reset every 1024 bits retains parent state; includes startup confound.

Train only new interface on actual 50/128M frozen persistent-residual
parents, verifying original trunk hash, delta metadata and frozen
parent fingerprints. 524288 bits each, 2048 steps, same seed34401 and
disjoint legacy training span [4900000,5424288); four full-size CPU
jobs. Paired original persistent prediction and corrected prediction
within same forward. Clean/noisy dev and WikiText validation; external
offsets quarter and three-quarter instead of previous first/midpoint
to reduce selection reuse. Same evaluation length 16384 bits at each
of two offsets. Record class assignment entropy, support and routing.
Causal split/normalization, active warm state and gradient tests;
operator-level exact same-tag exclusion test is not a micro-model.
No claim of measured v3.44 improvement yet. Parent residual deltas
must be used with matching v3.39 trunk; not directly portable to
the user's changing GPU weights.
