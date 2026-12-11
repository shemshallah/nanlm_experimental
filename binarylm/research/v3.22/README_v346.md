# v3.46 — Closed-loop predictive assimilation

v3.45 50M completed (128M pending at publication): long clean dev
native/residual/posterior/adaptive2048 BPB 2.870082/2.605507/2.615098/
2.594227. WikiText valid 3.979138/3.554678/3.498583/3.499010.
Native and residual identical on two unconstrained 32-byte samples
(both valid UTF8); posterior neither valid. Tiny generation sample,
not quality proof. Retain residual and posterior, adaptive as candidate.
v3.44 small gains not promoted. User's reported GPU v3.41 lineage
remains entirely unchanged. v3.40 128M still pending.

Hypothesis: v3.43 residual updates remember fixed-trunk errors, v3.45
arbitrates fixed operators based on observed likelihood, neither learns
the error made by its own combined prediction. v3.46 adds genuine
closed-loop local logistic adaptation. Five features: intercept,
bounded base log odds /4, and bounded innovations from native,
residual and posterior laws relative to adaptive2048. The online
prediction is z_base + sum_h w_h dot f_h (bounded correction).
Global head, plus optional exact 4/8/12-bit contexts. Raw tags are
direct-addressed, no collisions. Full 5x5 inverse curvature per head
with Sherman-Morrison Bernoulli Fisher update, .25 identity prior,
damped .5 Newton coefficient step, weights bounded +/-3, correction
bounded +/-4. Context features scaled .5. Block diagonal across heads,
approximate bounded online Newton, not exact Bayesian inference or
full logistic MLE. Actual emitted probability drives each update.
Read-before-write strict causality, no current bit used in forecast.
State copies on entry permit speculative generation without mutation.
Float64 CPU reference via Numba, torch FP32 normalized output.
No GPU implementation or additional gradient-trained parameters.
Context state: 4369*(5+25)*8 = 1,048,560 bytes/lane plus cursor;
global state 240 bytes/lane plus cursor. Both arms evaluated in same
forward, extra compute/state is not matched. Online weights are
acquired during each stream and reset for each segment.

Actual v3.39 trunks and v3.43 deltas, strict metadata and weight
fingerprints, unchanged weights. All eight predictors compared on
same 345 long panels (131072 bits per panel; 524288 per model),
clean/noise dev and verified WikiText validation, no test split.
All six old laws retained for comparison. Repeated validation used
for selection, not independent test. Unit checks of strict prefix,
chunk equality, branch immutability and response to observed bit.
Full model causal/normalization/split checks; compare shared trunk
against standalone persistent models. Generation same two prompts,
temperature 1, 32 bytes, residual/adaptive/global/context. No greedy
sampling or character validity filter. Report actual raw bytes.
No training optimizer updates; online state updates use completed
evaluation observations, explicitly prequential. Not frozen-state
evaluation. Two full-size CPU jobs, no micro-models. No measured
v3.46 improvement at publication.
