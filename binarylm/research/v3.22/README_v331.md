# v3.31 — Interbank predictive error
Retain v3.26 adaptive depth mixture, replicated at 50M: audit 0.373268
to 0.367352 (seed 32301), 0.370714 to 0.362483 (seed 32801).
Not a general default: 128M first-seed adaptive regressed and second-seed
parent is still incomplete. v3.29 completed, all measured first sibling
pairs diverged; uniform growth neural audit 0.607457 vs fixed 0.609641
but integrated loss regressed. No new universal promotion. v3.30
innovation 50M audit 0.360753 vs adaptive 0.362289, dev regression.

Inside each existing bank, keep its learned next-group law. At group t,
the earlier bank's law from t-1 defines the expected sensory embedding
in the shared tied decoder prototype space. Inject the observed-minus-
expected embedding into the next bank, before its associative update.
This is a causal feedback of completed observations, not a target leak.
The next bank still operates on its inherited representation plus the
error signal, and all six laws participate in adaptive depth prediction.
The earlier bank's decoded law is reused, not computed twice. Gradients
flow through the expectation within chunks; prior laws carried between
chunks are detached by the inherited trainer. Start-of-stream prior
uniform over 256 raw sliding group codes.

Three modes: adaptive (no interbank injection), sensory (observed minus
global prototype mean, same initial gain), error (observed minus
predicted prototype). Sensory control does not use contextual predicted
content; it is not compute-matched to error expectation matmul.
5 learnable scalar gains, range (0,0.5), initial .25. Same 6317 added
registered parameters across all arms, expected 50,215,706/128,014,922.
No new token dictionary or predictor sidecar; no external statistics
supplied to bank feedback. 5*256 previous log probabilities per stream
in active arms. The inherited external integrated context fusion remains
unchanged. Full-size causal/split/normalization checks, first-step router
and all feedback gradients, feedback RMS, final gains. Feedback lesion
retains adaptive depth mixture; parent lesion removes both. Lesions are
inference interventions rather than retrained comparisons.

Seed 32801, 262144 bits per arm, 1024 updates, 65536 eval bits and additional
clean lesion panels. Fixed-wide 50M/128M, not growing; integrate growth
after proof of predictive utility. No new corpus independence, checkpoints,
GPU verification or micro-model trials. Initial gains and comparison
choices are designed; no v3.31 results at publication.
