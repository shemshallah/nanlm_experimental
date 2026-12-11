# v3.36 — Native bit prediction and sidecar-independent learning
v3.34 partial 50M results: fixed audit .277730, constant .279429,
surprise .278319. Surprise neural audit .545633 vs fixed .548540,
but integrated clean audit regresses. Earlier adjacent forecast
alignment caveat applies. Do not promote variable write rates.
v3.35 pending. Retain aligned feedback parent for new test, do not
assume its superiority. No new universal promotion.

Add bit-level associative residual operator AFTER the phase lattice.
The native phase key (12*rank+1) and detached base log odds feed four
learned 64-dimensional normalized addresses. The key is inherited
detached; gradients train the new projection, not the original key
extractor through this route. Target r=(bit-p)/max(p(1-p),.125), clipped
to [-4,4], uses detached base forecast. At t, write only the previous
bit's completed residual using previous address; current address reads
updated memory. Exact triangular solve, beta=.5, four original retention
clocks, four bounded signed gains initialized zero. Initially reproduces
the aligned bit law within floating-point tolerance. Projection gradient
at initialization may be zero; gain gradient asserted. Dynamic memory
four 64x1 matrices per stream, previous addresses and residuals.
Not a closed-loop residual of the corrected law, and not exact Newton
logit learning. Native categorical v3.35 memory not incorporated before
evidence. No context counts enter bit memory.

2x2 factorial per size: memory off/on, mixed/native-only objective.
Mixed inherited -integrated-NLL term and -neural-NLL term plus .25
phase loss (negative log probabilities); native objective doubles neural
NLL, retains same phase coefficient, avoids context stats and external
fusion entirely during training. Equal nominal weights, not gradient
matched. Eval reports neural, integrated, and context-only baseline:
same online base Fusion and context counts but neutral neural logits.
This baseline is important because integrated loss may predominantly
reflect online statistical adaptation. Compare neural-only improvement
and increment above context-only, not just absolute integrated accuracy.
Training history integrated_bpb equals neural_bpb in native objective
(no external fusion). Lesions remove bit memory and parent composition.
Causality checks for both output and phase keys, split and normalization,
router/feedback and native bit gain gradients. Same registered params
per scale, formula parent+6318+256*(12*rank+2)+4. Rank=4 would give
50,228,511 / 128,027,727. No active parameter or FLOP parity between
memory on/off. Seed32301, 1,048,576 bits per arm, 4096 steps,
131072 ordinary eval bits; eight full-scale jobs. Same legacy corpora,
not independent evaluation. No checkpoints, GPU validation or micro
models. No measured v3.36 results at publication.
