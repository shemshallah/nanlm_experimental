# v3.28 — Causal predictive-depth evidence
Native v3.26 continuation. At 50M, adaptive depth mixture reduces clean audit
loss 0.37326768 -> 0.36735186 and neural audit 0.62522798 -> 0.58717754;
noisy dev slightly regresses. 128M parent still incomplete at publication.
No promotion. v3.25 growth and v3.27 hereditary experiments remain separate.

Each completed group scores six previous next-group distributions. Centered
log likelihoods are clipped and accumulated over inclusive trailing 16 and
128 group windows, with zero history at stream start. Add bounded evidence
to the v3.26 learned router logits, then mix complete group laws as before.
Evidence uses detached laws; training gradients still flow through the
mixture and contextual router. Previous law and 128-row evidence history are
carried between chunks, distinct per stream. No target leakage: group j
scores predictions from group j-1 and affects only subsequent predictions.
Native phase posterior and associative solver unchanged. Evidence is
deterministic and does not add learned parameters. A scrambled-depth option
is provided but not in the initial matrix. Lesion disables evidence while
retaining learned router, plus the inherited parent-only lesion.
Full-scale causal/streaming/normalization checks with active pathways.
50,215,701 and 128,014,917 parameters expected. Same fixed-wide initialization
as v3.26. New seed 32801, six matched jobs, 262144 bits per arm, 1024 steps,
65536 ordinary eval bits. Evidence arms have extra evaluation for lesion.
Same legacy files, different training excerpt and initial weights. Not
independent corpus validation. Window sizes, clipping, weights are designed
choices. No GPU validation, no checkpoints, no micro-model runs. No measured
v3.28 results at publication. 
