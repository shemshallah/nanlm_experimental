# v3.25 — Evidence-directed live structural allocation

Native v3.22 continuation. v3.23 and v3.24 remain separate candidates.
50,209,389 initial parameters in every arm. At step 64 (16,384 observed bits),
three arms expand to 128,008,605 parameters without resetting the carried
associative state or existing AdamW state. Every bank doubles its address from
528 to 1056 using paired-memory differentiation; the total FF expansion is
35,376 dimensions across six banks. Uniform allocation is the control.
Adaptive allocation distributes half the extra pairs equally and half according
to standardized log EMA per-neuron gradient RMS, preserving even pair counts
and the exact total budget. Seeded allocation also initializes new opposed
neurons from high-sensitivity old neurons with small paired perturbations.
All new branches use the same 0.25 activation gain. New optimizer moments zero,
old coordinates inherited. Numerical function parity, streaming, causality,
normalized laws and optimizer membership checked at actual sizes.
The gradient score is a proxy, not proof of unmet capacity need. Growth timing,
gain, noise, allocation mix, and ranking quantile are experimental choices.
No pruning, learned growth trigger, GPU validation or checkpoint persistence.
The 50M parent does not grow. The 128M arms have the same final count and training
exposure, but unequal per-bank widths may change runtime. Existing v3.23 fixed
128M parent can serve as a cross-run reference (24 inert scalar difference).
65,536 bits and 256 updates per arm, 32,768 evaluation bits, reused corpus files,
one seed. No promotion or measured results at publication. No micro-models.
