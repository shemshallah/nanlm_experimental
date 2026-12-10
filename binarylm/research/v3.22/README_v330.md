# v3.30 — Signed predictive innovation

v3.27 completed: uniform split improves dev (0.397861 vs fixed 50M
0.399600); adaptive split regresses (0.404195). v3.28 at 50M, evidence
routing audit 0.364130 vs adaptive 0.362483; parent still running at
publication. v3.29 integration remains under test. No promotion.

Test alternative ways of composing six full next-group laws rather than
increasing bank size or adding weak residual gates. Arithmetic adaptive
mixture is the v3.26 control. Geometric pool uses the same six contextual
weights and normalizes weighted log laws. Signed innovation uses the first
law as a reference and adds gated consecutive depth log-law differences:
L = l_1 + sum_{i=1..5} a_i (l_{i+1}-l_i).
Then normalize temperature-scaled L. All a_i = 1 and inverse temperature
=1 recover final-bank law; all a_i =0 recover first-bank law. Contextual
a_i bounded (-1,2), inverse temperature bounded (0.5,1.5). Initial
a_i=0.5, temperature=1: geometric interpolation of first and last laws.
This is an expressive signed logarithmic pool in a difference basis,
not a guarantee of independent learned evidence or an additional memory
operator. Innovation and geometric arms have different initial forecasts.
The geometric pool may sharpen overconfident predictions; normalization
alone does not imply calibration.

Same 6312 trainable router parameters in each arm, same shared decoder,
no extra persistent state. Expected counts 50,215,701 and 128,014,917.
Active pathways tested for causal prefix invariance, chunk splitting,
normalization and first-router gradient. Log signed coefficients, absolute
magnitude, fraction negative, and neutral-coefficient and final-bank
lesions. Mean signed coefficients are NOT probabilities. Lesions are
inference interventions, not retrained controls. Six jobs at 1024 updates,
262,144 train bits per arm, seed 32801, same corpus/exposure as v3.28.
No independent held-out corpus or GPU verification, no checkpoints or
micro-model trials. Fixed initial weights, signed ranges and temperature
range are design choices. No measured v3.30 results at publication.
