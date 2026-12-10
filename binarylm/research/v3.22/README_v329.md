# v3.29 — Integrated developmental routing
Combine v3.26 adaptive predictive depth and v3.25/27 hereditary structural
allocation in a single trained model. v3.28 evidence windows are not yet
integrated: they are under separate evaluation. The v3.26 50M adaptive
clean audit improves from 0.37326768 to 0.36735186; at 128M it regresses
from 0.36882506 to 0.37243468. No general promotion.

Correct v3.27 sibling symmetry defect: alternating coefficients over global
child index with even parent count (526) gives all children of a given parent
the same relative coefficient. v3.29 alternates by descendant generation
index, explicitly verifies second/first sibling coefficient ratio 5/3, and
records first sibling-pair weight divergence after training. This correction
does not invalidate prior numerical parity or training results, but those
results do not demonstrate intended sibling asymmetry.

Every arm starts at 50,215,701 with the same adaptive router active. After
65,536 bits, three expand to 128,014,917 with carried associative state and
optimizer moments. Uniform allocation, gradient allocation, or a joint
allocation: 50% uniform floor, 25% gradient evidence, 25% average prior
router responsibilities. Router mass is not proof of bank competence or
marginal capacity utility; shared-depth credit can favor earlier banks.
Growth retains total FF budget and doubles all addresses identically.
Corrected hereditary splitting is common to all growth arms. Fixed 50M
adaptive control. v3.28 fixed-wide adaptive arms share seed and stream as
external cross-workflow comparisons, not compute matched.

Full-size streaming, causality, normalization, growth parity, optimizer
membership, sibling coefficient conservation and newborn gradients checked.
Post-training parent-only lesion and sibling divergence measured.
262,144 bits/arm, 1024 updates, seed 32801; 65,536 ordinary evaluation bits
plus 32,768 lesion bits. CPU, legacy corpus; no checkpoints, no GPU proof,
no micro-model trials. No new results at publication. 
