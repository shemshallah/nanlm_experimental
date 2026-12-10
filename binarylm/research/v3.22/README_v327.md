# v3.27 — Hereditary structural differentiation
Native v3.25 follow-up. v3.25 evidence: adaptive audit 0.42753976 vs uniform
0.43150062, but fixed 50M development 0.47080254 beats all growth arms.
Experience-seeded growth beats uniform on all four panels. Single seed;
not promoted. v3.26 results still incomplete at publication.

New method: Net2Wider-style function-preserving replication of experienced
GELU neurons, with unequal descendant output coefficients. Each selected
parent retains half its old output column and shares half among descendants.
Coefficients sum exactly in real arithmetic; selected neurons and their
descendants contribute from the first forward pass, rather than relying on
zero-sum opposing newborn branches. Descendants share incoming parameters
initially by value, not by reference; unequal outgoing coefficients give
different incoming gradients in general. This is a standard widening
principle applied to the six-bank evidence allocation, not a claim of novel
Net2Wider mathematics. Existing associative growth and state migration
unchanged. Old outgoing AdamW moments rescaled heuristically, new moments
zero; optimization trajectory not preserved.

Each model begins at 50,209,389 parameters. 128M arms expand after 65,536
observations to exactly 128,008,605 parameters. Fixed 50M, prior seeded
growth, uniform hereditary allocation, adaptive hereditary allocation.
Same seed, stream, optimizer and 262,144 bits per arm; 1024 updates.
Matched final 128M sizes, not matched compute versus fixed 50M. Uniform
split versus adaptive split isolates bank allocation under the same
birth rule. Seeded versus adaptive split confounds birth rule, activation
gain and outgoing moment policy intentionally; no isolated attribution.
Top quarter ranking, equal parent/descendant mass and alternating weights
are experimental choices. Full-size numerical parity and causality,
streaming, normalization, coefficient mass, optimizer membership and
first-step newborn gradients asserted. No GPU verification, no checkpoints,
no new corpus deduplication. No completed v3.27 results at publication.
