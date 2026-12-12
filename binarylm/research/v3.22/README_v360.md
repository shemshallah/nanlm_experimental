# v3.60 — Selective acquired experience and native recovery
50M v3.56 both completed: ordinary vs recovery WikiText 3.091519
vs 3.061662; perturbed suffix 3.751868 vs 3.373311 (10.09%
reduction). Both legacy dev regress from 2.887. Valid UTF8 8/8
vs 6/8, neither proves coherent prose. Promote recovery as a
robustness candidate, not unconditional replacement. 128M pending.
v3.58 50M WikiText-trained prime 2.534280 vs cold 2.836873
(10.67% reduction); noisy 3.117338 vs 3.362915. Legacy dev
regresses. Cold 0/8 valid vs wiki prime 2/8. 128M pending.
v3.57 both finished, negligible gains, no promotion.
v3.59 all four failed at construction after signed geometry
preflight passed: missing mode argument fixed in train359.py.
Re-run unchanged four-arm experiment automatically.

v3.60 combines actual v3.56 50M trained control/recovery trunks
and v3.40 reference with v3.54/v3.58 evidence transfer. Verify
exact parent fingerprints, training provenance and interface
delta provenance; old v3.43 interfaces intentionally transferred
to changed neural weights (compatibility not established).
Same WikiText training-only prime offset 16000000, 262144 bits.
Reset all neural/query context. Acquire separately per checkpoint.
Compare cold, wiki-primed, equal mixture, fixed-share causal
adaptive selection. Reuse tested v3.55 selector ONLY, not trees.
Two independently evolving protected experiential branches
share a single native trunk pass. Verify exact inherited-law
parity to full original parent on cold and primed probes,
prefix/split/norm and frozen outer evidence fingerprint.
Selector updates only after genuine observation, freezes on
generated activity; query evolves. No domain label or oracle.
Identical 524288-bit four validation panels per lineage, report
quartile mixture weights and source fractions. Eight unconstrained
temperature1 samples per native/cold/wiki/adaptive arm.
No gradient training, no test split, no GPU changes.
All jobs pending; do not claim integration gain before results.
