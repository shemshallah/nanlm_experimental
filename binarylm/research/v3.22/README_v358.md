# v3.58 — Transferable acquired evidence

All four v3.55 results: small 0.23..0.31% WikiText improvement from
raw tree, slight dev regression, unchanged generation; no promotion.
v3.56 native recovery and v3.57 geometric experiments active.
Use promoted v3.54 architecture, actual v3.40 50M/128M checkpoints.

A new stream normally starts with cold online memory. Test whether
genuine previous experience can be transferred as reusable acquired
knowledge independently of transient computational context.
Acquire on 262144 raw bits from either legacy TRAIN (offset 6800000)
or WikiText TRAIN (offset 16000000, disjoint from v3.56 span).
Both training files checksum-verified; never use validation for
priming. Compare cold, legacy-primed, WikiText-primed. No gradient
training. All use the same frozen trunk and frozen v3.43 projections.
Reset native trunk completely, ordinary comparison state completely;
reset persistent query tail/clock/contiguous write run, Newton query
code and clock, trajectory computational clock/query/active beam/
contiguous evidence run. Retain exact tags and sufficient moments,
arbitration history, Newton weights/covariance, verified source ring,
source timestamps and credit. Evidence clock remains independent of
query clock. No invented continuity between training and new stream.

Check acquisition fingerprint unchanged after transfer and branches,
exact native law parity on reset, causal and split equivalence,
normalization, source provenance. Fresh query for each segment and
each generation prompt; within validation, genuine observations
continue online acquisition (the same policy in all arms). Report
per-quartile loss, old source retrieval fractions and total support.
Same matched four 131072-bit validation panels per arm, 24 stochastic
32-byte samples per scale. No filters or greedy. No held-out test
used; results not independent of prior model selection. The training
prime is not a prompt and not gradient training; could help via
domain match or calibration, not proof of conceptual semantics.
CPU reference; repeated trunk execution deliberately isolates state
transfer, no new parameter or GPU performance claims. No user GPU
checkpoint changes. Full-scale results pending at publication.
