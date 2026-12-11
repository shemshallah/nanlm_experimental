# v3.48 — Persistent trajectory continuation
CPU-only architectural candidate, no changes to user's GPU checkpoint.
v3.47 still running. Prior memory learns statistical next-bit laws;
v3.48 acquires reusable continuation pointers. Exact 12/16/24/32/48
bit suffix tags, two most recent sources per collision-checked slot,
32768 slots per head. A match can extend backward up to 256 bits
within available history. Up to four distinct best pointers are
retained; advance only after observed bit agrees, recruit new sources
as contexts recur. Read target from strictly earlier source before
current observation. Repeat/overlap allowed when source already
observed. No tokens, no string or word dictionary, no external corpus
lookups. This is an engineered LZ-like copy mechanism, not evidence
of emergent semantics. Expert confidence depends on match length;
discounted soft-count arbitration updated with actual completed
observations, not exact Bayesian inference. Zero additional
gradient-trained weights. Different horizon capacities require
different ring sizes, otherwise matched operators. State includes
~3.93 MB tags/pointers plus ring and small beam/credit per arm/lane.
Direct-mapped eviction limits retention despite ring capacity.
Both tested horizons run concurrently on one trained trunk, not
an efficiency comparison. 1024 vs 262144 past bits; effective
available history limited by segment length. Long horizon can
retrieve only earlier observations in the same stream, no training
corpus carry-over. Short arm can retain short active matches.
Run arithmetic unit check on repeated random 2048-bit motif:
split and immutable state exact, causal prefix exact, long memory
must beat short on repeat portion by .3 bits/bit. Synthetic test
is not evidence of text benefit. No local execution claimed.
Full trained 50/128M checkpoint comparison on the same v3.45
validation panels, 524288 scored bits per scale, eight output laws.
Report support fraction, match length, source distance, gate weight
conditional on a match. Same prompts and seeds, unconstrained
temperature1 generation for base/short/long. No new test-corpus
use; repeated validation selection. No micro neural model trials.
Promotion requires material matched long-vs-short improvement and
no material clean/noisy regression relative to adaptive parent;
generation evaluated separately. Pending at publication.
