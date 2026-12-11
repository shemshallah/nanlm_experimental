# v3.54 — Consolidation repair
v3.53 50M jobs failed before model evaluation: load_interface omitted
the mode parameter (error reported missing th). Source inspection
also found protected Newton wrapper omitted trusted parameter while
passing it into the compiled kernel. Fix both signatures; do not
alter predictive algorithms or training weights. Add actual imported
operator preflight before full-scale evaluation: bind signatures,
protected-vs-original Newton exact parity, immutable coefficients
under speculative activity, strict prefix causality, protected
persistent collision isolation and chunk equivalence, arbitration
history freeze. Unit tests do not constitute a full-model benchmark.
Original 50M/128M, v3.39/v3.40 four-arm protocol unchanged.
No GPU changes. Existing v3.53 workflow updated in place.
Three archived checkpoints confirmed before repair; fourth pending.
Do not claim successful protected integration until actual jobs pass.
