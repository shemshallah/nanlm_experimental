# v3.39 — Actual developmental continuation
v3.37 50M categorical control completed, native clean audit .51703567,
categorical lesion .54087672 (4.41% relative loss improvement).
Post-training causal and key differences zero, split 4.53e-6.
Other v3.37 arms pending. No promotion of episodic retrieval yet.

This revision is infrastructure for continued training, not another
architecture. Automatically runs when the named v3.38 workflow completes
successfully on master; manual dispatch accepts a successful parent run
ID while the weights artifacts still exist. Two actual full-size models
50/128M, episodic weights from v3.38 only. If the parent fails or artifacts
expire, no usable continuation. Not yet executed at publication.

Strictly verify parent checkpoint metadata, corpus SHA, original training
stream SHA by reconstructing its seed and excerpt. Reserve the conservative
old source span and select a disjoint source span for a new million-bit
noise-exposed stream. Start fresh AdamW and online state because v3.38
saved weights only, not exact training state. Native objective unchanged.
No audit/test corpus read by continuation; before/after dev clean/noisy
only. No claim of independent evaluation. No matched control continuation
because only episodic artifacts were retained by v3.38.

At midpoint, atomically save model, optimizer, recurrent/episodic state,
step cursor, metadata, Torch CPU RNG. Run one reference update, hash all
weights/Adam/state/RNG, discard live model/optimizer, reconstruct from
checkpoint, restore RNG, repeat identical update and require bitwise
fingerprints and equal loss. Sequential object lifetimes reduce peak RAM.
The checkpoint includes the deterministic stream recipe and cursor,
but not accumulated metric history, Python/NumPy global RNG (not used in
training loop), or GPU state. Exact restart check is for native CPU
training under the same software/thread configuration, not portable
across hardware. Final resume checkpoint replaces midpoint checkpoint
and includes full live training state; three-day artifact retention.
Manual later continuation needs a trainer that consumes this format
and either reconstructs the same stream or begins a new one; this script
verifies restore within its own run, does not expose arbitrary --resume.
1,048,576 additional bits per arm, total 2,097,152 bits per model including
parent. No new micro-model tests or GPU verification. Scheduled dependency,
not a current training result.
