# v3.40 — Continued native curriculum
v3.37 native clean audit categorical/episodic: 50M .517036/.495210,
128M .547805/.514968. Both raw-only and no-episode inference lesions
regress neural audit. v3.38 seed33801: 50M .551711/.507366, 128M
.540971/.549689. WikiText clean native bits/byte: 50M 4.235413/4.206462,
128M 4.101860/4.138680. Mixed results at 128M; retain both pathways as
development candidates, not universal production default. Four of eight
unconstrained sampled 16-byte sequences valid UTF-8, not coherent text.
All four v3.38 weight reloads exact. v3.39 both episodic continuations
passed exact restart (weights, Adam, recurrent state, RNG, loss).
Native clean dev before/after: 50M .394257/.377846, 128M
.394105/.377166. Both clean/noisy dev improved. Parent run 48723070902.
Both full checkpoint artifacts verified present before publication.
v3.39 completed 2,097,152 cumulative bits per model.

v3.40 uses those actual checkpoints, verifies all four fingerprints
against recorded final digests, retains optimizer moments and weights.
Resets recurrent state once at the discontinuous new source span
rather than assuming the intervening bits were experienced. The two
earlier source spans are conservatively excluded. Four equal 524288-bit
stages alternate clean/noise, with fixed independent seeds for gaps;
total 2,097,152 new bits, 8192 updates, 4,194,304 cumulative per model.
Stage source offsets are disjoint; noise insertions mean some source
bits are skipped at boundaries. Retains online state through stage
boundaries. Native objective, existing architecture unchanged. No
matched all-clean or all-noise curriculum control, so cannot isolate
the benefit of this curriculum. No new test corpus access; evaluate
same development panels before/after and four 32-byte non-greedy
samples at fixed temperature and seed, not a formal generation metric.
Checkpoint every 2048 updates with model/Adam/state/cursor/RNG and
metric history, atomic rename, optional --resume path validates metadata
and resumes that stream. Midpoint resume interface not yet executed;
v3.39 verified one-step exact restart, not universal portability.
Seven-day retention for the new full checkpoint, including on failure
if a checkpoint has been written. Parent artifact expires Dec14 UTC;
workflow requires it. No GPU proof, no micro-models, no measured v3.40
results yet. No new architecture in this revision; prioritize training
and provenance over more fresh-weight variants.
