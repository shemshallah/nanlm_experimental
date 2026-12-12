# v3.57 — Geometric trajectory recruitment

First completed v3.55 50M v3.40: clean WikiText 2.836873 parent,
2.828816 raw tree, 2.836384 relative, 2.831512 switch. Small gain,
no generation improvement; no promotion. Other arms and v3.56
native recovery training active. Use verified v3.54 consolidated
parent, not v3.55. Both actual v3.40 trained checkpoints, identical
frozen weights and previously transferred v3.43 interfaces.

New geometric source index uses three interleaved 16-bit fingerprints
over preceding 48 bits and a contiguous 16-bit suffix. Direct mapped
collision-checked tags, two source positions per tag. Recheck full
48-bit Hamming distance before retrieval. Keep four verified candidate
alignments and advance them through future observations, including
mismatches in tolerant arm. Source must be strictly earlier and its
whole 48-bit history genuine and within evidence ring. Exact-only
and tolerance<=8 arms have identical storage and selection algorithm
except tolerance and mismatch survival. This compares retrieval
invariance rather than an unverified semantic abstraction. Fixed
masks/tolerance engineered, not learned. Reliability posterior learns
per mismatch bucket; add correction to protected trajectory parent,
then apply independent contextual Newton operators with same features
as v3.54. Include pre-Newton and post-Newton laws; exact control
isolates redundancy/extra retrieval capacity. No new gradient weights.

Separate evidence and computational clocks. Source rings, hashes,
credits, Newton weights and covariances freeze under generated bits.
Native trunk continues evolving. Strict causal/chunk/normalization/
immutability gates; synthetic motif with 4% independent bit noise
checks support increase and exact Hamming verification of all sources;
prints loss, no requirement that synthetic loss improvement generalize.
Same long development and WikiText validation panels, 524288 bits per
scale, matched 16k/16k/16k branch, four prompts x three modes at
temperature1 without decoding constraints. Report support, mismatch,
distance, mixture strength; weights unchanged. CPU reference only,
additional state and compute cost. No GPU checkpoint modifications.
Repeated validation, not independent confirmation.
