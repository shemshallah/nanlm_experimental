# v3.42 — Exact backend preparation
v3.41 acceptance both scales passed, 2 lanes x 256 bits x 32 updates.
50M CPU 432.57 bit/s, 128M 137.53 bit/s; includes checkpoint save.
Both zero causal/key leakage and post-training split <=1.67e-6.
GPU not yet tested. v3.40 still training.

Retain v3.41 canonical topology and parameter/state schema. Add optional
cached backend: reuse immutable decay matrices, identity, masks and
tail factors per device/dtype/chunk, shared across all seven solves.
Cache bounded to 32 entries. Original cumsum order preserved, causal
mask precombined with decay for read and transpose-read. Same triangular
solve and exact recurrence in real arithmetic, rounding can differ.
Original solve remains default, historic callers unchanged. Optional FF
activation checkpointing recomputes only pure feed-forward submodules
in backward; not bank forwards with state and capture hooks. No RNG
preservation needed for current LayerNorm/Linear/GELU FF. Extra compute
may reduce throughput, intended to reduce peak activation memory.
No parameter change or new prediction topology.

Full-size trained parent checkpoint benchmark both scales, batch2 chunk256.
Compare reference/cached/cached+FF recompute after four warm chunks,
forward law, all returned state tensors, all active gradients, then
24 matched optimizer updates with inherited Adam moments. Causal and
split checks before/after. Relative gradient L2 <=1e-3, output/state
max abs <=5e-4, mean training loss difference <=.002. Measured CPU
throughput includes device-to-host output and per-step loss sync for
all modes. CPU process high-water RSS is cumulative, not a valid
per-arm peak comparison; GPU allocated peaks collected separately.
Reference gradient/state retained for parity, adds host memory; on
CUDA the retained reference state adds some device memory to later
arms, so peak comparisons are conservative/confounded. Three short
backend timing arms per scale, not tiny-model learning trials.
No GPU results at publication. Do not promote cached default until
checks and actual performance support it. 

Portable trainer: train342_native.py accepts all v3.41 CLI options plus
--backend cached and --recompute-ff. Reference default unchanged.
Metadata adds backend/recompute flags; v3.41 checkpoints can be loaded
as --parent, not exact --resume with the changed metadata. CUDA
bench342.py --device cuda is intended for the same trained checkpoint
on Kaggle. Measure FP32 first, then bf16-linear via trainer. 
