# NaNGenesis v3.65 Transport — experimental long-range transport and native consolidation

This is an additive candidate alongside the earlier v3.65 distillation experiment. v3.64 and README_v365.md remain untouched.

Target: <=1.5 BPB on clean WikiText, no greater than 0.03 BPB regression vs contextual3 on the other measured panels. No promotion without measurements.

- Exact 64-bit reversed suffix index, candidate verification against as many as 512 preceding bits, hierarchical conditional distributions; no tokenizer or word vocabulary. Byte phase is explicit (eight raw bits); noise and phase-shift behavior must be measured.
- 128 MiB default additional immutable training-only index; 32/64/256 MiB alternatives. Host RAM, not GPU VRAM, limits indexing. Larger capacity is not capacity-matched against v3.64.
- GPU trainable fusion of seven existing neural/experiential laws and three new retrieval laws. Four independent training-only calibration spans, confidence features and bounded residual correction. Every probability is causal.
- Optional separate native student: same starting weights, Adam history, data and update counts for hard-target control and distilled arm. Native hard loss, soft hybrid teacher and inherited auxiliary objective. Original weights untouched; candidate saved with cumulative bit accounting. Reacquire/recalibrate evidence before attaching the student; old fusion and primes are tied to the old trunk.
- Persist v3.64 evidence, v3.65 fusion, intermediate evaluation report and native candidate separately. Never overwrite protected input files. Final report adds generation tests.

Local synthetic tests: causal suffix changes, arbitrary split parity, normalization, frozen index, a two-motif long-history disambiguation and a stand-in trunk wrapper. No real corpus, end-to-end CUDA, or actual student training verification claimed by these tests.

Colab (from this directory):
  python -u colab365.py --retrieval-mib 128 --eval-bits 131072 --distill-bits 65536 --samples 8 --probe-seeds 2 --probe-bytes 16

The launcher requires resume339_s50_chunk02.pt and hybrid364_chunk02_evidence.pt in Drive, along with train/valid corpus. It reuses/downloads and persists the two v3.43 interfaces. Use --retrieval-mib 64 if host RAM is insufficient; --samples 0 --probe-seeds 0 for predictive/training-only run. Distill bits are per span (four spans), repeated for the matched control. The report is saved before optional distillation and sampling; inspect TARGET_GATE and DISTILL_CANDIDATE. The panels use two contiguous segments each, not the full dataset; independent full-corpus and multi-seed evaluation required before promotion. No 1.5 BPB result has yet been measured.
