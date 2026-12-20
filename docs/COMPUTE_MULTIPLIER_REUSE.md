# Compute Multiplier Through Representation Reuse

This is a separate research line focused on making the frozen SSCF unified
model's existing compute produce more throughput per parameter, without
training or adding experts. `binarylm/sscf_unified.py` and
`binarylm/sscf_unified.pt` remain untouched and are imported read-only.

## Compute multiplier stack

Five directions motivated the design:

1. **Representation reuse** — reuse shifted context windows, conditional bit
   prefix masses, shared expert inputs, and frozen model pages across streams.
2. **Multi-resolution computation** — cheaper pathways could mark where the
   expensive 50M GRU / wiki adapter actually changes decisions.
3. **Predictive caching** — exact causal caching where contexts/states recur,
   with no reuse of target-dependent state.
4. **Information compression** — compress reusable state/weights and lower
   bytes moved per predicted bit.
5. **Adaptive allocation** — direct compute according to expected uncertainty
   reduction rather than fixed allocation.

The first experiment prioritizes **representation reuse** and separates exact
structural reuse from parallel execution and bounded numeric fusions.

## Audit findings on the frozen canonical model

Measured through `scripts/audit_compute_multiplier_reuse.py` on all twelve
canonical 2KB segments (local CPU, `torch 2.15.0`, 8 hardware threads):

- **Dominant compute is the frozen GRU**, not repetitive hashing:
  - approximate dominant GEMM FLOPs per 2KB segment: 24.74 GFLOP total;
    20.51 GFLOP in the 3-layer base GRU, 2.31 GFLOP in the two wiki GRUs,
    1.21 GFLOP base output heads, 0.43 GFLOP projections.
- **Context hashes are highly repetitive but tiny compute**:
  - ten signatures require 47 shifted-offset reads per position but only
    **10 unique offsets** (78.7% structural reuse when shared).
  - across all 12 segments: 245,640 signature rows, 132,742 unique table IDs
    globally (**46.0% global repeats**); within-segment repeats are ~30%.
  - canonical context-ID stage: 0.140s total vs 0.075s with shared windows
    (1.87x faster, bit-identical).
  - potential embedding gather traffic drops from 33.41 MB to 18.05 MB
    (-46.0%) if unique global rows are cached; per-token gather is already
    <1% of runtime, so this is a memory-traffic opportunity rather than the
    main CPU multiplier.
- **Hidden states/activations are not duplicated**:
  - 24,564 hidden rows (`hf` into the wiki experts): 24,337 unique globally
    (227 exact duplicates = **0.92%**, likely shared clean/noise prefixes);
    **0 exact duplicate rows within any segment**.
  - quantization to `round(hf*8)` gives the same 24,337 unique rows and **0
    near-duplicate rows within segments**.
  - adjacent exact equals: **0**; adjacent cosine mean **0.775**, median
    **0.750**, p95 **0.893**; only 0.008% of adjacent pairs exceed 0.99.
  - Therefore exact hidden-state caching/reuse cannot accelerate the GRU;
    repeated-context reuse helps hashing/gathers, not the recurrent state.
- **Reusable shared inputs**: both `wiki_shared` and `wiki_delta` consume the
  same `hf` tensor and run separate depthwise convolutions; a single fused
  depthwise convolution reuses that input read. Modeled wiki-conv tensor
  traffic drops 358.4 MB to 239.0 MB across 12 segments. Fusion was tested only
  as a bounded side experiment (see below).

## Implemented reuse engine

`binarylm/compute_multiplier_reuse.py` wraps the canonical model read-only:

1. **`context_ids_from_shared_windows`** — materializes the 10 unique shifted
   windows once and applies one modular linear combination per signature;
   unit-tested and audit-verified **bit-identical** to the canonical method
   (including prefix state and batched inputs).
2. **`vectorized_bit_logits_from_byte_probs`** — one cumulative-mass row per
   byte serves all eight conditional prefix probabilities instead of 16
   Python/NumPy slice sums per byte. Unit-tested bit-identical on synthetic
   and edge bytes. On the full canonical workload the output has a maximum
   **4.77e-7** bit-logit difference (<= one float32 ULP) on rare entries;
   downstream segment and panel BPB differences are **exactly 0.0**. Paired
   calibration segments are bit-identical.
3. **Exact concurrent wiki experts** — the two independent expert modules can
   run in two threads when intra-op threads are pinned to one; tested
   bit-identical. This is optional and used in single-stream latency mode.
4. **Fork-parallel multi-stream reuse** — four processes inherit the loaded
   frozen model pages copy-on-write, each pinned to one intra-op thread, and
   process independent segments concurrently. No result memoization is used.
5. **Optional bounded fusions** — fused double depthwise convolution and fused
   `head + mem_out` projection were implemented and tested. Sampled maximum
   bit-logit difference was 1.62e-5 with zero segment BPB difference on two
   segments, but sampled forward time was unchanged (~4.4--4.6s vs 4.43s
   sequential mean). They are rejected from the primary engine because they
   trade numerics without a demonstrated multiplier.

## Canonical benchmark results

Run: `scripts/audit_compute_multiplier_reuse.py` with checkpoints/data paths
and `--workers 4`. Cold/warm definitions are explicit in the JSON report.

| metric | unchanged canonical | reuse engine sequential | reuse engine 4-process pool |
|---|---:|---:|---:|
| model load | 5.71s | same model | same model (fork COW) |
| paired per-segment latency (min of 2 alternating rounds) | 8.95s default threads; 5.92s thread1 | **5.06s** (1.77x vs default, 1.17x vs thread1) | not latency metric |
| 12-segment workload forward | 126.19s (thermal-noisy run; paired projection 107.4s) | 53.15s | 29.58s warm pass |
| end-to-end throughput warm model | 1,546 bits/s full run (paired projection ~1,831 bits/s) | 3,669 bits/s | **6,444 bits/s** warm (4.17x full run; 3.55x paired projection) |
| end-to-end cold model load | 132.84s full run | 59.29s | **51.86s** (2.56x full run; ~2.2x paired projection) |
| estimated GFLOPS | 2.34 full run | 5.54 | **9.73** |
| max abs bit-logit difference | — | 4.77e-7 (BPB delta 0.0) | 4.77e-7 (BPB delta 0.0) |
| panel BPB delta | — | **0.0 on all four panels** | **0.0 on all four panels** |

Paired microbenchmark exactness: engine vs baseline default and vs baseline
thread1 both **bit-identical (max diff 0.0)** on the paired calibration
segments. Full 12-segment differences are bounded to one float32 ULP in rare
bit logits and **zero** in every segment and panel BPB. No prediction or
checkpoint parameter was trained or altered.

Cold/warm definitions:
- **cold model load**: includes loading `sscf_unified.pt` + frozen base weights.
- **warm model**: weights already loaded; excludes load time.
- **cold pool**: fresh fork worker startup included, empty per-run caches.
- **warm pool**: second pass on the same live worker pool; no result
  memoization (every segment is recomputed).

## Interpretation and limits

- The **2x target is achieved on warm throughput** (and cold-total with paired
  baseline projection) with effectively identical predictions (zero BPB delta,
  <=1 float32 ULP logits), no training and no new parameters.
- The main multiplier is **shared frozen-weight execution across concurrent
  streams plus single-thread runtime efficiency**; shared context windows and
  prefix-mass reuse add modest exact single-stream gains. Hidden-state reuse
  is not available because exact/near-duplicate activation reuse is <1%.
- The local benchmark runs on Android/Termux CPU and shows thermal/order
  variance; the paired alternating microbenchmark is reported to isolate
  engine speedup from thread configuration and throttling. GPU/cuDNN behavior
  was not measured here and needs a separate T4/A100 run.
- Analytical tensor traffic is a transparent model, not hardware counters.
  Bit-prefix vectorization reduces NumPy call overhead and read amplification
  but adds a CDF write buffer; it is primarily a compute-efficiency multiplier,
  not a DRAM-traffic win. Context-window sharing and embedding-row dedup are
  the clear traffic wins; global embedding dedup is left as a follow-up because
  gather is <1% of runtime on CPU.

## Next compute-multiplier experiments

1. Run the same audit + pool benchmark on GPU with CUDA graphs / batched
   streams to separate launch-overhead savings from weight-cache reuse.
2. Exact unique-row embedding cache across the 12 streams (modeled 46% fewer
   gather bytes) and weight-page sharing measurements.
3. Multi-resolution: audit layer/width sensitivity and uncertainty-triggered
   early computation allocation with a bounded output guarantee.
4. Compression: quantized/block-cached GRU weights and hidden-state state
   precision with explicit error bounds.
