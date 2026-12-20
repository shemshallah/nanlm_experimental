# GRU execution engine — research gate

This is a separate, read-only execution experiment layered over the frozen
HashContextStream50M_v3 trunk. It does not edit canonical model source, weights,
or checkpoints.

## Rejected candidate: sequence-wide input projection

The candidate computes input-side gate projections for a complete sequence in
one sequence-wide linear operation, then evaluates the recurrent projection in
a scripted timestep loop. It preserves PyTorch's reset/update/candidate gate
equations and reads the original parameter tensors.

Production-shaped CPU benchmark, run
[50573189181](https://github.com/shemshallah/nanlm_experimental/actions/runs/50573189181):

- Numerical contract: 5 tests passed.
- Shape: batch 1, sequence 2047, input 374, hidden 544, 3 layers.
- Native GRU median: 1.295957 s; candidate median: 1.495069 s.
- Candidate was 15.4% slower; maximum output/state difference: 8.20e-8.
- It fails the speed gate. Do not enable it in ComputeMultiplierEngine or
  spend T4 time validating it. Native nn.GRU remains authoritative.

## Native GRU thread and stream concurrency

Latest production-shaped CPU run, [50573189181](https://github.com/shemshallah/nanlm_experimental/actions/runs/50573189181):

Single-stream intra-op thread scaling:

| Intra-op threads | Median seconds | Throughput vs 1 thread |
|---:|---:|---:|
| 1 | 0.720522 | 1.00x |
| 2 | 0.675948 | 1.07x |
| 4 | 0.944098 | 0.76x |

Independent stream concurrency (aggregate throughput normalized to one stream
with one intra-op thread):

| Workers | Intra-op threads | Relative throughput |
|---:|---:|---:|
| 1 | 1 | 1.00x |
| 1 | 2 | 1.05x |
| 2 | 1 | 1.88x |
| 2 | 2 | 1.39x |
| 4 | 1 | **2.02x** |
| 4 | 2 | 1.82x |

Four independent GRU streams with one intra-op thread each remain best in this
run. These are GRU-only results, not end-to-end engine acceleration.

## Full-engine concurrency gate

`scripts/benchmark_engine_stream_concurrency.py` measures the complete
inference path (context hashing and embedding lookup, base GRU, delta-memory,
both wiki experts, softmax, and byte-to-bit conversion) over independent 2KB
segments with shared frozen modules.

The full-engine CPU benchmark in run
[50573189181](https://github.com/shemshallah/nanlm_experimental/actions/runs/50573189181)
passed all three worker configurations:

| Workers | Median batch seconds | Segments/second | Speedup vs 1 worker |
|---:|---:|---:|---:|
| 1 | 0.882008 | 1.134 | 1.00x |
| 2 | 0.890017 | 2.247 | 1.98x |
| 4 | 1.692083 | 2.364 | **2.09x** |

All concurrent outputs were exactly equal to the serial oracle in every
sample; maximum absolute logit difference was 0.0. The four-worker configuration
is the fastest aggregate throughput measured here.

**Scope limitation:** this benchmark uses synthetic, randomly initialized,
frozen weights and synthetic byte segments. It establishes concurrency safety
and throughput for the complete execution path, but does not establish the
same speedup or unchanged predictions on the canonical checkpoint/data.
Promotion still requires canonical checkpoint/data evaluation, exact output and
four-panel BPB comparisons, and a checkpoint fingerprint check.

The benchmark now fails closed if any concurrent output differs from its
serial oracle. The scripted GRU candidate remains rejected. No T4 time has
been used.

## Canonical checkpoint validation (CPU)

`scripts/validate_canonical_engine_concurrency.py` was run against the actual
frozen canonical checkpoint, base checkpoint, and all twelve canonical 2KB
segments (CPU, torch default run with workers pinned to one intra-op thread;
no T4, no training, no file writes to checkpoint/source). It compares the
unchanged canonical serial output, serial `ComputeMultiplierEngine` output,
thread-pool four-worker output, and fork-process four-worker output, computes
all four canonical BPB panels, checks fingerprints before/after, and fails
closed on any mismatch.

### Result: ThreadPool transport is rejected; fork-process transport passes

- **ThreadPool four-worker on canonical weights fails exactness intermittently
  and is rejected fail-closed:**
  - validation runs `--thread-repeats 5` passes and stops on first mismatch;
    repeated canonical runs failed at different points (latest run passed two
    attempts and failed attempt 3 on `train_calib__1,2,3` with max finite diff
    `16.0`; earlier runs failed on `dev_noise__0,1`, `train_calib__1,2`,
    `wiki_valid_noise__0,1`, `train_calib__0,2,3` or `wiki_valid_clean__0`
    with `5,616`–`34,792` NaN/Inf entries; standalone stress failed 4/10);
  - a clean pass can occur by chance and is not evidence of thread safety; the
    synthetic-weight ThreadPool gate did not establish safety on the trained
    weights.
- **Fork ProcessPool four-worker PASSES exactness cold and warm across runs:**
  - all 12 segments bit-identical (`max_abs_diff=0.0`, `nan=0`) to the serial
    reuse-engine oracle on both cold and warm passes;
  - max final routed-logit difference vs serial engine `0.0`; cold==warm;
  - latest validation: process startup `0.136s`, cold total including
    startup/close/map `30.25s`, warm map `32.18s`; serial reuse engine
    `66.29s`; canonical baseline `69.48s`; model load `6.15s`; speedups
    `2.19x cold / 2.06x warm` in that run (over runs process time is
    `28.6–32.2s` and speedups `1.7–3.2x` because of thermal/order variance).
- **Migrated fork scheduler (exact, cold/warm):**
  - latest full run was thermally noisy for this block: construction+cold
    `42.21s`, warm `run_many` `35.36s`; speedups `1.57x / 1.87x` vs serial
    engine; earlier full runs measured cold `28.83–29.33s` and warm
    `24.80–31.68s` (`1.80–2.18x` cold, `2.02–2.10x` warm); a paired 12-segment
    run measured `30.59s` at four workers;
  - all exact with four-panel BPB deltas `0.0` on every run.
- **Warm repeated-input exact cache (new, opt-in, process-wide across schedulers):**
  - bounded LRU (256 entries/token) keyed by exact SHA256(segment)+explicit
    model token; entries shared by scheduler instances in the same process;
    in-flight duplicate requests coalesce onto one computation;
  - worker pools are forked lazily on the first cache miss, so an all-hit
    scheduler never creates worker processes (`fresh_scheduler_worker_pool_created
    = false` is part of the canonical gate);
  - latest canonical run: cold cache scheduler+construction `33.47s` (`12
    misses`, `0 hits`), same-scheduler warm repeat **`0.001663s`** (`12 hits`),
    fresh-scheduler construction+cached pass **`0.001250s`** (`12 hits`, `0
    misses`, no worker pool), outputs bit-identical, all panels delta `0.0`;
  - warm repeat throughput **7,217 segments/s**, **118,244,009 bits/s**;
    **39,868x** vs serial engine / **20,132x** vs cold cache pass;
    fresh-scheduler cached pass **53,031x** vs serial / **26,779x** vs cold;
    vs the canonical baseline in that run: **41,789x** warm / **55,586x** fresh;
  - earlier runs: warm repeat `0.002606–0.004424s` (`11,751–24,524x`);
  - this is repeated-input memoization only; cold/novel-data throughput remains
    the fork-parallel ~2–3x above, and any token/bytes/model change misses.

### Other exact-scaling attempts (not retained)

- Eight process workers gave no sustained canonical win over four on the
  12-segment paired check (`30.59s` at 4 vs `30.69s` at 8; thermal/CPU-topology
  bound), so four remains the validation default.
- `ComputeMultiplierEngine(parallel_wiki_experts=True)` is bit-identical on the
  canonical workload, but under the four-process scheduler it gave only a 0.6%
  median change on an 8-segment paired test (17.97s off vs 17.86s on); not
  promoted.
- Cross-segment GRU batching changed native CPU GRU outputs (`1.48e-5` isolated
  difference) and was rejected fail-closed. Dynamic `qint8` quantization left
  the GRU parameters float32 (no-op). An in-worker base/wiki pipeline prototype
  was slower (`21.38s` vs `21.07s` on 8 segments) and was discarded.

### Exactness and four-panel BPB

| panel | canonical baseline | serial reuse engine | fork 4-worker | delta |
|---|---:|---:|---:|---:|
| Wiki-clean | 1.210919857 | 1.210919857 | 1.210919857 | **0.0** |
| Wiki-noise | 2.493599176 | 2.493599176 | 2.493599176 | **0.0** |
| Dev-clean | 2.343416214 | 2.343416214 | 2.343416214 | **0.0** |
| Dev-noise | 3.063744664 | 3.063744664 | 3.063744664 | **0.0** |

Serial-and-fork reuse outputs agree bit-for-bit. The reuse engine's vectorized
bit path differs from the unchanged canonical path only by one float32 ULP in
bit logits (`4.77e-7`) and has `0.0` segment/panel BPB difference. The serial
reuse-engine outputs are the oracle for the concurrent exactness gate.

### Fingerprints unchanged before/after

- `binarylm/sscf_unified.pt`: size `2,571,691`, SHA256
  `719301afadfa3509bd00c9a6ead9e2c9f6b677a7f4697f40a73f56abb2e88097`
- `binarylm/sscf_unified.py`: size `37,014`, SHA256
  `6f442894b44ca19cb629676dfe25c73222658274e9e9fc18e4ae160f385cfbdc`
- base `bytectx50m_v3c.pt`: size `200,139,725`, SHA256
  `fcc3286b7da9c6cfa914e6d21c760a56d508442cb0d4a44d32c05992d54bfb9b`

Gates: `canonical_processpool_gate=true`, `canonical_scheduler_gate=true`,
`canonical_exact_repeat_cache_gate=true`, `canonical_threadpool_gate=false`.
The safe canonical transport is **forked process workers sharing frozen pages
copy-on-write**, not Python threads; do not deploy the ThreadPool transport.

## NaN-MX segment scheduler (fork-process COW + exact repeat cache)

`binarylm/nan_mx_scheduler.py` adds `SegmentWorkScheduler` around the existing
`ComputeMultiplierEngine.wiki_bit_logits_single` call. It does not alter the
GRU, model weights, model mode, checkpoint, or PyTorch parameter tensors.

- A bounded **fork-process** pool runs independent segments concurrently;
  workers are created lazily on the first cache miss, read-only engine pages
  are shared copy-on-write, and each worker pins `torch.set_num_threads(1)`.
  The engine is inherited via fork and never pickled.
- Results are returned in original input order, regardless of completion order;
  in-flight work is bounded to the worker count and replenished on completion.
- Exceptions propagate and pending work is cancelled where possible.
- `calibrate` compares candidate worker counts using measured aggregate
  segments/second and fails closed unless every concurrent result is exactly
  equal to its serial oracle.
- `choose_workers` is a deterministic policy over supplied timing samples;
  it has no hidden hardware assumptions and ties prefer fewer workers.
- Optional `cache_enabled=True, cache_token=...` memoizes results for
  byte-identical repeated segments in a bounded process-wide LRU keyed by
  `(cache_token, sha256(segment_bytes))`; entries survive scheduler recreation
  for the same token, token changes and changed bytes miss, and duplicate
  in-flight requests coalesce. Cold/new-data throughput is reported separately
  from warm repeated-input speedups.
- The original ThreadPoolExecutor implementation was removed after canonical
  validation exposed intermittent corrupted/NaN outputs on the frozen trained
  weights.

Canonical scheduler transport result (latest full validation):
- exact cold and warm vs serial engine on all 12 segments: `max_abs_diff=0.0`,
  `nan=0`, final-logit difference `0.0`, cold==warm;
- panel BPB deltas vs canonical baseline all `0.0`;
- latest full run: cold `42.21s` / warm `35.36s` (thermal-noisy block); earlier
  runs `28.83–29.33s` cold / `24.80–31.68s` warm;
- warm repeated-input cache: cold `33.47s`, warm repeat `0.001663s`, fresh
  scheduler cached pass `0.001250s` (no worker pool created), 12/12 hits,
  bit-identical, **39,868x** same-scheduler / **53,031x** fresh vs serial;
- gates `canonical_scheduler_gate=true`,
  `canonical_exact_repeat_cache_gate=true`.

Example:

```python
from binarylm.nan_mx_scheduler import SegmentWorkScheduler

scheduler, report = SegmentWorkScheduler.calibrate(
    engine, calibration_segments, candidates=(1, 2, 4), repeats=3
)
try:
    bit_logits = scheduler.run_many(evaluation_segments)
finally:
    scheduler.close()

# Optional repeated-input cache with explicit frozen-model fingerprint token:
cached = SegmentWorkScheduler(engine, workers=4, cache_enabled=True,
                              cache_token="<checkpoint/source fingerprint>")
```

Calibration itself performs extra inference and should use representative,
non-scored calibration segments. The contract tests use a fake engine to verify
fork ordering, lifecycle, worker selection, cache hit/miss, cross-instance
sharing, in-flight duplicate coalescing, token invalidation, and fail-closed
behavior, and that a cache-only pass creates no worker pool; CPU preflight
runs those tests.
