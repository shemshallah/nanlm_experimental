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
  - the validation runs `--thread-repeats 5` passes per worker configuration and
    stops on first mismatch; an earlier run failed 4/12 segments on the first
    pass, and a standalone repeated stress run failed 4/10 passes;
  - mismatch signatures include max finite bit-logit difference `16.0` and
    thousands of NaN/Inf entries (e.g. 34,792 NaNs; latest stress run failed on
    attempt 3 with 5,616 NaNs and mismatched `train_calib__0`, `train_calib__2`,
    `train_calib__3`, `wiki_valid_clean__0`);
  - a single canonical pass can succeed by chance, so the transport remains
    rejected; the synthetic-weight ThreadPool gate did not establish safety on
    the trained weights.
- **Fork ProcessPool four-worker PASSES exactness cold and warm:**
  - all 12 segments bit-identical (`max_abs_diff=0.0`, `nan=0`) to the serial
    reuse-engine oracle on both cold and warm passes;
  - max final routed-logit difference vs serial engine `0.0`;
  - cold/warm outputs identical to each other;
  - latest validation (with thread stress): process startup `0.075s`, cold
    total including startup/close/map `29.36s`, warm map `29.93s`; canonical
    baseline forward `58.72s`, serial reuse engine `86.71s` in that thermal run
    (earlier validation run: baseline `78.44s`, serial `65.94s`, process cold
    `28.60s`, warm `27.87s`; timing varies with Android CPU throttling);
  - process throughput `0.409/0.401 segments/s`, `6,697/6,569 bits/s`;
    scheduler transport below `0.441/0.449 segments/s`, `7,364 bits/s` warm;
    speedups vs serial engine `2.95x cold / 2.90x warm` (process) and
    `3.19x cold / 3.25x warm` (scheduler) in that run, and `2.31x/2.37x`
    process in the earlier run;
  - model load `6.44s` (separate; cold pool total includes a fresh process's
    checkpoint load, ~35.8s vs canonical baseline 58.7s forward).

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
`canonical_threadpool_gate=false`. The safe canonical transport for the
compute-multiplier line is **forked process workers sharing frozen pages
copy-on-write**, not Python threads; do not deploy the ThreadPool transport.

## NaN-MX segment scheduler (fork-process COW transport)

`binarylm/nan_mx_scheduler.py` adds `SegmentWorkScheduler` around the existing
`ComputeMultiplierEngine.wiki_bit_logits_single` call. It does not alter the
GRU, model weights, model mode, checkpoint, or PyTorch parameter tensors.

- A persistent bounded **fork-process** pool runs independent segments
  concurrently; read-only engine pages are shared copy-on-write, and each
  worker pins `torch.set_num_threads(1)`. The engine is inherited via fork and
  never pickled.
- Results are returned in original input order, regardless of completion order;
  in-flight work is bounded to the worker count and replenished on completion.
- Exceptions propagate and pending work is cancelled where possible.
- `calibrate` compares candidate worker counts using measured aggregate
  segments/second and fails closed unless every concurrent result is exactly
  equal to its serial oracle.
- `choose_workers` is a deterministic policy over supplied timing samples;
  it has no hidden hardware assumptions and ties prefer fewer workers.
- The original ThreadPoolExecutor implementation was removed after canonical
  validation exposed intermittent corrupted/NaN outputs on the frozen trained
  weights.

Canonical scheduler transport result (latest full validation):
- exact cold and warm vs serial engine on all 12 segments: `max_abs_diff=0.0`,
  `nan=0`, final-logit difference `0.0`, cold==warm;
- panel BPB deltas vs canonical baseline all `0.0`;
- cold total including scheduler construction/run `27.19s`, warm `run_many`
  `26.70s`, throughput `0.441/0.449 segments/s`, `7,364 bits/s` warm;
- gate `canonical_scheduler_gate=true`.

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
```

Calibration itself performs extra inference and should use representative,
non-scored calibration segments. The contract tests use a fake engine to verify
fork ordering, lifecycle, worker selection, and fail-closed behavior; CPU
preflight runs those contract tests.
