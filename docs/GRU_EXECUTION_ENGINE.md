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


## NaN-MX segment scheduler (new, orchestration-only)

`binarylm/nan_mx_scheduler.py` adds `SegmentWorkScheduler` around the
existing `ComputeMultiplierEngine.wiki_bit_logits_single` call. It does not
alter the GRU, model weights, model mode, checkpoint, or PyTorch's global
thread configuration.

- A persistent bounded thread pool runs independent segments concurrently.
- Results are returned in original input order, regardless of completion order.
- Exceptions propagate and pending work is cancelled where possible.
- `calibrate` compares candidate worker counts using measured aggregate
  segments/second and fails closed unless every concurrent result is exactly
  equal to its serial oracle.
- `choose_workers` is a deterministic policy over supplied timing samples;
  it has no hidden hardware assumptions and ties prefer fewer workers.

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
non-scored calibration segments. The current tests use a fake engine to verify
ordering, lifecycle, worker selection, and fail-closed behavior. The scheduler
has not yet been benchmarked on the canonical checkpoint/data; it is not
promoted as a production default. CPU preflight runs its contract tests.
