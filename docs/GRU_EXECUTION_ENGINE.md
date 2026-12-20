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
[50572540500](https://github.com/shemshallah/nanlm_experimental/actions/runs/50572540500):

- Numerical contract: 5 tests passed.
- Shape: batch 1, sequence 2047, input 374, hidden 544, 3 layers.
- Native GRU median: 0.487778 s; candidate median: 0.536390 s.
- Candidate was 10.0% slower; maximum output/state difference: 8.20e-8.
- It fails the speed gate. Do not enable it in ComputeMultiplierEngine or
  spend T4 time validating it. Native nn.GRU remains authoritative.

## Native GRU thread and stream concurrency

Same run, same production GRU dimensions, CPU runner:

Single-stream intra-op thread scaling:

| Intra-op threads | Median seconds | Throughput vs 1 thread |
|---:|---:|---:|
| 1 | 0.392738 | 1.00x |
| 2 | 0.356882 | 1.10x |
| 4 | 0.428893 | 0.92x |

Independent stream concurrency (aggregate throughput normalized to one stream
with one intra-op thread):

| Workers | Intra-op threads | Relative throughput |
|---:|---:|---:|
| 1 | 1 | 1.00x |
| 1 | 2 | 1.08x |
| 2 | 1 | 1.82x |
| 2 | 2 | 1.54x |
| 4 | 1 | **2.05x** |
| 4 | 2 | 1.84x |

Four independent GRU streams with one intra-op thread each were best in this
run. The earlier 2.85x figure came from a different diagnostic sample and is
not the value to use for this run's comparison. These are GRU-only results,
not end-to-end engine acceleration.

## Full-engine concurrency gate

`scripts/benchmark_engine_stream_concurrency.py` measures the complete
inference path (context hashing and embedding lookup, base GRU, delta-memory,
both wiki experts, softmax, and byte-to-bit conversion) over independent 2KB
segments with shared frozen modules. It uses synthetic randomly initialized
weights and data, so it can establish concurrency safety and throughput without
touching the canonical checkpoint.

The first full-engine attempt failed before execution because running a script
from `scripts/` did not put the repository root on Python's import path. The
script now explicitly adds the repository root. The next PR check reruns the
full engine benchmark. A positive synthetic result is only a precondition:
promotion still requires canonical checkpoint/data, exact output and four-panel
BPB comparisons, and a checkpoint fingerprint check.

The scripted GRU candidate remains rejected. No T4 time has been used.
