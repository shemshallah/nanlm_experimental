# GRU execution engine — research gate

This is a separate, read-only execution experiment layered over the frozen
HashContextStream50M_v3 trunk. It does not edit canonical model source, weights,
or checkpoints.

## Rejected candidate: sequence-wide input projection

The candidate computes input-side gate projections for a complete sequence in
one sequence-wide linear operation, then evaluates the recurrent projection in
a scripted timestep loop. It preserves PyTorch's reset/update/candidate gate
equations and reads the original parameter tensors.

Production-shaped CPU benchmark, GitHub Actions run
[50571914550](https://github.com/shemshallah/nanlm_experimental/actions/runs/50571914550):

- Numerical contract: 5 tests passed.
- Shape: batch 1, sequence 2047, input 374, hidden 544, 3 layers.
- Native GRU median: 1.090714 s; candidate median: 1.186206 s.
- Candidate was 8.8% slower; maximum output/state difference: 8.20e-8.
- A prior runner sample also showed the candidate slower (11.4%).

The candidate is numerically faithful but fails the speed gate. Do not enable it
in ComputeMultiplierEngine or spend T4 time validating it. Native nn.GRU remains
authoritative.

## Native GRU execution: thread and stream concurrency

GitHub Actions run
[50571914550](https://github.com/shemshallah/nanlm_experimental/actions/runs/50571914550)
used production GRU dimensions (batch 1, sequence 2047, input 374, hidden 544,
3 layers), two warmups, and five measurement repeats.

Single-stream intra-op thread scaling:

| Intra-op threads | Median seconds | Throughput vs 1 thread |
|---:|---:|---:|
| 1 | 0.956923 | 1.00x |
| 2 | 0.329832 | 2.90x |
| 4 | 0.364175 | 2.63x |

Independent stream concurrency (aggregate segments/second, normalized to one
stream × one intra-op thread):

| Workers | Intra-op threads | Relative throughput |
|---:|---:|---:|
| 1 | 1 | 1.00x |
| 1 | 2 | 2.40x |
| 2 | 1 | 2.03x |
| 2 | 2 | 2.70x |
| 4 | 1 | **2.85x** |
| 4 | 2 | 2.51x |

Four independent streams with one intra-op thread each were the best
multi-stream configuration in this diagnostic. Four workers × two threads
oversubscribed the runner and regressed. These are runner-specific GRU-only
measurements, not yet an end-to-end speedup claim.

## End-to-end gate in progress

`scripts/benchmark_engine_stream_concurrency.py` now benchmarks the complete
50M architecture inference path (context embeddings, base GRU, delta-memory,
both wiki experts, softmax, and byte-to-bit conversion) over independent 2KB
segments with shared frozen modules. It uses synthetic frozen weights/data, so
it can establish thread safety and execution throughput without touching the
canonical checkpoint. A positive synthetic result is only a precondition:
promotion still requires canonical checkpoint/data, exact output and four-panel
BPB comparisons, and a fingerprint check.

The GitHub preflight runs CPU correctness and both GRU-only and full-engine
stream-concurrency diagnostics. The workflow is pull-request-only to avoid
duplicating each run on both push and PR events.
