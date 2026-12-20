# GRU execution engine — research gate

This is a separate, read-only execution experiment layered over the frozen
HashContextStream50M_v3 trunk. It does not edit canonical model source, weights,
or checkpoints.

## Hypothesis

The candidate computes input-side gate projections for a complete sequence in
one sequence-wide linear operation, then evaluates the recurrent projection in
a scripted timestep loop. It preserves PyTorch's reset/update/candidate gate
equations and reads the original parameter tensors.

## Required evidence

1. Native-vs-candidate output and final-state maximum absolute difference.
2. Alternating paired CPU timings at production shape [1, 2047, 374],
   hidden size 544, three layers, with thread counts 1 and host default.
3. Full 2KB end-to-end timing with all downstream memory and expert operations.
4. Four-panel BPB and exact checkpoint fingerprint unchanged.
5. GPU/cuDNN tested independently; CPU results must not be extrapolated.

The candidate is not enabled in ComputeMultiplierEngine and must not be
promoted unless it improves complete workload throughput. A correctness pass
alone is not a performance result. If the scripted recurrence is slower,
retain the benchmark as a negative result and stop this path.
