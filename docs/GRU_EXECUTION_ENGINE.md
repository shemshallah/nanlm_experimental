# GRU execution engine — research gate

This is a separate, read-only execution experiment layered over the frozen
HashContextStream50M_v3 trunk. It does not edit canonical model source, weights,
or checkpoints.

## Hypothesis

The candidate computes input-side gate projections for a complete sequence in
one sequence-wide linear operation, then evaluates the recurrent projection in
a scripted timestep loop. It preserves PyTorch's reset/update/candidate gate
equations and reads the original parameter tensors.

## Results — production-shaped CPU benchmark

GitHub Actions run
[50570864403](https://github.com/shemshallah/nanlm_experimental/actions/runs/50570864403),
commit `cf9260c8f17a05ff0c04c073119e142941a47647`:

- Numerical contract: 5 tests passed.
- Shape: batch 1, sequence 2047, input 374, hidden 544, 3 layers.
- CPU, one thread, 2 warmups, 5 paired samples.
- Native GRU median: 0.840884 s.
- Candidate median: 0.936668 s.
- Candidate is 11.4% slower (native/candidate = 0.8977x).
- Maximum output/final-state absolute difference: 8.20e-8.

The candidate is numerically faithful but fails the speed gate at the actual
production sequence length. It is rejected for the CPU execution path. Do not
run full end-to-end or T4 validation for this candidate: the microbenchmark
already fails the necessary first-stage performance gate.

## Decision

Do not enable this implementation in ComputeMultiplierEngine. Preserve the
benchmark as a negative result and stop this scripted-recurrence path. The next
GRU optimization must change the execution strategy rather than merely move
input projections out of the timestep loop. Native nn.GRU remains authoritative.
