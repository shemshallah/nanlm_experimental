# Native persistent delta memory

The copy window stores raw bits for 64 positions. The persistent delta memory
is a fixed-size associative state that survives after a value leaves that
window.

For a normalized address \(k_t\) and a scalar observation \(x_t\),

\[
r_t = m_t^\top q_t,\qquad
m_{t+1} = m_t + \eta\,(x_t-r_t)\,k_t.
\]

The key \(k_t\) is the address of the context *before* \(x_t\); the query
\(q_t\) is the current context. The read is bounded with \(\tanh\) for
stability, while the update uses the linear residual. The operator is carried
in the recurrent state across training windows; it is not a parameter.

## Native design

- Address: a 12-bit causal window, mapped through a fixed random codebook
  (4096 codes) to \(D\) dimensions. The codebook is not trained; this is the
  native analogue of the sparse signed addresses in the standalone lab.
- Shared query/key geometry: the same code produces \(q_t\), and
  \(k_t=q_{t-1}\).
- Update: local delta rule with \(\eta\) and a norm cap; the operator is
  state, not a BPTT path.
- Read: \(r_t=\tanh(m_t^\top q_t)\).
- Residual: \(\alpha\,\gamma(z_t)\,r_t\), with a learned gain and gate.
- State: `(batch, D)` carried in `State.delta`; checkpointed with the model.

The first step has loss 1.08247 and gradient norm 0.53, preserving the
inherited parity before the delta pathway learns.

## The native task matters: A→B, not motif repeat

The standalone lab uses a repeated 12-bit configuration A followed by a
continuation B. The delta key is the fixed 12-bit A, so the codebook match is
exact. The motif-repeat probe used earlier has a **variable-length prefix**:
for target bit \(k\), the address is the first \(k\) bits of the motif, not a
fixed 12-bit configuration. A fixed-window codebook cannot match those early
prefixes, so the delta fails on motif repeat even though the operator is
correct. This is an address-length mismatch, not a memory-capacity failure.

## Calibration is the difference between zero and ninety percent

Training with a conservative write (\(\eta=0.02\), gain 0.01) learns the
gate/read but leaves the residual far too weak. The association is present;
the read is suppressed. A two-stage calibration fixes it:

1. Train the memory read with a conservative write.
2. Warm-start with \(\eta=1.0\), gain 0.9, and fine-tune for 32M bits.

Training from scratch with the high write rate fails (54.8% at gap 96); the
warm start is essential. This is the same "cautious router" problem seen in
the arbitration experiments: the signal exists but the model underweights it.

## Results

A→B accuracy at the second A; 1,024 trials; the different-A control is at
chance. The calibrated models are self-contained (no inference override).

| Gap | Delta-128 calibrated | Delta-512 calibrated | Delta-512 warm override | Symbiotic window+delta |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 91.4% | **97.0%** | 96.3% | 96.2% |
| 8 | 88.2% | **93.1%** | 93.8% | 90.6% |
| 16 | 80.1% | **86.8%** | 89.8% | 83.3% |
| 32 | 78.9% | **89.7%** | 90.7% | 84.2% |
| 64 | 76.9% | **88.1%** | 88.9% | 83.4% |
| 96 | 70.8% | **86.3%** | 88.9% | 83.0% |

Delta-512 calibrated target BPB: 0.381 at gap 4, 0.474 at gap 64, 0.469 at gap
96. The different-A control is 0.50 accuracy and BPB 0.74 at gap 96. The
effect is content-specific, not a generic repeat prior.

Capacity scaling is monotonic and matches the standalone direction: 128D
reaches 70.8% at gap 96; 512D reaches 86.3%. The standalone 512D result was
96.1%, so the native operator is in the same regime but not yet equal.

The symbiotic window + delta model does **not** improve on delta alone
(83.0% vs 86.3% at gap 96). For the A→B task the delta is sufficient; the
window adds a competing readout. A task-dependent arbitration, not simple
addition, is required.

## Familiarity gate — first native attempt

The codebook is finite (4096 codes), so familiarity can be exact rather than a
Bloom approximation: a per-lane 4096-bit membership state records which codes
have been observed.  The delta gate receives the membership bit alongside the
recurrent state and the read.

Fine-tuning the delta-512 model with this gate for 32M bits at
\(\eta=1.0\), gain 0.9:

| Gap | Same accuracy | Same BPB | Different-A accuracy |
| ---: | ---: | ---: | ---: |
| 4 | 97.0% | 0.381 | 53.7% |
| 16 | 86.8% | 0.470 | 49.4% |
| 64 | 88.1% | 0.474 | 50.6% |
| 96 | 70.3% | 0.610 | 50.1% |

The familiarity gate **hurt** the calibrated delta at gap 96 (86.3% → 70.3%)
without improving the different-A control.  The exact membership bit is not a
useful reliability signal in this task: after the first A, the query code is
familiar whether or not the stored continuation is correct, and the gate
retraining disturbs the calibrated read.  The standalone Bloom sketch improved
BPB because it was an approximate membership signal over a different address
space; the exact codebook bit is too coarse.  This is a negative result, not a
reason to abandon familiarity; it says the signal must be predictive of
**retrieval correctness**, not merely prior occurrence.

## Limitations

- 128M training bits, one seed, one A width (12 bits), fixed codebook.
- The codebook is engineered; the native model does not discover the address.
- The operator is fixed-size and finite; it is not indefinitely persistent.
- Familiarity gating is native but the first exact-membership version did not
  help; it needs a correctness-calibrated familiarity signal.
- The motif-repeat task still needs a variable-length prefix address or a
  learned recurrent address; the fixed codebook does not solve it.

## Next

1. Correctness-calibrated familiarity: learn whether a familiar code's stored
   value is trustworthy, not merely whether the code was seen.
2. Multi-timescale delta operators: a fast episodic operator and a slow
   consolidated operator.
3. A variable-length suffix codebook or learned address for motif repeat.
4. Task-dependent arbitration between window and delta, not additive mixing.
5. Seed and width sweeps; BPB calibration.
