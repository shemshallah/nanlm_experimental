# v3.72 — Bidirectional predictive observer

v3.72 preserves the v3.70 transport-primary three-way log-opinion pool and wraps it with an explicit environmental-state controller. It is an integrated successor in the v3.71 line, not a new native model or checkpoint lineage.

## Architecture

- Shadow laws: symbiotic370 and contextual3 are both evaluated at every position, regardless of final mixture weights.
- Prediction-time integrity: retrieval support and agreement across transport horizons, plus symbiotic/contextual predictive disagreement. These features are available before the current target is revealed.
- Prequential correction: after the prediction is emitted, the revealed target scores both shadow laws.
- Bidirectional state: independent corruption-entry and affirmative clean-recovery accumulators; asymmetric entry/exit rates; bounded corruption probability.
- Single output law: normalized log-opinion pool between the existing symbiotic370 law and contextual3. The inner native/contextual/transport fusion is unchanged.
- Generation freeze: all observer traces stop updating during generation.

The observer uses no future targets and no corruption labels at inference. The current input bit is only used after its predictive distribution has been emitted.

## CPU preflight

```bash
python -m py_compile symbiotic372.py gpu372.py gpu367.py
python -u symbiotic372.py
python -u gpu372.py --help
```

The integrated runner also executes all v3.67–v3.72 operator checks before loading the checkpoint.

## Paired evaluation

Use the exact same parent, residual, posterior, train, valid, cache, scale, chunk, and expected weights hash as the paired v3.70/v3.71 run. Only change the entry point to `gpu372.py` and report path to `symbiotic372_s50_report.json`. Start with `--device cpu` for end-to-end CPU parity, then use `--device cuda` on T4 only after preflight passes.

## Transition benchmark

Operator tests cover causal prefix invariance, chunk-split parity, normalized laws, independent entry/recovery traces, explicit corruption-entry and clean-recovery probability movement, a v3.71 temperature-0.3 control invocation, and generation freeze. Full acceptance additionally requires paired clean→corrupt, corrupt→clean, round-trip, alternating-regime, and unseen-corruption evaluations against v3.71 at temperature 0.3, with per-window BPB and state traces. No performance claim is made until those tests run on the real evidence stack.

## v3.73 — in-place symbiotic fusion evolution

v3.73 modifies the existing v3.70 inner fusion used by v3.71/v3.72. It is
not a new native model, a replacement student, or a separate checkpoint
lineage. The gated native trunk, contextual3 and transport365 laws, retrieval
index, and native checkpoint remain the same.

- **Multi-horizon innovation memory:** three exponential timescales (0.80,
  0.97, 0.995) track each expert's relative predictive loss and common
  surprise. The feature at position t is formed before revealing target t;
  the target updates memory only for t+1.
- **Dual-geometry pooling:** a learned per-position coefficient blends the
  existing geometric/logarithmic opinion pool with an arithmetic probability
  mixture. Geometric pooling preserves sharp consensus; arithmetic pooling
  reduces brittleness when one expert becomes confidently wrong.
- **Causal state:** the compact innovation memory is appended to the existing
  evidence-state tuple. It is chunk-continuous and frozen during generation.
- **Calibration:** the expanded fusion gate is fit on the same reserved
  training-only causal calibration rows. No validation/test labels enter it.
- **Calibration wiring repair:** the symbiotic calibrator now reads last_transport_features from the direct Integrated base. The previous lookup descended one wrapper too far into ExtendedEvidence, silently substituting zero retrieval features during calibration while inference used real features. A CPU operator assertion now checks the actual nonzero feature path.
- **Diagnostics:** the runner records the learned geometric-pooling
  coefficient by evaluation chunk and in the final report.

The promoted v3.71 outer-router temperature is 0.025. This remains the
reference setting; the v3.73 inner-fusion change must be evaluated against it
with the exact same checkpoint fingerprint, cache, segment, and corruption
seed.

### v3.73 CPU acceptance

Run the complete workflow preflight. Required checks include syntax,
normalization, causal prefix invariance, chunk-split state parity, generation
freeze, finite calibration gradients, and existing v3.67–v3.72 operator tests.
A passing isolated operator test is not a performance result. Do not promote
v3.73 until the paired 50M T4 clean/noise/recovery evaluation establishes
improvement over the 0.025 reference.


## v3.74 — context-addressed associative innovation memory

v3.74 continues the same v3.70 → v3.71 → v3.72 → v3.73 symbiotic
architecture and checkpoint lineage. It does not introduce a replacement
native model or an independent student.

The existing inner fusion now has a bounded 32-slot, per-stream associative
memory. Each slot stores a normalized key made from the current three-expert
predictive evidence and transport retrieval features, plus the experts'
relative prequential log-loss after the target is revealed. At the next
position, the fusion retrieves the four most similar strict-past episodes and
receives three context-conditioned expert-regret features plus a retrieval
confidence feature.

Important causal rules:

- Query happens before the current target is read.
- A slot is written only after the current target is revealed.
- Memory is stream-local and persists across chunks.
- During generation, stored episodes remain readable but no memory field is
  updated.
- Calibration builds the same associative history sequentially from the
  reserved training-only causal calibration span.
- The original three expert laws, geometric/arithmetic dual pool, temporal
  innovation traces, native trunk, and checkpoint are retained.

The fusion gate receives 4 additional associative features. The runner
reports associative-memory confidence alongside pooling alpha and router
weights. The bounded memory is runtime state, not an additional language
model or independent expert.

### v3.74 CPU acceptance

The existing symbiotic370.py preflight now additionally checks associative
memory chunk parity, future-target invariance, retrieval while generation is
frozen, and exact memory-state immutability during generation. The complete
workflow must pass before any T4 evaluation. Performance is unproven until a
paired run against the frozen 0.025 reference reports clean, noisy, and
recovery BPB with identical data, checkpoint, cache, and corruption seed.


## v3.75 — associative innovation log-odds correction

v3.75 adds a bounded residual corrector inside the existing symbiotic
predictor. Unlike the v3.74 gate, which only changes expert weights and
pooling geometry, this head can directly repair the fused binary prediction's
log-odds using current expert evidence plus strictly-past temporal and
associative innovation features.

- The corrector is a compact MLP on the existing fusion feature vector.
- Its final layer is zero-initialized, making the uncalibrated architecture an
  exact no-op relative to the v3.74 fused distribution.
- Its intervention is bounded to +/-2 nats of binary log-odds.
- The corrector is part of the same SymbioticFusion module and therefore
  participates in the existing training-only calibration optimizer.
- No new expert, trunk, checkpoint lineage, or validation/test calibration
  is introduced.

CPU acceptance additionally checks exact zero-init equivalence, that a
nonzero corrector can change the fused law, and that the intervention remains
bounded. A passing test establishes mechanics only; promotion still requires
paired held-out BPB improvement with the frozen 0.025 outer-router reference.
