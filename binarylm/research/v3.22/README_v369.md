# v3.69 — Three-way symbiotic predictive fusion

v3.69 adds the missing final predictive layer above the integrated v3.68
evidence system. It is not another expert-selection router. It combines
three actual binary predictive distributions into one shared prediction:

1. **Gated native student** — learned linguistic and sequential structure.
2. **Contextual3** — associative context and robustness anchor.
3. **Transport365** — long-context retrieval and low-BPB statistical evidence.

## Fusion rule

For each next-bit position, a small learned gate predicts three nonzero,
context-dependent weights from prediction-time features:

- the three experts' binary log-odds and entropies,
- pairwise predictive disagreement,
- short/mid/long transport support,
- agreement among the retrieval horizons.

The final law is a logarithmic opinion pool:

`log P_sym(b) = log_softmax( sum_i alpha_i(x) log P_i(b) )`

The gate has a 3% per-expert floor, so no expert can be silently disabled.
All three distributions contribute to every final prediction. The weights
are normalized and vary by context. This is a learned log-opinion pool,
not an arithmetic mixture and not a hard expert switch.

## Calibration separation

The existing 65,536-bit training-only calibration span is split into two
non-overlapping halves:

- First 32,768 bits: fit the non-checkpoint base calibrators (when needed)
  and the transport365 Fusion.
- Second 32,768 bits: collect causal prequential predictions from the
  complete native + contextual3 + transport365 stack and fit only the
  final symbiotic gate.

The full 65,536-bit span remains excluded from the transport retrieval
index. This prevents the meta-fusion from training on the same target
positions used to fit transport Fusion. Validation and dev panels are not
used for any fitting or gate selection.

## Learning boundary

The fusion gate is trained offline on the reserved training-only split.
At inference, its inputs are only expert laws and retrieval features
available before the next target bit. Targets update the existing
prequential reliability router only after the prediction. Generation
freezes online reliability updates as before.

This release does not yet distill the final fused law back into the native
trunk. Native assimilation is a separate next stage and must be compared
against a matched native control with the original optimizer lineage
preserved.

## CPU preflight

```bash
cd binarylm/research/v3.22
python -m py_compile robust367.py transport365.py gpu367.py gpu369.py symbiotic368.py symbiotic369.py
python -u robust367.py --self-test
python -u symbiotic368.py
python -u transport365.py
python -u symbiotic369.py
```

## GPU acceptance required

Use `python -u gpu369.py` on the verified gated native checkpoint.
Compare native, contextual3, transport365, robust367, and symbiotic369 on
identical clean/noisy Wiki and dev panels, non-overlapping held-out
segments, and generation. Record BPB, bit accuracy, all-8-byte accuracy,
router/fusion weights, host RSS, CUDA peak allocation, runtime, and
checkpoint immutability.

No GPU result or sub-1.5 BPB claim is made by this code change. v3.69 is
an architecture integration awaiting CPU preflight and T4 acceptance.
