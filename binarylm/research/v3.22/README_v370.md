# v3.70 — Transport-primary symbiotic predictor and quick T4 path

v3.70 changes the three-way fusion to a transport-primary predictor. Transport365 receives 70% initial prior mass; native and contextual3 start at 12% and 18%. The gate is trained with a small KL regularizer toward that prior. Weights remain context-dependent and can move away from transport when retrieval support, horizon agreement, or expert disagreement indicates unreliable retrieval. Each expert retains a 2% minimum floor.

The final prediction is a logarithmic opinion pool of the three actual binary predictive laws. Native and contextual3 provide learned-structure and robustness corrections to transport's retrieval prediction.

## Disjoint train-only calibration

The reserved 65,536-bit training calibration span is split into three non-overlapping regions:
- First 16,384 bits: fit base dictionary calibrators when required.
- Next 16,384 bits: fit transport365 Fusion.
- Final 32,768 bits: collect causal prequential three-expert predictions and fit the v3.70 symbiotic gate.

All 65,536 bits remain excluded from the transport retrieval index. Validation/dev targets are never used for fitting.

## Quick T4 runner: symbiotic only

gpu370.py calls the integrated hybrid setup, fits the transport and three-way gates, then evaluates only symbiotic370. It does not run separate native/contextual3/transport365/robust367 evaluation arms. Default quick evaluation is 16,384 clean Wiki validation bits plus a matched corrupted/noisy panel and one generation sample.

The initial transport index build and evidence acquisition can still dominate setup on a cold cache. Reusing the verified transport cache and adapted evidence artifacts is the intended quick path.

## CPU preflight

```bash
cd binarylm/research/v3.22
python -m py_compile robust367.py transport365.py gpu367.py gpu369.py gpu370.py symbiotic368.py symbiotic369.py symbiotic370.py
python -u robust367.py --self-test
python -u symbiotic368.py
python -u transport365.py
python -u symbiotic369.py
python -u symbiotic370.py
python -u gpu370.py --help
```

## Limits

The native trunk and its optimizer are not modified. v3.70 trains only the train-only transport fusion and final symbiotic gate; native assimilation/distillation remains a separate matched-control experiment. No GPU BPB claim is made until the T4 run completes.
