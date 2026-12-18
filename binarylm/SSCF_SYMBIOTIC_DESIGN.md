# SSCF Symbiotic Candidate

File: `binarylm/sscf_unified_symbiotic.py`

Class: `SSCFUnifiedSymbiotic`

This candidate responds to the first sidecar evaluation: isolated PEMA/ETS/geometry/recursive/conditional corrections did not share a common predictive state. The symbiotic candidate makes them cooperating mechanisms around one causal innovation stream.

## Design

- **Incumbent anchor:** invokes the canonical `SSCFUnifiedSystem.predict_bits` unchanged and treats its output as the reference logit.
- **Expert geometry:** reconstructs the incumbent's static, online, base, and optional Wiki expert streams. Their disagreement/spread become controller context rather than a second independent expert mixture.
- **PEMA memory:** bounded event keys and residuals use compact context projections, incumbent confidence, and expert disagreement. Retrieved residuals are proposals, not unconditional corrections.
- **ETS temporal governor:** lagged surprise and context drift produce a deterministic hazard accumulator. Boundaries consolidate/decay the linear learner, memory utility, and reliability gates together.
- **Shared reliability:** linear and memory proposals receive counterfactual marginal credit or penalty from the same post-prediction log-loss stream, preventing one helpful proposal from masking another harmful one.
- **Bounded controller:** correction magnitude is clipped; evidence mask and disagreement/drift uncertainty gate suppress unsupported changes.
- **Prequential update:** current target is read only after the current corrected logit has been emitted.

The controller's reliability priors are nonzero but conservative. A small positive floor preserves the ability to recover after a bad correction; gates cannot invert a proposal into an anti-correction.

## Calibration and evaluation

Train-only calibration:

```bash
python binarylm/sscf_candidate_calibrate.py \
  --candidate symbiotic \
  --checkpoint binarylm/sscf_unified.pt \
  --base-ckpt /path/bytectx50m_v3c.pt \
  --m2-data /path/m2_data.npz \
  --wiki-train /path/wiki.train.raw \
  --out symbiotic_calibration.json
```

Matched four-panel evaluation:

```bash
python binarylm/sscf_candidate_eval.py \
  --candidate symbiotic \
  --checkpoint binarylm/sscf_unified.pt \
  --base-ckpt /path/bytectx50m_v3c.pt \
  --m2-data /path/m2_data.npz \
  --wiki-train /path/wiki.train.raw \
  --wiki-valid /path/wiki.valid.raw \
  --dev-file /path/dev.txt \
  --out symbiotic_results.json
```

Calibration reads only `train_calib__0..3` and the corresponding Wiki-train byte slices. Held-out panels remain evaluation-only.

## Interpretation and limitations

This is a research hypothesis, not a measured improvement. The implementation has not been run on the 50M checkpoint/GPU in this repository workflow. Syntax CI and full-scale four-panel evaluation must pass before any claim of benefit. In particular, verify per-segment stability, noise-panel non-regression, correction acceptance rates, and generated-text quality. The canonical checkpoint and `sscf_unified.py` are not modified.
