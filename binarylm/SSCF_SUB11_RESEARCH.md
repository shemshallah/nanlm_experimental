# SSCF sub-1.10 research campaign

## Immutable incumbent
- Canonical source: \`binarylm/sscf_unified.py\`
- Canonical compact checkpoint: \`binarylm/sscf_unified.pt\`
- Parent commit: \`5d89875e4518d9f5f34acdd2d63a2fd3c1a43be9\`
- Frozen trunk SHA256 prefix: \`fcc3286b…bfb9b\`
- Reproduction baseline: Wiki-clean 1.2109, Wiki-noise 2.4936, Dev-clean 2.3434, Dev-noise 3.0637.

## Disposable candidates
Each candidate is a single additive Python file and imports the incumbent implementation:
- \`sscf_unified_pema.py\`: predictive-utility event memory with delayed utility credit.
- \`sscr_unified_ets.py\`: deterministic endogenous temporal segmentation and segment-local adaptation.
- \`sscf_unified_geometry.py\`: online conditional geometry over expert interactions.
- \`sscf_unified_recursive.py\`: shared iterative residual operator, K=1/2/4.
- \`sscf_unified_conditional.py\`: conditional Bayesian reliability routing.

Delete any candidate file to discard it. None modifies the incumbent or its checkpoint.

## Evaluation
Use \`sscf_candidate_eval.py\` with the same checkpoint, base trunk, M2 feature bundle, and raw corpora for every candidate. Each panel segment starts with fresh sidecar state; the canonical baseline is recomputed on identical inputs. Candidate state updates only after emitting the current prediction.

The current harness reports paired per-segment deltas and a strict all-panel non-regression gate. A candidate is not promotable merely because it beats the baseline on Wiki-clean. It must also pass repeated seeds / longer independent held-out windows and generation-quality checks.

## Important limitations of this first code drop
These are research hypotheses, not trained or validated upgrades. The code is an initial executable specification, not evidence of a BPB gain. In particular:
- PEMA utility shaping and write threshold require train-only calibration.
- ETS hazard calibration must be fitted on training/calibration data; no validation-panel tuning.
- Geometry/conditional candidates require ablations against shuffled expert identities and independent-vote routing.
- Recursive candidate requires compute-matched K=1/2/4 sweeps and a stability audit.
- Full 50M execution requires the exact frozen base artifact and matching \`m2_data.npz\`; no GPU result is claimed here.

## Promotion objective
Primary aspiration: Wiki-clean < 1.10 BPB.
Safety gates: no material regression on the other three panels, causal audit passes, repeated held-out evaluation passes, and byte/text generation remains valid and coherent.
