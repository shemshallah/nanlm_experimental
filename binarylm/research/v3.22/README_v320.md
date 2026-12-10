# NaNGenesis v3.20 — Developmental manifold expansion

Promotion: v3.09 resonance remains the requested experimental default (`--kind base`); v3.08 remains available through inherited modes. No new mechanism promoted. All six banks retained. Growth modifies the predictive manifold, not the six bank widths. Parent archive SHA256: aa75ababbd579495b35018860ded703d9eb5f9aa6af77face6140824f78ee790.

## Function-preserving refinement
For a child-to-parent mapping p and destination weights w(i',b,j') summing to one within each parent's children, A'_b(i',j') = A_b(p(i'),p(j')) w(i',b,j'). Initial state and carried posterior are lifted by uniform child mass. Summing children recovers the old filter at every time, hence every finite future law agrees in exact arithmetic. Copying parent embeddings and using predictive bit entropy (rather than latent-state entropy) preserves conditioning features. Random incoming routing breaks symmetry without changing aggregate transitions. The split does not preserve the optimizer moments for the resized manifold: only its optimizer state is reset in integrated training. Core moments remain intact. Training-only prior-weighted surprise selects states to split, not a calibrated estimate of information gain. Growth times are prescribed; no autonomous rank selection, merging, or physical bank growth. Dense transitions are used, not the matrix-free variant. See growth320.py and field320.py.

## Synthetic results
All runs 240 updates, batch 16, 64-bit windows with 8-bit warmup; 245,760 sampled bits each. Training and held-out streams separately generated; same seed implies matched training windows. All scheduled arms reset optimizer moments at growth times, including fixed controls. Early schedule steps 20, 40, 80; late 60, 120, 180. Rank 8→12→16→32. Fixed32 uses shift initialization, whereas expanded states retain the old predictive law. No claim of equal compute or initialization. Exact duplication remains largely symmetric. Routed expansion is much stronger than uniform exact duplication, but fixed 32-state training wins overall. Random selection matches evidence selection (early routed random mean 0.254590 vs evidence 0.256896). Noise null near 1 bit/bit; parity control essentially tied.

| Run | Final states | Loss bits/bit | Max absolute mean block loss jump | Seconds |
|---|---:|---:|---:|---:|
| dep_32001_bitroute_early | 32 | 0.332968 | 1.56e-07 | 3.72 |
| dep_32001_bitroute_late | 32 | 0.406356 | 1.07e-07 | 2.79 |
| dep_32001_evidence | 32 | 0.409222 | 0.000706 | 3.00 |
| dep_32001_evidence_early | 32 | 0.394328 | 0.000791 | 3.97 |
| dep_32001_exact | 32 | 0.641449 | 1.29e-07 | 2.84 |
| dep_32001_fixed32 | 32 | 0.220796 | 0 | 5.54 |
| dep_32001_fixed32_early | 32 | 0.219933 | 0 | 5.05 |
| dep_32001_fixed8 | 8 | 0.642477 | 0 | 1.73 |
| dep_32001_random | 32 | 0.431482 | 0.000714 | 3.00 |
| dep_32001_restart | 32 | 0.466886 | 0.366 | 2.62 |
| dep_32001_routed_early | 32 | 0.293340 | 7.52e-08 | 4.00 |
| dep_32001_routed_late | 32 | 0.328292 | 1.24e-07 | 2.73 |
| dep_32002_bitroute_early | 32 | 0.356126 | 2.04e-07 | 4.09 |
| dep_32002_bitroute_late | 32 | 0.411088 | 1.4e-07 | 2.35 |
| dep_32002_evidence | 32 | 0.427094 | 0.00315 | 2.78 |
| dep_32002_evidence_early | 32 | 0.399161 | 0.00252 | 4.02 |
| dep_32002_exact | 32 | 0.661346 | 6.99e-08 | 2.19 |
| dep_32002_fixed32 | 32 | 0.232729 | 0 | 5.80 |
| dep_32002_fixed32_early | 32 | 0.219011 | 0 | 4.22 |
| dep_32002_fixed8 | 8 | 0.691747 | 0 | 1.43 |
| dep_32002_random | 32 | 0.424173 | 0.00366 | 2.47 |
| dep_32002_restart | 32 | 0.448466 | 0.378 | 2.31 |
| dep_32002_routed_early | 32 | 0.220452 | 1.5e-07 | 3.95 |
| dep_32002_routed_late | 32 | 0.335143 | 1.18e-07 | 2.22 |
| dependent_32001_routed_random_control | 32 | 0.222446 | 1.83e-07 | 4.51 |
| dependent_32002_routed_random_control | 32 | 0.286733 | 5.91e-08 | 4.10 |
| iid_32001_fixed32_control | 32 | 1.002858 | 0 | 5.49 |
| iid_32001_routed_control | 32 | 1.002936 | 1.34e-07 | 4.55 |
| parity_32001_fixed32_control | 32 | 0.410439 | 0 | 5.16 |
| parity_32001_routed_control | 32 | 0.410385 | 2.98e-07 | 3.92 |

## Integrated six-bank text comparisons
Each 80 steps, 2 lanes × 64 bits, 10,240 sampled bits. Four 512-bit excerpts per evaluation condition. Reused panels, noise gaps may be sparse. Metadata seed 32011, legal seed 32012. The flat object forecast is stronger in both panels. Neural column includes object forecast. No full fusion comparison this round. Three interrupted runs completed on rerun; only completed JSONs counted.

| Run | Params | Clean | Noise | Complement | Neural + object clean |
|---|---:|---:|---:|---:|---:|
| text_32011_base | 208905 | 0.760809 | 0.772861 | 0.758983 | 0.785234 |
| text_32011_joint | 208905 | 0.739377 | 0.751372 | 0.762709 | 0.764965 |
| text_32011_joint_growth_fixed32 | 210913 | 0.758092 | 0.769644 | 0.759748 | 0.781951 |
| text_32011_joint_growth_fixed8 | 208777 | 0.759212 | 0.770897 | 0.760651 | 0.783157 |
| text_32011_joint_growth_random | 210913 | 0.758665 | 0.770284 | 0.760094 | 0.782471 |
| text_32011_joint_growth_routed | 210913 | 0.759082 | 0.770705 | 0.760277 | 0.782879 |
| text_32012_base | 208905 | 0.532777 | 0.554011 | 0.532751 | 0.791607 |
| text_32012_joint | 208905 | 0.529065 | 0.550637 | 0.533043 | 0.790018 |
| text_32012_joint_growth_fixed32 | 210913 | 0.531145 | 0.552359 | 0.534430 | 0.793947 |
| text_32012_joint_growth_fixed8 | 208777 | 0.530685 | 0.551744 | 0.535808 | 0.790355 |
| text_32012_joint_growth_random | 210913 | 0.530374 | 0.551533 | 0.534780 | 0.791232 |
| text_32012_joint_growth_routed | 210913 | 0.530655 | 0.551735 | 0.535752 | 0.791346 |

## Wide optimizer checks
Two updates each, split 8→12 between updates, 16 bits per model. No held-out evaluation.

| Width | Final params | Peak process RSS MiB |
|---:|---:|---:|
| 1684 | 128225465 | 2717.50 |
| 1052 | 50209457 | 1319.59 |

## Verification and totals
30 synthetic runs, 7,372,800 sampled bits, 7,200 updates. 12 integrated text runs plus 2 wide checks, 122,912 sampled bits and 964 updates. Eleven targeted tests passed (five new and six inherited), including FP64 continuation probability, lifted state, conditioning features, non-identical gradients for descendants, integrated field continuity and optimizer replacement. Full historical suite not run. All CPU; no sustained GPU learning, semantic abstraction, autonomous dimensional growth or generation validated. Growth schedule, split scores, state sizes and routing initialization were chosen experimentally. No parameter or compute matched long training against v3.19's redirect model.

## Reproduction
Install PyTorch, NumPy, Numba, pytest. Regenerate corpora as in README_v319.md; verify recorded corpus hashes. Run `python reproduce320.py` or `python bench320.py --seed 32001 --mode routed --early --out result.json`. Source, results and complete parent archive supplied; no weights or corpus binaries.
