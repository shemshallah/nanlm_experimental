# NaNGenesis v3.05 — Complementary computational learning

Promotion: v3.03 collapsed_half remains the pilot default; v2.99 remains the large-scale reference. v3.04 rate_one is an experimental candidate. No v3.05 mechanism is promoted. Exact v3.04 archive preserved in history. No weights.

## Implemented
- `residual`, `direct`, `cascade`, `joint`, `episodic`, `shuffle`, `orthogonal`: online curvature-adjusted logistic correction to the previous neural/context mixer, with matched raw-label and scrambled controls. Episodic ring stores residual and curvature; all predictions precede target updates. Joint uses an approximate local update; fixed correction gain is applied to readout, not necessarily to each internal learning target. `orthogonal` removes a strict-past linear regression on base logit from the address. These are detached CPU experiential memories, not differentiable internal bank changes.
- `precision`, `precision_diag`, `precision_diff`, `precision_full`: online Fisher/precision mixer, using scaled log-odds features with diagonal and differenced controls. `precision_full` also uses the old experiential features.
- `independent`, `independent_fixed`, `independent_gate`: separate statistical expert and neural expert with online scalar calibration and confidence-dependent gain.
- `reliable`, `reliable_shuffle`: zero-initialized signed, online residual/episodic coefficients, learned from prequential errors. No extra trainable neural parameters. The new paths do not replace the parent defaults.

## Results
26 completed matched pilot/smoke arms, 389,504 aggregate training bits, 3,052 optimizer updates (excludes warmup and failed compilation). 22 targeted tests pass, including exact parent modes, causal target exclusion, arbitrary splits with ring wrap, normalized predictions, all-bank gradients, synthetic residual recovery. Synthetic known missing logistic relationship: 0.979521 to 0.583023 bits/bit over final 2048 bits; this is not a language benchmark. The adaptive gate slightly improves the faster-write legal-text arm but the metadata scrambled control is better. Both 50M and 128M smoke tests complete, with tiny regression. No promotion. A Numba float32/float64 dot-product compilation error in the reliability gate was fixed and affected arms rerun successfully.

## Limitations
CPU only, reused public package metadata and license corpus panels; no actual language-scale training or CUDA/mixed precision. Width, gains, decay, context scaling and evaluation panels are experimental choices. All comparisons exposure matched, not compute matched. Wide smoke evaluations are only 64 held-out bits in aggregate, nominal noise equals clean because no gap is inserted at this length. No model checkpoint included. Entire historical suite not rerun. Fisher covariance and online calibration are approximate algorithms; no claim of globally optimal joint learning. Synthetic test deliberately supplies informative keys, unlike learned neural addresses. Some modes verified only by tests, not corpus training. The former neural core remains unchanged.

## Reproduction
Extract archive, enter v305/. Dependencies: torch, numpy, numba. Regenerate corpus (bytes excluded):
```
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results305
python license_corpus292.py
python -m unittest test_v302 test_v303 test_v304 test_v305 -v
python train305.py --width 96 --steps 160 --chunk 64 --batch 2 --eval-bits 1024 --seed 30502 --fusion residual --gain .25 --out results305/repro.json
python train305.py --mode rate_one --width 96 --steps 160 --chunk 64 --batch 2 --eval-bits 1024 --seed 30503 --dev corpus/licenses292.bin --fusion reliable --out results305/repro_legal.json
python scale305.py --mode rate_one --width 1052 --steps 4 --chunk 32 --eval-bits 32 --seed 30504 --fusion reliable --out results305/repro50.json
python scale305.py --mode rate_one --width 1684 --steps 2 --chunk 32 --eval-bits 32 --seed 30504 --fusion reliable --out results305/repro128.json
```
Use --fusion base for paired control. All raw JSONs include actual arguments, losses, hashes, and histories.

## Completed arms
| Run | Parameters | Training bits | Clean bits/bit | Noisy bits/bit | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| legal_rate_one_base | 445,792 | 20,480 | 0.465645 | 0.508570 | 0.580108 |
| legal_rate_one_full | 445,792 | 20,480 | 0.465796 | 0.508826 | 0.579801 |
| legal_rate_one_reliable | 445,792 | 20,480 | 0.465204 | 0.508222 | 0.579692 |
| legal_rate_one_reliable_shuffle | 445,792 | 20,480 | 0.465601 | 0.508697 | 0.579959 |
| scale128_base | 128,134,132 | 64 | 1.146367 | 1.146367 | 1.187664 |
| scale128_reliable | 128,134,132 | 64 | 1.147497 | 1.147497 | 1.187891 |
| scale50_base | 50,152,252 | 128 | 1.022911 | 1.022911 | 1.015983 |
| scale50_reliable | 50,152,252 | 128 | 1.024677 | 1.024677 | 1.016008 |
| screen_base | 205,120 | 10,240 | 0.791131 | 0.810528 | 0.804607 |
| screen_cascade | 205,120 | 10,240 | 0.797954 | 0.818410 | 0.803996 |
| screen_direct | 205,120 | 10,240 | 0.793806 | 0.813196 | 0.804809 |
| screen_full | 205,120 | 10,240 | 0.794441 | 0.812966 | 0.804750 |
| screen_residual | 205,120 | 10,240 | 0.793492 | 0.813191 | 0.804700 |
| screen_shuffle | 205,120 | 10,240 | 0.794205 | 0.812779 | 0.804676 |
| wide_base | 445,792 | 20,480 | 0.565006 | 0.621636 | 0.632751 |
| wide_cascade | 445,792 | 20,480 | 0.567222 | 0.623997 | 0.632506 |
| wide_independent | 445,792 | 20,480 | 0.571055 | 0.627412 | 0.632920 |
| wide_independent_fixed | 445,792 | 20,480 | 0.591763 | 0.644276 | 0.656122 |
| wide_independent_gate | 445,792 | 20,480 | 0.570685 | 0.626816 | 0.632148 |
| wide_precision | 445,792 | 20,480 | 0.583411 | 0.637311 | 0.638123 |
| wide_precision_diag | 445,792 | 20,480 | 0.571646 | 0.626509 | 0.635894 |
| wide_precision_diff | 445,792 | 20,480 | 0.619694 | 0.671795 | 0.628735 |
| wide_rate_one_base | 445,792 | 20,480 | 0.565106 | 0.622379 | 0.633478 |
| wide_rate_one_reliable | 445,792 | 20,480 | 0.565099 | 0.622454 | 0.633308 |
| wide_rate_one_reliable_shuffle | 445,792 | 20,480 | 0.564951 | 0.622170 | 0.633372 |
| wide_residual | 445,792 | 20,480 | 0.565623 | 0.622322 | 0.632621 |
