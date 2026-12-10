# NaNGenesis v3.09 — Endogenous temporal resonance

Promotion: v3.08 `filter_uniform_fast` remains the default pilot. v3.09 `resonance_local` is an experimental candidate, not promoted. v2.99 remains the conservative large-scale reference. All prior source modules are retained, and the complete v3.08 archive is included byte-for-byte in history. No weights retained.

## Reconstruction
`resonance309.py` replaces the explicit 16-step history in the v3.08 filter with real/imaginary states of stable diagonal complex modes, using the recurrence z[t] = rho exp(i omega) z[t-1] + (1-rho) k[t]. The parallel affine scan uses doubling shifts and carries the final state across chunks. Radius is bounded below .999; frequency is bounded by pi. All six banks retain the collapsed shared-key geometry, corrective solver and phase lattice. Each mode is normalized separately before averaging its real readout. The `resonance_local` variant also adds the current normalized key before renormalization; `ema_local` is its matched zero-frequency control. Fixed radii .65 and .93, second-mode head frequencies pi/8, pi/4, pi/2, pi/16. `ema_fast`/`ema_slow` use a single mode; `ema_multi_half` uses write rate .5 rather than 1. Learned versions optimize global per-head radii (and frequency for resonance_learned), not context-dependent dynamics. Fixed modes add no trainable parameters. Neither inter-bank dynamical coupling nor autonomous segmentation is implemented.

## Results and decision
First pilot: slow decay reduces clean integrated loss 6.36%, but regresses at width 96. Resonance plus immediate address reduces clean loss 7.04% at width 96 and outperforms the matched zero-frequency control. With full older memory fusion enabled the gain is 5.22% on the same seed/panel. Legal-text evaluation gives a neural-only gain but integrated regression; width 128 fresh-weight confirmation regresses in both. Therefore do not promote. Both 50.15M and 128.13M configurations completed AdamW smoke tests, but exposure and evaluations are tiny (128/64 training bits, 64 evaluated bits per condition), no inserted noise gaps in the wide panels, and the lower losses come with lower binary accuracy. No scaling claim.

Measured logical carried neural tensor storage (one stream, width 428, 8,386,060 parameters): reference 662,848 bytes, resonance_local 600,640 bytes, ema_slow 590,272 bytes. Resonance reduces total carried tensor storage 9.38%; modal history itself uses four vectors rather than sixteen per bank. These counts exclude activations, external mixer state, workspace, and parameters. The doubling scan increases temporary work; no GPU speed claim. FP64 scan agrees with independent sequential recurrence in forward and gradients. All 33 targeted unittest cases v303-v309 pass, including prefix causality, 8-bit-aligned streaming, mode gradients and exact v3.08 rollback. Full historical suite not rerun.

## Reproduce
Extract and enter v309/. Requires torch, numpy, numba and locally collected package metadata/licenses. Corpus bytes not included; reconstruct and compare the recorded hashes. CPU-only.
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results309
python license_corpus292.py
python -m unittest test_v303 test_v304 test_v305 test_v306 test_v307 test_v308 test_v309 -q
python train309.py --mode resonance_local --width 96 --seed 30902 --steps 120 --chunk 64 --batch 2 --eval-bits 768 --out results309/repro.json
python scale309.py --mode resonance_local --width 1052 --seed 30905 --steps 4 --chunk 32 --eval-bits 32 --out results309/repro50.json
```
All runs fresh weights, matched exposure within comparisons, not compute matched. Different widths/seeds/exposures across groups; reused corpus panels. No independent language benchmark, CUDA, mixed precision or generation testing. Modes, damping, frequencies and mixing experimentally selected, not autonomously discovered.

## Completed arms
33 completed runs; 369,024 aggregate training bits; 2,892 optimizer updates.

| Run | Parameters | Train bits | Clean | Noise | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| confirm_ema_local | 778,624 | 12,800 | 0.621343 | 0.665582 | 0.654537 |
| confirm_filter_uniform_fast | 778,624 | 12,800 | 0.578200 | 0.628586 | 0.607643 |
| confirm_resonance_local | 778,624 | 12,800 | 0.592791 | 0.644489 | 0.623255 |
| fusion_ema_local | 445,792 | 15,360 | 0.608012 | 0.649016 | 0.643675 |
| fusion_filter_uniform_fast | 445,792 | 15,360 | 0.604075 | 0.657190 | 0.651903 |
| fusion_resonance_local | 445,792 | 15,360 | 0.572546 | 0.629245 | 0.610516 |
| legal_ema_local | 445,792 | 15,360 | 0.532424 | 0.570937 | 0.722374 |
| legal_ema_slow | 445,792 | 15,360 | 0.529685 | 0.567387 | 0.745343 |
| legal_filter_uniform_fast | 445,792 | 15,360 | 0.525452 | 0.563749 | 0.735912 |
| legal_key_lag4_fast | 445,792 | 15,360 | 0.539693 | 0.576726 | 0.726319 |
| legal_resonance_local | 445,792 | 15,360 | 0.529920 | 0.567908 | 0.726591 |
| scale128_filter_uniform_fast | 128,134,132 | 64 | 1.145966 | 1.145966 | 1.178299 |
| scale128_resonance_local | 128,134,132 | 64 | 1.098789 | 1.098789 | 1.119659 |
| scale50_filter_uniform_fast | 50,152,252 | 128 | 1.059758 | 1.059758 | 1.052183 |
| scale50_resonance_local | 50,152,252 | 128 | 1.047744 | 1.047744 | 1.041376 |
| screen_ema_fast | 205,120 | 7,680 | 0.743851 | 0.765250 | 0.763236 |
| screen_ema_learned | 205,168 | 7,680 | 0.744353 | 0.767533 | 0.762289 |
| screen_ema_multi | 205,120 | 7,680 | 0.744390 | 0.767570 | 0.762319 |
| screen_ema_multi_half | 205,120 | 7,680 | 0.725699 | 0.748840 | 0.742268 |
| screen_ema_slow | 205,120 | 7,680 | 0.725016 | 0.749695 | 0.742698 |
| screen_filter_uniform_fast | 205,120 | 7,680 | 0.774259 | 0.792933 | 0.797504 |
| screen_resonance_fixed | 205,120 | 7,680 | 0.742522 | 0.764461 | 0.762094 |
| screen_resonance_learned | 205,216 | 7,680 | 0.739029 | 0.761627 | 0.759203 |
| screen_resonance_local | 205,120 | 7,680 | 0.728519 | 0.754041 | 0.752153 |
| wide_ema_local | 445,792 | 15,360 | 0.606110 | 0.646915 | 0.644236 |
| wide_ema_multi_half | 445,792 | 15,360 | 0.676661 | 0.723095 | 0.725164 |
| wide_ema_slow | 445,792 | 15,360 | 0.667177 | 0.717056 | 0.718030 |
| wide_ema_slow_local | 445,792 | 15,360 | 0.610151 | 0.651387 | 0.651630 |
| wide_filter_uniform_fast | 445,792 | 15,360 | 0.613453 | 0.665630 | 0.663887 |
| wide_key_lag4_fast | 445,792 | 15,360 | 0.570946 | 0.630443 | 0.612114 |
| wide_resonance_fixed | 445,792 | 15,360 | 0.634094 | 0.674820 | 0.680301 |
| wide_resonance_learned | 445,888 | 15,360 | 0.634335 | 0.676156 | 0.681124 |
| wide_resonance_local | 445,792 | 15,360 | 0.570271 | 0.626550 | 0.610517 |
