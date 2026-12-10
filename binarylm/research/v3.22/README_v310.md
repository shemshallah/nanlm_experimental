# NaNGenesis v3.10 — Interacting dynamical fields

## Promotion and compatibility
At user direction, `resonance_local` (v3.09) is the active experimental development default in `train310.py`, `scale310.py` and `hybrid310.Unified`. This is a user-directed promotion, not a claim that the mode consistently beats v3.08. Explicit `--mode filter_uniform_fast` restores the better-validated v3.08 path. v2.99 remains the conservative large-scale reference. No new v3.10 mechanism is promoted. The original v3.09 archive is included unchanged (SHA256 1a7f5c0c7854ae58b1d7f81586ecfe465983a3a4e10ea1e1352e5b1cb4dcc573). No trained weights retained.

## Implementations
`coupled310.py`: each of two complex modes is represented by two real coordinates. At each completed sensory group an orthogonal rotation mixes the two modes after their independent damped rotations. The spectral norm is exactly the maximum damping radius, below .999. The matrix-affine scan uses associative composition and doubling; it matches a sequential recurrence in FP64 forward/gradients. Fixed, context-dependent, head-permuted, learned and deepest-bank coupling are available. Adaptive damping/frequency variants use current and preceding normalized keys or learned projections; all are strictly causal. `mode_weight` learns per-head mixing weights. These are within-bank mode interactions, not inter-bank coupling. `hybrid310.py` combines normalized v3.08 sparse finite-history coordinates (lags 0,1,2,4,8,16) and v3.09 resonance coordinates before the same shared corrective read/write rule. Equal mixture, FIR-weighted, resonance-weighted, learned and head-specialized modes are available. Equal mixture adds no parameters but retains both state types and adds compute. All six banks, transition encoding, shared phase state, and the older fusion remain available.

## Results
The coupled recurrence works but correctly aligned context coupling is not consistently better than the head-permuted control. v3.08 beats uncoupled resonance in two new fresh-weight comparisons. The hybrid slightly improves the width-96 metadata panel and improves with full older fusion at the same seed, but does not replicate on width 128, and legal integrated likelihood is nearly tied with v3.08. The new variants do not earn promotion. Both 50.15M and 128.13M hybrid and uncoupled paths complete two real optimizer updates; these are smoke tests only. Wide evaluation is 64 total bits per condition, no inserted noise gaps. Reused small corpus panels, CPU-only, matched exposure not compute, no CUDA or production training. Mixing coefficients, damping bounds, and control choice are experimental decisions. The original wide screen was interrupted; phase_context and mode_weight completed on rerun.

## Verification
38 targeted unittest cases pass (v303-v310); includes new sequential recurrence/gradient parity, spectral norm bound, zero-coupling equivalence, causal prefix, eight-bit-aligned streaming and all-parameter finite gradients. Exact promoted v3.09 default parity. Full historical suite not rerun. No new autonomous symbol acquisition or conversation generation test.

## Reproduction
Corpus bytes not included; regenerate using metadata_corpus.py, confirmation_corpus.py, license_corpus292.py and compare run hashes. Requires PyTorch, NumPy, Numba. From v310/:
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results310
python license_corpus292.py
python -m unittest test_v303 test_v304 test_v305 test_v306 test_v307 test_v308 test_v309 test_v310 -q
python train310.py --width 96 --seed 31002 --steps 120 --chunk 64 --batch 2 --eval-bits 768 --out results310/repro.json
python train310.py --mode hybrid_equal --width 96 --seed 31002 --steps 120 --chunk 64 --batch 2 --eval-bits 768 --out results310/reprohybrid.json
```

## Completed runs
37 completed runs; 438,016 aggregate training bits; 3,428 optimizer updates. All fresh weights; same corpus hashes and seeds within groups. Loss in bits/bit.

| Run | Parameters | Bits | Clean | Noisy | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| confirm_filter_uniform_fast | 778,624 | 12,800 | 0.608008 | 0.661345 | 0.653234 |
| confirm_hybrid_equal | 778,624 | 12,800 | 0.616105 | 0.668122 | 0.661260 |
| confirm_resonance_local | 778,624 | 12,800 | 0.610257 | 0.660140 | 0.655421 |
| fusion_filter_uniform_fast | 445,792 | 15,360 | 0.647392 | 0.693523 | 0.686108 |
| fusion_hybrid_equal | 445,792 | 15,360 | 0.631991 | 0.681093 | 0.669237 |
| fusion_resonance_local | 445,792 | 15,360 | 0.659533 | 0.704679 | 0.709138 |
| legal_damp_inverse | 445,792 | 15,360 | 0.473432 | 0.524672 | 0.646217 |
| legal_filter_uniform_fast | 445,792 | 15,360 | 0.465307 | 0.518783 | 0.653205 |
| legal_hybrid_equal | 445,792 | 15,360 | 0.465717 | 0.518050 | 0.644861 |
| legal_resonance_local | 445,792 | 15,360 | 0.470019 | 0.520491 | 0.642145 |
| scale1052_hybrid_equal | 50,152,252 | 64 | 1.072835 | 1.072835 | 1.087949 |
| scale1052_resonance_local | 50,152,252 | 64 | 1.074993 | 1.074993 | 1.091236 |
| scale1684_hybrid_equal | 128,134,132 | 64 | 1.098350 | 1.098350 | 1.120393 |
| scale1684_resonance_local | 128,134,132 | 64 | 1.115741 | 1.115741 | 1.140505 |
| screen_couple_adaptive | 205,336 | 7,680 | 0.804510 | 0.819659 | 0.828099 |
| screen_couple_adaptive_zero | 205,336 | 7,680 | 0.800792 | 0.821939 | 0.827972 |
| screen_couple_context | 205,120 | 7,680 | 0.792754 | 0.804360 | 0.816219 |
| screen_couple_deep | 205,120 | 7,680 | 0.804635 | 0.817739 | 0.827503 |
| screen_couple_fixed | 205,120 | 7,680 | 0.804903 | 0.819251 | 0.828142 |
| screen_couple_scrambled | 205,120 | 7,680 | 0.792980 | 0.806160 | 0.816653 |
| screen_filter_uniform_fast | 205,120 | 7,680 | 0.768877 | 0.784695 | 0.793629 |
| screen_resonance_local | 205,120 | 7,680 | 0.800577 | 0.821685 | 0.827895 |
| wide_couple_adaptive_zero | 446,104 | 15,360 | 0.670705 | 0.703150 | 0.718506 |
| wide_couple_context | 445,792 | 15,360 | 0.654475 | 0.692511 | 0.707801 |
| wide_couple_scrambled | 445,792 | 15,360 | 0.650992 | 0.694934 | 0.697561 |
| wide_damp_context | 445,792 | 15,360 | 0.664771 | 0.696691 | 0.713715 |
| wide_damp_inverse | 445,792 | 15,360 | 0.639390 | 0.685498 | 0.688890 |
| wide_damp_learned | 446,080 | 15,360 | 0.671465 | 0.703955 | 0.719638 |
| wide_filter_uniform_fast | 445,792 | 15,360 | 0.625945 | 0.674021 | 0.663496 |
| wide_hybrid_equal | 445,792 | 15,360 | 0.622409 | 0.673447 | 0.662860 |
| wide_hybrid_fir | 445,792 | 15,360 | 0.628577 | 0.677052 | 0.666397 |
| wide_hybrid_heads | 445,792 | 15,360 | 0.635784 | 0.684131 | 0.687248 |
| wide_hybrid_learned | 445,816 | 15,360 | 0.622427 | 0.673466 | 0.662874 |
| wide_hybrid_mode | 445,792 | 15,360 | 0.655370 | 0.693114 | 0.707912 |
| wide_mode_weight | 445,864 | 15,360 | 0.653395 | 0.688956 | 0.697753 |
| wide_phase_context | 445,792 | 15,360 | 0.660686 | 0.699814 | 0.711080 |
| wide_resonance_local | 445,792 | 15,360 | 0.668763 | 0.702074 | 0.716302 |
