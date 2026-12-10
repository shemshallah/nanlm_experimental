# NaNGenesis v3.13 — Endogenous operator discovery

## Status
The user-promoted v3.09 `resonance_local` remains the experimental default. `filter_uniform_fast` is the v3.08 fallback. No new text-model mode is promoted. The exact v3.12 archive is embedded in `lineage/`; SHA256: `466ea9a4f6e97f3e7db677bc40891aa5b974d58d90e29a37899104aaa9434753`. No weights or corpus bytes are included.

## Architecture
`discovery313.py`: ten new modes. For each completed sensory group, use the previous resonant address and decayed expert matrices to predict the current value. Compute the prior-weighted posterior from relative squared residuals, then apply responsibility-weighted delta updates. The next query is read from the newly acquired maps using a prospective mixture. The adaptive variant tracks a 2x2 soft transition-count matrix per head with a context-derived reset prior (heuristic soft-count learning, not exact maximum-likelihood EM). All predictions remain causal. Shared parameters remain unchanged; two operators double associative matrix storage in affected banks. Sequential PyTorch reference implementation; no GPU-parallel scan for this nonlinear recurrence. The single and duplicate controls reproduce v3.09 within numerical tolerance; uniform two-operator learning equals a single operator with half the write rate. The first screening arms use equivalent einsum contractions; later arms use broadcast matmul/outer products. An initial test failure was due to unequal RNG initialization, corrected by reseeding both models. Tests verify exact default parity, numerical control parity, finite gradients, causal prefix and eight-bit aligned streaming across all ten modes. 20 targeted cases (v309-v313) passed; full historical suite not rerun.

## Controlled synthetic experiments
`latent313.py` uses random signed permutations of eight-dimensional binary vectors (values ±1/sqrt(8)). Four actual transformations. 6,000 training pairs, 2,000 held-out pairs, five seeds. At each pair, use the prior before target observation to score predicted bits. Operator labels are withheld. A latent regime persists with probability s, otherwise independently redraws a regime uniformly (actual stay probability s+(1-s)/4). No operator or transition weight updates on evaluation; filtering of observed outcomes continues. The learner receives vector and pair boundaries, dimension, and available slots. The adaptive mode estimates transitions from posterior pair counts; the fixed mode uses a persistence bias. The single and uniform controls use the same fixed output sigmoid temperature and may be overconfident; these are not optimally calibrated baselines. Cosine alignment and slot-to-ground-truth matching are evaluation-only; composition uses matched slots as oracle instructions, not autonomous selection. Composition applies frozen maps to new unit vectors, with normalization at each step. All reported prediction metrics score output bits conditional on the already supplied input vector. No raw unsegmented stream or language emergence claim. The output arrays contain 60 runs. `overcomplete313.py` adds 30 runs, of which 10 are repeat four-slot configurations, for 80 distinct synthetic configuration/seed combinations. Four slots each exceed 5% posterior responsibility in every persistent-regime run with 4/6/8 slots. For low persistence, 8-slot runs sometimes use 5 slots. Capacity is fixed and no physical pruning or growth occurs.

| Regime s | Mode | Bits/output bit | Accuracy | Map cosine | 3-step cosine | Posterior identity | Prior identity |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.97 | switch | 0.08555234 | 0.98900000 | 0.99999983 | 0.99999959 | 1.00000000 | 0.97850000 |
| 0.97 | adaptive | 0.08648066 | 0.98893750 | 0.99999983 | 0.99999959 | 0.99990000 | 0.97840000 |
| 0.97 | iid | 0.80817783 | 0.67940000 | 0.99999893 | 0.99999720 | 0.99950000 | 0.28790000 |
| 0.97 | uniform | 4.68028419 | 0.61805000 | 0.27837282 | 0.02965806 | 0.19430000 | 0.19430000 |
| 0.97 | scrambled | 3.67243947 | 0.60802500 | 0.36156494 | 0.05609408 | 0.20120000 | 0.20310000 |
| 0.97 | single | 5.39389667 | 0.61146250 | 0.23395233 | 0.02253959 | — | — |
| 0.25 | switch | 1.68035820 | 0.70885000 | 0.99997966 | 0.99994439 | 0.99900000 | 0.42980000 |
| 0.25 | adaptive | 0.76619455 | 0.72523750 | 0.99999988 | 0.99999969 | 0.99900000 | 0.42980000 |
| 0.25 | iid | 0.80247205 | 0.67580000 | 0.99999984 | 0.99999961 | 0.99910000 | 0.25040000 |
| 0.25 | uniform | 2.32630118 | 0.65765000 | 0.38566745 | 0.05262920 | 0.24920000 | 0.24920000 |
| 0.25 | scrambled | 1.80482702 | 0.63378750 | 0.45045147 | 0.10540658 | 0.23330000 | 0.24340000 |
| 0.25 | single | 3.67875348 | 0.62277500 | 0.29893583 | 0.02353010 | — | — |

## Text and scale experiments
26 completed text-model experiments, 77,888 aggregate training bits and 1,224 optimizer updates. One interrupted adaptive initial screen is retained as a log and excluded from counts. The shorter screening panel contains no inserted noise gaps; the 128-bit evaluations should not be interpreted as independent noise tests. Wider experiment: 4096 bits per arm, width 96, 512-bit panels. Legal-text experiment: 5120 bits per arm, width 96, 768-bit panels. Reused metadata and license panels, CPU-only, exposure matched not compute matched. The scrambled error control wins the wider run, and v3.08 wins the legal audit; no promotion. Wide smokes use 2 updates of 8 bits each and 32 evaluated bits per condition; clean and noisy identical. No sustained large training, CUDA, mixed precision, full external fusion, or conversational generation verified.

| Run | Parameters | Training bits | Clean bits/bit | Noisy bits/bit | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| legal_discover_adaptive | 445,792 | 5,120 | 0.586367 | 0.625070 | 0.803947 |
| legal_discover_context | 445,792 | 5,120 | 0.583646 | 0.623014 | 0.804112 |
| legal_discover_half | 445,792 | 5,120 | 0.585093 | 0.624452 | 0.803250 |
| legal_filter_uniform_fast | 445,792 | 5,120 | 0.573211 | 0.611372 | 0.796434 |
| legal_resonance_local | 445,792 | 5,120 | 0.589684 | 0.625729 | 0.796126 |
| screen_filter_uniform_fast | 205,120 | 2,560 | 0.935407 | 0.945466 | 0.955049 |
| screen_resonance_local | 205,120 | 2,560 | 0.935246 | 0.943222 | 0.954530 |
| short_discover_context | 205,120 | 2,048 | 0.950039 | 0.950039 | 0.943991 |
| short_discover_error | 205,120 | 2,048 | 0.952510 | 0.952510 | 0.945677 |
| short_discover_scrambled | 205,120 | 2,048 | 0.951714 | 0.951714 | 0.945214 |
| short_discover_sticky | 205,120 | 2,048 | 0.953501 | 0.953501 | 0.946323 |
| short_discover_uniform | 205,120 | 2,048 | 0.951876 | 0.951876 | 0.945197 |
| short_filter_uniform_fast | 205,120 | 2,048 | 0.966156 | 0.966156 | 0.956319 |
| short_resonance_local | 205,120 | 2,048 | 0.948435 | 0.948435 | 0.943785 |
| wide_discover_adaptive | 445,792 | 4,096 | 0.764041 | 0.776165 | 0.781898 |
| wide_discover_context | 445,792 | 4,096 | 0.755026 | 0.768343 | 0.773979 |
| wide_discover_deep | 445,792 | 4,096 | 0.815998 | 0.823146 | 0.832274 |
| wide_discover_error | 445,792 | 4,096 | 0.759731 | 0.771713 | 0.777875 |
| wide_discover_half | 445,792 | 4,096 | 0.765493 | 0.777493 | 0.783498 |
| wide_discover_scrambled | 445,792 | 4,096 | 0.744253 | 0.760337 | 0.763901 |
| wide_filter_uniform_fast | 445,792 | 4,096 | 0.773247 | 0.779400 | 0.784518 |
| wide_resonance_local | 445,792 | 4,096 | 0.808551 | 0.818804 | 0.826149 |
| scale1052_discover_adaptive | 50,152,252 | 16 | 1.113766 | 1.113766 | 1.094809 |
| scale1052_resonance_local | 50,152,252 | 16 | 1.113020 | 1.113020 | 1.093788 |
| scale1684_discover_adaptive | 128,134,132 | 16 | 1.056456 | 1.056456 | 1.041326 |
| scale1684_resonance_local | 128,134,132 | 16 | 1.061369 | 1.061369 | 1.046103 |

## Reproduction
Run from the extracted v313 directory with PyTorch, NumPy and Numba installed. Corpus regeneration depends on installed package versions; compare SHA256 in results. Run scripts preserve original settings and logs.
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results313
python license_corpus292.py
OMP_NUM_THREADS=1 python -m unittest test_v309 test_v310 test_v311 test_v312 test_v313 -q
OPENBLAS_NUM_THREADS=1 python latent313.py
OPENBLAS_NUM_THREADS=1 python overcomplete313.py
OMP_NUM_THREADS=1 python train313.py --mode discover_adaptive --width 96 --seed 31302 --steps 64 --batch 2 --chunk 32 --eval-bits 512 --out results313/repro.json
OMP_NUM_THREADS=2 python scale313.py --mode discover_adaptive --width 1052 --seed 31304 --steps 2 --chunk 8 --eval-bits 16 --threads 2 --out results313/repro_scale.json
```

## Next research
Learn latent operators at multiple unknown segment lengths from raw bits, rather than supplying paired vector boundaries. Measure causal predictive likelihood against shuffled, clock, and parameter matched controls. Explore operator birth/merging with held-out predictive evidence; develop a parallel or implicit implementation before wide training. Avoid promoting based on controlled operator learning alone.
