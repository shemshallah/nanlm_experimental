# NaNGenesis v3.12 — Distributed computational superposition

## Status
The executable experimental default remains `resonance_local` (v3.09, user-directed promotion). `filter_uniform_fast` restores v3.08. No new v3.12 variant is promoted. The v3.11 archive is embedded byte-for-byte, SHA256 `16260fa9813cd167772fd0a67536a557d40a5d2d798992e36e9e224c4ad16db1`. No weights or corpus bytes are included.

## Implementation
`superposition312.py` implements nonlinear lifted associative coordinates (adjacent products, temporal products, and isometric duplicate/signed controls), repeated application of acquired maps with local-value controls, orthogonal context-conditioned key/value coordinate rotation, and context-routed two-component operator bases. Routing uses `[sqrt(p) q, sqrt(1-p) q]`; soft, hard, local, head-permuted and trainable context weights are available. Fixed modes add no trainable parameters; learned routing adds parameters. Expanded lifts and routes double the associative matrix size in affected banks, not the entire model state. The second application uses the same stored matrix and an engineered value-to-key fold. Fixed rotations and isometric embeddings are mathematically equivalent controls, not independent random predictors. The context-permuted controls are not sufficient to prove emergence. All computations use completed sensory groups and existing block-parallel corrective solver.

## Controlled compositional benchmark
`compositional312.py` trains four signed-permutation maps on 24 unit vectors per operator, 12 repeated shuffled passes, for five seeds. Evaluate 64 new unit vectors with no updates, each of 4, 16, and 64 possible operator sequences of lengths 1, 2 and 3. All variants use a 32 x 8 FP64 matrix and the same delta rule and retention .9999. Multiplicative operator-code binding uses externally supplied one-hot identities; additive control is isometrically embedded in the same size matrix; shuffled control uses independently random labels during acquisition. The additive feature geometry is intentionally lower effective rank, so this is an expressivity control, not equal functional capacity. All arms normalize intermediate predicted vectors (known task property). This is an isolated algebra test, not evidence of autonomously discovering operators, or the full language model performing the task.

| Mode | 1-step cosine | 2-step cosine | 3-step cosine | 3-step sign accuracy |
|---|---:|---:|---:|---:|
| bound | 0.99999515 | 0.99999001 | 0.99998486 | 99.796143% |
| additive | 0.25246508 | 0.06659444 | 0.01640544 | 50.378418% |
| shuffled | 0.28927945 | 0.09353711 | 0.01944144 | 50.512695% |

## Text experiments and limitations
40 completed text-model runs, 395,776 aggregate training bits and 3,098 optimizer updates, excluding synthetic algebra runs. Repeated exposure to the same text is counted per arm. One interrupted deep-bank experiment completed on rerun. 16 targeted unittest cases (v309–v312) passed, including all 21 new modes as subtests, exact parent default parity, equivalent controls, causal prefix, aligned streaming, finite gradients, rotations and isometric lift. Full historical suite not rerun. New text variants do not consistently improve held-out likelihood; the supplied-code synthetic success does not transfer to context-derived routing. Wide models have only two optimizer updates each, 64 evaluated bits per condition, without noise gaps in these tiny panels. CPU-only, reused metadata/legal panels, exposure matched not compute matched; no CUDA, mixed precision, sustained large training, autonomous symbol formation or generation verified. The nonlinear lifts, context rotation, routing rules, basis size and coupling coefficients are engineering choices.

## Reproduction
Requires torch, numpy, numba. Run from extracted v312 directory. Corpus bytes excluded; compare regenerated hashes to JSON records.
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results312
python license_corpus292.py
OMP_NUM_THREADS=1 python -m unittest test_v309 test_v310 test_v311 test_v312 -q
python compositional312.py
python train312.py --mode route_soft --width 96 --seed 31202 --steps 100 --batch 2 --chunk 64 --eval-bits 768 --out results312/repro.json
python scale312.py --mode route_soft --width 1052 --seed 31204 --steps 2 --chunk 32 --eval-bits 32 --out results312/repro_scale.json
```

## Completed text runs
| Run | Parameters | Training bits | Clean bits/bit | Noisy bits/bit | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| fusion_filter_uniform_fast | 445,792 | 8,960 | 0.577758 | 0.615173 | 0.790343 |
| fusion_resonance_local | 445,792 | 8,960 | 0.596260 | 0.630076 | 0.823259 |
| fusion_route_learned | 446,944 | 8,960 | 0.598687 | 0.631737 | 0.824799 |
| legal_bind_value | 445,792 | 11,520 | 0.575137 | 0.608959 | 0.784755 |
| legal_compose | 445,792 | 11,520 | 0.523896 | 0.565770 | 0.702800 |
| legal_filter_uniform_fast | 445,792 | 11,520 | 0.532271 | 0.572190 | 0.737297 |
| legal_lift_product_weak | 445,792 | 11,520 | 0.523157 | 0.565308 | 0.694782 |
| legal_resonance_local | 445,792 | 11,520 | 0.521028 | 0.562835 | 0.695224 |
| legal_route_learned | 446,944 | 11,520 | 0.522775 | 0.564360 | 0.697072 |
| scale1052_resonance_local | 50,152,252 | 64 | 1.046394 | 1.046394 | 1.058396 |
| scale1052_route_soft | 50,152,252 | 64 | 1.046399 | 1.046399 | 1.058400 |
| scale1684_resonance_local | 128,134,132 | 64 | 1.155261 | 1.155261 | 1.196750 |
| scale1684_route_soft | 128,134,132 | 64 | 1.155320 | 1.155320 | 1.196832 |
| screen_filter_uniform_fast | 205,120 | 5,120 | 0.831421 | 0.842424 | 0.853570 |
| screen_lift_duplicate | 205,120 | 5,120 | 0.836260 | 0.836353 | 0.857998 |
| screen_lift_product | 205,120 | 5,120 | 0.839954 | 0.844515 | 0.861581 |
| screen_lift_product_weak | 205,120 | 5,120 | 0.836042 | 0.836309 | 0.857674 |
| screen_lift_temporal | 205,120 | 5,120 | 0.847182 | 0.849578 | 0.866396 |
| screen_resonance_local | 205,120 | 5,120 | 0.836259 | 0.836353 | 0.857997 |
| wide_bind_anti | 445,792 | 12,800 | 0.588176 | 0.642691 | 0.632964 |
| wide_bind_fixed | 445,792 | 12,800 | 0.578804 | 0.631667 | 0.618862 |
| wide_bind_joint | 445,792 | 12,800 | 0.585773 | 0.639491 | 0.631701 |
| wide_bind_key | 445,792 | 12,800 | 0.587456 | 0.641177 | 0.632699 |
| wide_bind_value | 445,792 | 12,800 | 0.576636 | 0.635829 | 0.621881 |
| wide_compose | 445,792 | 12,800 | 0.580685 | 0.634421 | 0.620550 |
| wide_compose_local | 445,792 | 12,800 | 0.579027 | 0.633622 | 0.619728 |
| wide_filter_uniform_fast | 445,792 | 12,800 | 0.588024 | 0.640129 | 0.630440 |
| wide_lift_compose | 445,792 | 12,800 | 0.581644 | 0.636082 | 0.624046 |
| wide_lift_compose_local | 445,792 | 12,800 | 0.582418 | 0.637870 | 0.625372 |
| wide_lift_deep | 445,792 | 12,800 | 0.580405 | 0.633165 | 0.621008 |
| wide_lift_duplicate | 445,792 | 12,800 | 0.578804 | 0.631667 | 0.618862 |
| wide_lift_product | 445,792 | 12,800 | 0.583271 | 0.636606 | 0.626804 |
| wide_lift_product_weak | 445,792 | 12,800 | 0.580437 | 0.633973 | 0.621044 |
| wide_lift_signed | 445,792 | 12,800 | 0.578804 | 0.631667 | 0.618862 |
| wide_resonance_local | 445,792 | 12,800 | 0.578804 | 0.631667 | 0.618862 |
| wide_route_hard | 445,792 | 12,800 | 0.589155 | 0.641893 | 0.632665 |
| wide_route_learned | 446,944 | 12,800 | 0.579738 | 0.632234 | 0.619952 |
| wide_route_local | 445,792 | 12,800 | 0.579398 | 0.632524 | 0.619684 |
| wide_route_reverse | 445,792 | 12,800 | 0.579996 | 0.631803 | 0.619651 |
| wide_route_soft | 445,792 | 12,800 | 0.579743 | 0.632218 | 0.619954 |
