# NaNGenesis v3.21 — Function-preserving neural differentiation

Promotion: v3.09 resonance remains the experimental default; v3.08 remains the fallback. No new predictive mechanism promoted. All six banks retained. The new method expands each bank's feedforward intermediate width, not carrier width, key/value geometry or associative state size.

## Exact zero-sum expansion
New pairs have identical affine inputs, identical GELU activations, opposite outgoing weights. Their sum is initially zero in real arithmetic. The paired incoming gradients are opposite and generally nonzero; ordinary zero-output growth has zero first-step incoming gradients. Damping new activations with a constant gain (0.1–0.5) reduces disruption. Repeated expansion preserves earlier gains. Existing affine weights/bias, normalization and associative state are retained. AdamW moments are prefix-copied, new coordinates get zero moments and inherit the old tensor step counter. This is not exact preservation of the optimizer update law (gradient clipping and new coordinates change subsequent dynamics; new coordinates inherit bias-correction age). The random control expands without preserving outputs. Fixed starts with a randomly expanded FF at step zero; paired-at-zero is a better initialization-matched control. No autonomous growth schedule, no pruning or rank growth.

## Results
Fresh weights, 2 lanes, 64 bits per chunk. 4 × 256-bit held-out excerpts per condition. Metadata seed 32101 width64 80 updates; legal seed 32102 width96 100 updates; wider metadata seed 32103 width128 100 updates; full fusion seed 32104 width96 80 updates. Gain 0.25 gives small improvements on some panels but zero-output control matches/beats pairs. At width128 fixed smaller model and zero growth outperform paired growth on clean loss; flat neural objects retain their benefit, and growth regresses full fusion. No promotion. These are short reused panels, not full language training. Duplicate metadata paired-gain1 repeat is separately retained in logs and totals but not an independent configuration.

| Run | Parameters | Clean | Noise | Complement | Neural clean | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| full_none_1 | 451305 | 0.587446 | 0.602382 | 0.591787 | 0.824647 | 12.14 |
| full_paired_.25 | 895977 | 0.589325 | 0.604602 | 0.592294 | 0.849771 | 12.52 |
| full_zero_.25 | 895977 | 0.588551 | 0.604261 | 0.592191 | 0.846418 | 12.51 |
| legal_fixed_1 | 895977 | 0.571783 | 0.592821 | 0.569902 | 0.827369 | 6.38 |
| legal_none_1 | 451305 | 0.494028 | 0.526640 | 0.484364 | 0.665105 | 5.60 |
| legal_paired_.25 | 895977 | 0.490748 | 0.523454 | 0.480362 | 0.662526 | 6.28 |
| legal_paired_1 | 895977 | 0.488877 | 0.522195 | 0.479446 | 0.678197 | 6.53 |
| legal_paired_reset_.25 | 895977 | 0.490399 | 0.523265 | 0.481056 | 0.665591 | 6.75 |
| legal_zero_.25 | 895977 | 0.491520 | 0.524062 | 0.480738 | 0.664152 | 6.50 |
| meta_fixed | 407049 | 0.681958 | 0.710756 | 0.686689 | 0.704337 | 5.28 |
| meta_none | 208905 | 0.683313 | 0.718002 | 0.688585 | 0.709146 | 7.31 |
| meta_paired | 407049 | 0.701962 | 0.727609 | 0.708130 | 0.725817 | 8.08 |
| meta_paired_.1 | 407049 | 0.681638 | 0.715513 | 0.687058 | 0.708016 | 4.90 |
| meta_paired_.25 | 407049 | 0.681610 | 0.713829 | 0.687079 | 0.708357 | 4.90 |
| meta_paired_.5 | 407049 | 0.684813 | 0.714175 | 0.690262 | 0.711113 | 4.84 |
| meta_paired_1 | 407049 | 0.701962 | 0.727609 | 0.708130 | 0.725817 | 4.68 |
| meta_paired_reset | 407049 | 0.706009 | 0.732904 | 0.712184 | 0.729834 | 5.18 |
| meta_random | 407049 | 0.697464 | 0.725556 | 0.703957 | 0.720944 | 5.37 |
| meta_zero | 407049 | 0.697823 | 0.725029 | 0.704008 | 0.722122 | 8.47 |
| meta_zero_.1 | 407049 | 0.681854 | 0.715835 | 0.687259 | 0.708121 | 4.92 |
| meta_zero_.25 | 407049 | 0.681521 | 0.714239 | 0.687046 | 0.708082 | 4.63 |
| w128_none_1_20_base | 785865 | 0.628024 | 0.667230 | 0.629737 | 0.632451 | 6.11 |
| w128_none_1_20_joint | 785865 | 0.624550 | 0.662372 | 0.632743 | 0.627848 | 9.20 |
| w128_paired_.25_0_base | 1575369 | 0.628562 | 0.665978 | 0.630959 | 0.630607 | 7.65 |
| w128_paired_.25_20_base | 1575369 | 0.628579 | 0.666613 | 0.630298 | 0.631606 | 7.94 |
| w128_paired_.25_20_joint | 1575369 | 0.625181 | 0.662111 | 0.633457 | 0.627266 | 9.80 |
| w128_zero_.25_20_base | 1575369 | 0.626404 | 0.665544 | 0.629006 | 0.629499 | 7.64 |

## Actual wide growth
One model: 50,209,389 → 128,010,189 parameters, carrier 1052, each FF 2104 → 8264. Two actual AdamW updates (one on each side of expansion), 16 raw training bits total, no held-out evaluation. Maximum log-probability change on the same next chunk and carried state: 2.38418579e-07. Peak process RSS 2661.64 MiB. Finite gradients and parameters. All six banks' associative states unchanged at expansion.

## Verification
27 completed text runs (26 distinct configurations plus one identical repeat), 307,200 sampled bits and 2,400 updates; plus 1 wide expansion run, 16 bits and 2 updates. 16 targeted tests passed (5 new, 11 inherited); FP64 paired cancellation, opposite incoming gradients, optimizer transfer, carried neural field continuity, zero-output control and repeated damped growth. Entire historical suite not run. CPU only; no CUDA, sustained wide training, autonomous structural allocation, or conversational generation. Growth time, gain and width are experimentally selected. No synthetic benchmark in this round.

## Reproduction
Install PyTorch, NumPy, Numba, pytest. Run `python metadata_corpus.py --out corpus`, `python confirmation_corpus.py`, `mkdir -p results292; python license_corpus292.py`; compare corpus hashes against recorded run JSONs. `python reproduce321.py` runs completed configurations; `python scale321.py --out wide.json` reproduces actual 50M→128M expansion. No weights or corpus binaries distributed.

Parent SHA256: 5be5785805e0355cbb28017cfa912692d6f018ecc26067e63053c0d0779cce8c
