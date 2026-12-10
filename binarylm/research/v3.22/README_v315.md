# NaNGenesis v3.15 — Differentiable developmental objects

## Status
The user-promoted v3.09 resonance_local remains the experimental default; filter_uniform_fast is the v3.08 fallback. No new candidate promoted. Exact v3.14 archive included in lineage. SHA-256: e57295f922fde740ffa8f33b29f581a216544d7d378e90e4e27e646eb3ea9a0b

## Implementation
- objects315.py: latent semi-Markov filter with 8 identities and 8 ages. Factorized learned emissions, learned per-object per-age termination probabilities, and learned transition probabilities. The last age forces renewal. The initial prior is uniform over identities and ages; no supplied boundaries or bit-string dictionary. Prediction precedes observation. Posterior identity and boundary probability are obtained after each observation. Factor mode has 328 registered parameters, including 64 inactive direct-emission parameters and eight forced-last-age hazard entries that are not used; unused direct-emission matrix remains registered to allow matched controls.
- field315.py: learned projections of posterior embeddings and boundary probabilities into all six banks, initialized to zero. Predictions are combined with the neural field in log odds using a trainable bounded scalar initialized to zero. The joint model predicts raw literal bits; joint_relative uses adjacent XOR and exactly transports probability back to literal coordinates. No greedy decoding. The base mode bypasses the object module and all projections; extra parameters remain registered but unused. joint_context uses 256 trainable strict-past context logits with an inactive 64-element embedding buffer registered as a frozen parameter. joint_constant uses actual latent forecasts but constant bank features; joint_marginal uses a learned marginal instead of the latent forecast. Auxiliary standalone latent likelihood is weighted 0.5; object optimizer rate .02 vs neural .001. The reported neural_bpb for joint modes includes the latent log-odds correction; it is not an isolated bank-only lesion. Core features provided to older fusion remain detached.
- No recursive object hierarchy or compositional operator acquisition is implemented yet; this is the first differentiable object layer, not a complete replacement of the previous grammar. The object recurrence is sequential over raw bits and eight-bit alignment is still required for the neural path.

## Controlled benchmarks
The model receives unsegmented raw bits; training samples random 64-bit crops, excludes first eight bits from the loss, batch 16, lr .03. Exposure counts include warm-up and repeated crops. Test stream cropped by three bits; first 128 test bits excluded. Fixed-duration control uses length 8; no optimal duration sweep. F1 uses posterior threshold .5, not smoothing or optimized boundary threshold. Independent random-bit test has no true boundary labels: its F1 field is meaningless (generator's original labels retained in JSON).

| Run | Training exposure | Held-out bits/bit | Boundary F1 |
|---|---:|---:|---:|
| synth_dep2 | 358,400 | 0.165143 | 0.241379 |
| synth_dep3 | 358,400 | 0.168168 | 0.000000 |
| synth_factor | 256,000 | 0.200259 | 0.000000 |
| synth_fixed | 256,000 | 0.809060 | 0.169782 |
| synth_iid | 358,400 | 0.481188 | 0.693321 |
| synth_iid2 | 358,400 | 0.477216 | 1.000000 |
| synth_iid3 | 358,400 | 0.630193 | 0.004748 |
| synth_random | 358,400 | 0.999724 | N/A |

The dependent streams have a 90% transition to the next pattern and 10% random choice. They are distinct from the v3.14 dependent stream; absolute losses are not directly comparable. Good likelihood is not sufficient to establish recovery of the intended dictionary. Independent-pattern recovery varies greatly by seed. Random-bit loss is approximately 1.

## Text experiments
Fresh weights; 4 x 512-bit held-out panels per condition, reused metadata/legal files. CPU only. Training exposure matched, not FLOPs. Base registers unused object parameters, so compare active neural core rather than total registered count. Literal joint loss improves three direct comparisons, but complement regressions and weaker results than v3.08 prevent promotion. The constant-feature control nearly matches the joint model and the learned order-8 context control nearly matches the legal result. Older full fusion retains a small integrated improvement but joint neural-plus-object loss regresses on legal text. Relative representation largely eliminates complement penalty but loses clean improvement.

| Run | Registered params | Bits | Clean | Noise | Flip | Neural path clean |
|---|---:|---:|---:|---:|---:|---:|
| fusion_base | 451,305 | 8,192 | 0.525503 | 0.542857 | 0.525148 | 0.777504 |
| fusion_joint | 451,305 | 8,192 | 0.523192 | 0.540614 | 0.525192 | 0.781158 |
| legal_base | 451,305 | 8,192 | 0.523616 | 0.540402 | 0.523515 | 0.776481 |
| legal_joint | 451,305 | 8,192 | 0.521255 | 0.537991 | 0.523688 | 0.780149 |
| legal_joint_context | 451,297 | 8,192 | 0.521736 | 0.538436 | 0.523684 | 0.773758 |
| legal_relative | 451,305 | 8,192 | 0.523338 | 0.540180 | 0.523254 | 0.780540 |
| meta_base | 208,905 | 6,144 | 0.836726 | 0.846503 | 0.839381 | 0.850798 |
| meta_inject | 208,905 | 6,144 | 0.836328 | 0.846240 | 0.839399 | 0.850469 |
| meta_joint | 208,905 | 6,144 | 0.810843 | 0.822072 | 0.844421 | 0.828155 |
| meta_joint_constant | 208,905 | 6,144 | 0.811370 | 0.822440 | 0.844535 | 0.828568 |
| meta_joint_context | 208,897 | 6,144 | 0.825765 | 0.835451 | 0.841174 | 0.840043 |
| meta_joint_fixed | 208,905 | 6,144 | 0.830814 | 0.840896 | 0.838314 | 0.845465 |
| meta_joint_marginal | 208,905 | 6,144 | 0.836858 | 0.846608 | 0.839516 | 0.850864 |
| meta_relative | 208,905 | 6,144 | 0.834925 | 0.844777 | 0.837545 | 0.848444 |
| wide_base | 451,305 | 8,192 | 0.686849 | 0.710312 | 0.686538 | 0.688037 |
| wide_context | 451,297 | 8,192 | 0.682978 | 0.705418 | 0.688999 | 0.683548 |
| wide_fallback | 451,305 | 8,192 | 0.666590 | 0.686646 | 0.669579 | 0.666287 |
| wide_joint | 451,305 | 8,192 | 0.680871 | 0.703261 | 0.690875 | 0.681407 |
| wide_relative | 451,305 | 8,192 | 0.686897 | 0.710214 | 0.686569 | 0.687651 |

19 text runs, 139,264 training bits, 2,176 updates. 8 synthetic runs, 2,662,400 sampled bits.

## Wide optimizer smoke tests
- 50,209,389 registered parameters: 2 AdamW updates, 16 bits, finite gradients and parameters, peak RSS 1329.23 MiB. No held-out wide evaluation.
- 128,225,397 registered parameters: 2 AdamW updates, 16 bits, finite gradients and parameters, peak RSS 2728.30 MiB. No held-out wide evaluation.

30 targeted tests passed (26 inherited plus 4 new). Dense HMM reference parity, causal prefixes, arbitrary object chunk splitting, eight-bit-aligned field chunk splitting, active parameter gradients. Zero-gain parent parity within 5e-7 tolerance (original 1e-7 test failed, maximum observed absolute difference 2.98e-7 due to log-probability re-normalization). Not claimed bit-exact at zero gain. Full historical suite, CUDA, mixed precision, sustained wide training and generation unverified.

## Reproduce
Install PyTorch, NumPy, Numba and dependencies needed to reproduce metadata corpora. From v315:
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results315
python license_corpus292.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest test_v309 test_v310 test_v311 test_v312 test_v313 test_v314 test_v315 -q
bash reproduce315.sh
```
No corpus bytes or weights distributed. Compare hashes in JSON results.
