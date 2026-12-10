# NaNGenesis v3.19 — Distributed predictive manifolds

Research continuation from v3.18; v3.09 `resonance_local` with `--kind base` remains the experimental default and v3.08 remains the historical validated fallback. No newly trained weights are promoted. This release preserves the complete v3.18 archive byte-for-byte.

## Mechanism

`manifold319.py` implements a positive observable-operator model. For each source state the joint distribution of emitted bit and destination state sums to one. A normalized row-vector state is updated by multiplying by the observed-bit operator and dividing by its likelihood. Arbitrary finite future-sequence probabilities follow from products of these same operators. This represents a restricted finite-rank family of probability laws rather than an arbitrary distribution over every possible future. No greedy decoding or supplied boundaries. The `shift` initialization biases transitions toward a binary shift register; `fixed`, `permuted`, `random`, `emission`, and `anchorstatic` supply alternative controls. The `anchor` mode uses a learned emission distribution and a convex mixture of a deterministic shift and a softmax of low-rank logits. The `anchorprob` mode instead factorizes the stochastic redirect matrix as the product of two row-stochastic factors. With rank r and inner rank k=4, its filtering uses O(r k) arithmetic per bit (plus scatter-add), without creating a dense r by r operator. The general `operators()` and `prefix_prob()` methods still construct dense matrices; the balanced-tree `block_logprob()` used in controlled synthetic training is also dense, with logarithmic serial contraction depth and quadratic matrices. The text training path uses the matrix-free recurrence for anchorprob, with gradients. This is not a GPU performance claim. The latent-state embedding is used in the integrated field, but unused in isolated likelihood-only benchmarks; reported parameter counts are registered counts.

## Main results

The 64-state anchor redirect (1,856 registered parameters) averaged 0.128546 bits/bit versus 0.145380 for 5-bit closure (1,376 parameters) after 307,200 sampled training bits per arm on two seeds. One seed improved, the other was effectively tied. The actual stochastic factorization (anchorprob) was tested at shorter exposure, not the same long schedule; it reached 0.244322 and 0.257467 on the two dependent streams after 102,400 sampled bits per arm. Independent random noise loss was 1.000597. Text results do not justify promotion: the flat neural object control is stronger at width 128 and on legal text, including full fusion. Text 'neural' loss includes the object forecast when active, not an isolated six-bank score.

## Synthetic runs

| Run | Parameters | Training bits | Held-out bits/bit | Accuracy |
|---|---:|---:|---:|---:|
| dep_31801_anchor32 | 928 | 102,400 | 0.311566 | 0.929563 |
| dep_31801_anchor64 | 1,856 | 102,400 | 0.214042 | 0.972842 |
| dep_31801_anchorstatic32 | 928 | 102,400 | 0.466575 | 0.820437 |
| dep_31801_fixed16 | 656 | 204,800 | 0.608708 | 0.782366 |
| dep_31801_permuted16 | 656 | 204,800 | 0.505781 | 0.854663 |
| dep_31801_prob64 | 1,856 | 102,400 | 0.244322 | 0.935516 |
| dep_31801_sharp16 | 656 | 204,800 | 0.347946 | 0.891989 |
| dep_31801_shift16 | 656 | 204,800 | 0.298659 | 0.899182 |
| dep_31801_shift32 | 2,336 | 204,800 | 0.228964 | 0.933656 |
| dep_31802_anchor32 | 928 | 102,400 | 0.340371 | 0.962922 |
| dep_31802_prob64 | 1,856 | 102,400 | 0.257467 | 0.931052 |
| dep_31802_shift16 | 656 | 204,800 | 0.320918 | 0.891121 |
| dep_31802_shift32 | 2,336 | 204,800 | 0.241530 | 0.929688 |
| dep_manifold_emission | 688 | 102,400 | 0.943982 | 0.600570 |
| dep_manifold_random | 656 | 102,400 | 0.945133 | 0.631572 |
| dep_manifold_shift | 656 | 102,400 | 0.463827 | 0.856027 |
| iid_prob64 | 1,856 | 102,400 | 1.000597 | 0.506448 |
| long_31801_anchor32 | 928 | 307,200 | 0.272873 | 0.938740 |
| long_31801_anchor64 | 1,856 | 307,200 | 0.119441 | 0.978671 |
| long_31801_closed5 | 1,376 | 307,200 | 0.153881 | 0.973834 |
| long_31802_anchor32 | 928 | 307,200 | 0.222353 | 0.934152 |
| long_31802_anchor64 | 1,856 | 307,200 | 0.137651 | 0.972842 |
| long_31802_closed5 | 1,376 | 307,200 | 0.136879 | 0.973958 |
| long_31802_shift16 | 656 | 307,200 | 0.305213 | 0.894345 |
| markov_31801_shift16 | 656 | 102,400 | 0.403943 | 0.920635 |

## Text comparisons

Fresh weights, same training exposure within each panel. Four evaluation excerpts per condition. Reused metadata and legal-text panels; short noisy excerpts may contain few inserted gaps. Aggregate exposure counts include repeated samples and are not unique corpus size. `--full` activates the inherited full fusion. All log losses below are bits per bit.

| Run | Parameters | Training bits | Clean | Noise | Flip | Neural-plus-object clean |
|---|---:|---:|---:|---:|---:|---:|
| fusion_base | 451,305 | 7,680 | 0.545023 | 0.564221 | 0.544041 | 0.802534 |
| fusion_joint | 451,305 | 7,680 | 0.542478 | 0.561961 | 0.543462 | 0.800472 |
| fusion_joint_manifold_anchor64 | 452,833 | 7,680 | 0.543383 | 0.562871 | 0.544248 | 0.805423 |
| fusion_joint_manifold_prob64 | 452,833 | 7,680 | 0.543641 | 0.563118 | 0.544171 | 0.805874 |
| legal_base | 451,305 | 7,680 | 0.542316 | 0.561527 | 0.541854 | 0.802549 |
| legal_joint | 451,305 | 7,680 | 0.539848 | 0.559321 | 0.541320 | 0.800475 |
| legal_joint_manifold_prob64 | 452,833 | 7,680 | 0.541084 | 0.560541 | 0.542068 | 0.805895 |
| text128_base | 785,865 | 10,240 | 0.632272 | 0.653754 | 0.631557 | 0.631074 |
| text128_joint | 785,865 | 10,240 | 0.629153 | 0.649904 | 0.635532 | 0.627605 |
| text128_joint_manifold_anchor64 | 787,393 | 10,240 | 0.631419 | 0.652063 | 0.634533 | 0.629883 |
| text128_joint_manifold_prob64 | 787,393 | 10,240 | 0.631692 | 0.652432 | 0.634163 | 0.630244 |
| text64_base | 208,905 | 5,120 | 0.815179 | 0.836259 | 0.816696 | 0.841777 |
| text64_joint | 208,905 | 5,120 | 0.814472 | 0.835464 | 0.816543 | 0.840856 |
| text64_joint_manifold | 209,233 | 5,120 | 0.813178 | 0.834395 | 0.817063 | 0.839773 |
| text64_joint_manifold_random | 209,233 | 5,120 | 0.815037 | 0.836068 | 0.816576 | 0.841598 |

## Wide optimizer smoke tests

Two AdamW updates each; 16 bits per arm, no held-out evaluation. Finite gradients and parameters.

| Width | Parameters | Peak process RSS MiB |
|---:|---:|---:|
| 1052 | 50,210,917 | 1318.41 |
| 1684 | 128,226,925 | 2718.41 |

## Verification and limitations

25 synthetic runs, 4,710,400 aggregate sampled bits, 4,600 optimizer updates. 15 text experiments plus 2 wide smoke tests, 115,232 aggregate text training bits, 904 optimizer updates. Ten targeted tests passed (six new and four inherited): normalization, enumeration of all 5-bit sequences, 128-bit conditional consistency in FP64, balanced tree/dense/low-rank gradient agreement, causality, streaming, all object parameter gradients in the integrated model, exact parent rollback. Neural-field chunks tested at 8-bit-aligned boundaries. No guarantee under extreme floating-point underflow; prefix probability evaluation uses ordinary products. All tests CPU-only. No full historical regression suite, sustained GPU training or conversational generation tested. State count, redirect rank, shift initialization and training schedules were experimental choices. Neither the synthetic success nor short text panels establish autonomous semantic abstraction. No full Kaggle training.

## Reproduction

Install PyTorch, NumPy, Numba. Regenerate corpora with `python metadata_corpus.py --out corpus`, `python confirmation_corpus.py`, `mkdir -p results292; python license_corpus292.py`; verify recorded hashes. Run `python reproduce319.py` to rerun all recorded experiments and targeted tests. `python train319.py --help` lists configuration options. Source, run JSONs and logs are supplied, not learned weights or corpus binary files. Previous releases remain accessible through the embedded parent archive.

Parent SHA256: 0581c68539ee476e951b62145a7e4785a8bc44ea99b4b17d699e50eee1a9a0b7
