# NaNGenesis v3.17 — Predictive equivalence

## Status
No promotion. The user-directed v3.09 `resonance_local` remains the executable default; v3.08 remains the validated fallback. v3.16 and earlier candidates retained. This version includes both external causal predictive equivalence and internal learned predictive-signature addresses. The two mechanisms are separate experiments, not a jointly validated fusion.

## Architecture
`predictive317.py`: depth-8/12 text contexts or depth-16 synthetic contexts. A context receives a descriptor from the four bits *after* the target; descriptor update is delayed until all four arrive. Marginal features or four joint parity moments are quantized to 81 possible ternary buckets. Migration conserves group target counts; peer prediction excludes current context counts. Soft variant mixes groups within Manhattan distance 2 with exp(-2d) weights, caps peer support at 32. Hash-group control shares the same soft kernel, not exact bucket occupancy. The older hard marginal implementation matches v2.90 equivalence at minimum=4. Text pilot uses minimum=3 and two appended context channels. All updates prequential, including evaluation: no future evidence at read time, but subsequent observed evaluation bits update state. These are fixed-dimensional engineered signatures, not unrestricted autonomously learned classes.

`signature317.py`: per bank, a linear head from normalized causal hidden representation yields 4 x 16 logits, one joint four-bit distribution per associative operator. Each head's square-root probability vector is appended to the existing resonant address at strength .5 and total normalization sqrt(1.25); the 16 added coordinates per head expand the adaptive matrix. Auxiliary targets are four relative transition bits at offsets +2 through +5 from a completed group, deliberately skipping the next bit. Targets are training-only, excluded near chunk ends; the underlying next-bit objective remains. `aux` trains future laws without binding; `bound` trains and binds; `noaux` uses next-bit gradient alone; `constant` appends uniform probability coordinates (registered but inactive signature head); `past` uses completed-past targets instead of future. The kernel is an additive blend of ordinary address dot product and Hellinger/Bhattacharyya similarity. No explicit internal class merging/splitting, no recursive operator discovery. Equal added geometry in bound/noaux/constant/past; the base has fewer registered parameters. No control of full-matrix storage parity with base; the constant control matches storage.

## Synthetic transfer
`bench317.py` generates a raw bit stream of randomly assigned 16-bit tags, a stochastic binary response, and four dependent future bits; four hidden classes, 32 frequent tags and 96 rare tags, four rare-tag exposures before evaluation. 4,384 warmup records then 768 rare-tag records, 21 bits per record, five seeds. The learner sees only raw bits, not tag boundaries or evaluation target positions. A common context-backoff prior is used; peer counts augment the prior, with exact-context counts retained. Reported target loss is evaluated at response positions known only to the evaluator. All-bit losses and per-seed data included in JSON. Random hash pooling also regularizes estimates. Null record environment has random response and future bits but retains recurring tags (not IID); separate IID test below.

| Environment | Context | Random soft | Marginal soft | Joint hard | Joint soft |
|---|---:|---:|---:|---:|---:|
| parity | 0.670354 | 0.660274 | 0.661084 | 0.615596 | 0.620015 |
| marginal | 0.718649 | 0.663749 | 0.613358 | 0.621896 | 0.620379 |
| null | 1.125170 | 1.030657 | 1.032351 | 1.032942 | 1.031139 |

Separate IID noise: five 60,000-bit streams; evaluate final 30,000 bits; peer-only law with symmetric count prior 2.
- joint: 1.000146472 bits/bit
- marginal: 1.000172329 bits/bit
- random: 1.000321722 bits/bit

## Text pilots
All fresh weights. Text train is reused package metadata, evaluation on reused metadata and legal panels. Matched seed, exposure and panel within each comparison, not matched compute. Full fusion uses inherited directional/episodic path. `train_signature317.py` uses `--policy` (inherited --mode/--kind flags are not operative for signature variants). Neural-only refers to the full neural core including its adaptive memory. Loss in bits/bit.

| Run | Registered params | Training bits | Clean | Noise | Flip | Neural-only clean |
|---|---:|---:|---:|---:|---:|---:|
| confirm_base | 785,865 | 7,680 | 0.565757 | 0.620464 | 0.566145 | 0.647175 |
| confirm_bound | 835,401 | 7,680 | 0.579197 | 0.631822 | 0.579603 | 0.660819 |
| confirm_constant | 835,401 | 7,680 | 0.573433 | 0.627254 | 0.573704 | 0.655741 |
| confirm_noaux | 835,401 | 7,680 | 0.574852 | 0.628379 | 0.575155 | 0.656482 |
| fusion_base | 451,305 | 6,400 | 0.490902 | 0.518419 | 0.490715 | 0.775577 |
| fusion_constant | 488,553 | 6,400 | 0.489699 | 0.518061 | 0.489507 | 0.768545 |
| fusion_noaux | 488,553 | 6,400 | 0.488818 | 0.516670 | 0.488535 | 0.768696 |
| legal_base | 451,305 | 6,400 | 0.489455 | 0.518533 | 0.488376 | 0.775348 |
| legal_bound | 488,553 | 6,400 | 0.489791 | 0.519094 | 0.488798 | 0.772353 |
| legal_constant | 488,553 | 6,400 | 0.488485 | 0.518281 | 0.487388 | 0.768950 |
| legal_noaux | 488,553 | 6,400 | 0.487562 | 0.516923 | 0.486382 | 0.769172 |
| neural_aux | 233,865 | 5,120 | 0.771853 | 0.787743 | 0.771624 | 0.792548 |
| neural_base | 208,905 | 5,120 | 0.773491 | 0.788227 | 0.773057 | 0.794519 |
| neural_bound | 233,865 | 5,120 | 0.766267 | 0.783781 | 0.766290 | 0.786391 |
| neural_constant | 233,865 | 5,120 | 0.766463 | 0.783775 | 0.766523 | 0.787924 |
| neural_noaux | 233,865 | 5,120 | 0.764258 | 0.782456 | 0.764135 | 0.785477 |
| neural_past | 233,865 | 5,120 | 0.796787 | 0.810432 | 0.797022 | 0.817978 |
| text_base | 208,905 | 12,800 | 0.574381 | 0.632177 | 0.574637 | 0.679216 |
| text_duplicate | 208,905 | 12,800 | 0.575680 | 0.633471 | 0.575922 | 0.679368 |
| text_joint_hard | 208,905 | 12,800 | 0.574630 | 0.632053 | 0.574903 | 0.679340 |
| text_joint_soft | 208,905 | 12,800 | 0.574361 | 0.632178 | 0.574624 | 0.679311 |
| text_marginal_soft | 208,905 | 12,800 | 0.574442 | 0.632409 | 0.574690 | 0.679312 |
| text_random_soft | 208,905 | 12,800 | 0.574753 | 0.632518 | 0.574835 | 0.679201 |

No reliable improvement. External channels tied; bound improves small pilot but constant matches it, noaux is better than bound. Noaux improves legal and legal/full fusion, but regresses on width128 confirmation; constant beats it there. No promotion.

## Scale and verification
- 1052: 50,613,741 registered parameters, 2 actual AdamW updates, 16 bits, peak RSS 1333.70 MiB; finite gradients and weights. No held-out evaluation.
- 1684: 128,872,437 registered parameters, 2 actual AdamW updates, 16 bits, peak RSS 2735.82 MiB; finite gradients and weights. No held-out evaluation.

23 completed text pilots, 183,040 bits, 2,260 optimizer updates, plus separate wide smoke tests. 15 synthetic record streams and five separate IID noise streams; 1,922,880 distinct generated bits across environments/seeds (reused across arms). 16 targeted tests passed, including 8 inherited tests from v3.15/v3.16 and 8 new tests. Not the entire historical suite. CPU-only. Streaming neural blocks remain 8-bit aligned. Fixed depths, parity features, kernel strength, auxiliary horizon, and transfer benchmark construction are experimental choices. Neural signature head does not discover an explicit alphabet. No CUDA, sustained wide training, mixed precision or generation validated.

## Reproduction
Restore matching corpus using prior README instructions; corpus bytes and weights not packaged. `bash reproduce317.sh` reruns all experiments, or invoke individual scripts. Exact corpus hashes, seeds, and args in per-run text JSON.

Exact parent SHA256: `7ca0845bf8eef341824b90e8d40812a3136690c188d12b86b45ecdacb0d9c6f8`. Parent archive is included byte-for-byte.
