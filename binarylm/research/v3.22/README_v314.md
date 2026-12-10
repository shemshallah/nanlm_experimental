# NaNGenesis v3.14 — Endogenous structural discovery

## Status
The user-promoted v3.09 `resonance_local` remains the experimental default. `filter_uniform_fast` is the v3.08 fallback. No new text-model mechanism is promoted. The exact v3.13 archive is included in `lineage/` (SHA-256 `149f3a0dfe8076cfee3c2f8abaf0940c2943480264a72fe0ef8a29975a60f6db`). No weights or corpus bytes included.

## Architecture
- `segment314.py`: finite dictionary of all binary strings of length 1 through 8, initialized with uniform mass per length. Log-space forward/backward expected segment counts, exact right-censor marginalization, soft prefix filtering with no greedy parsing. Initial left edge is modeled as a renewal boundary even when the real excerpt starts within an object. Sparse heuristic subtracts a count penalty and adds a small full-support prior; not exact penalized maximum likelihood. Online mode refits every 256 bits using a maximum 2,048-bit past window in the text experiments, replays the past under the new grammar, and never uses future observations.
- `transition314.py`: select high-mass dictionary entries plus single-bit fallback entries, learn Markov transition probabilities via soft posterior expected transitions in a deterministic-emission HMM. Initial distribution includes all positions; no supplied internal boundary. Synthetic Markov experiment learns dictionary on IID objects and transition law on a separate correlated excerpt. Online text mode jointly refits from the same rolling raw-bit window. The implementation stores forward states for EM, and the inference implementation also allocates temporary arrays; not a GPU-optimized implementation.
- `robust314.py`: learn a shared bit-flip emission probability with a weak shrinkage prior, clipping to [1e-5,.25]. Fixed-noise controls use identical dictionaries and transition learning. The learned rate is a model parameter, not an inference of externally known noise. Supports soft observations and IID or Markov transitions.
- `field314.py`: direct conditioning of all six banks, or selected banks, with a bounded additive projection of causal bit forecasts and posterior boundary probabilities of the completed sensory group. All projections start at zero. Each completed group can only affect subsequent predictions. Statistical grammar is detached, trainable projections receive neural gradients. All-bank mode adds 12*width trainable parameters. Zero-input control gives exact baseline parity. Constant and shuffled-transition controls test whether actual structure matters. These features are not autonomously learned neural token identities.

## Synthetic experiments
Five clean prefix-free seeds, five dependent-sequence seeds, twelve stress seed/environment pairs and twelve robust seed/environment pairs. Each pair contains several matched controls; results include all per-seed data. Training/evaluation excerpts are cropped inside patterns. Grammar predictions on evaluation are frozen; the context and legacy controls continue their online updates. These are controlled benchmarks using engineered pattern families and a known upper bound on object length, not evidence of general linguistic abstraction.

Clean planted patterns: `001`, `0110`, `10111`, `110001`, `1110101`. All five seeds recover the five patterns among the top five and boundary F1 = 1 after discarding 128 warm-up bits. Mean correct-object probability mass = .9984933. Mean bits/bit: sparse .469079, dense .469458, context .503049, legacy .886010, scrambled 2.060209.

Dependent sequences: learned transitions .200285, IID objects .464474, context .233024, scrambled .819808; boundary F1 1.0. Randomly chosen transition maps, not supplied to learner.

| Stress setting | Renewal loss | Context loss | Boundary F1 | Correct-object mass |
|---|---:|---:|---:|---:|
| 1% flips | .565887 | .586821 | .965793 | .934874 |
| 5% flips | .775397 | .792860 | .838386 | .741352 |
| Ambiguous patterns | .607864 | .643521 | .592148 | .736191 |
| Independent random bits | 1.001989 | 1.004092 | Not informative | .533707 |

The independent random-bit generator uses two one-bit objects, so its trivial boundary F1 is not evidence of structure. The learned grammar still allocates mass to longer patterns, and cannot be interpreted as a reliable dictionary detector on noise.

| True flip rate | Deterministic loss | Fixed .02 loss | Learned loss | Learned rate | Deterministic F1 | Learned F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .462645 | .491427 | .462716 | .000050 | 1 | 1 |
| .01 | .590510 | .544320 | .539725 | .009523 | .964800 | .980453 |
| .05 | .819097 | .749572 | .730804 | .048074 | .810802 | .890285 |
| .10 | .919269 | .905812 | .865160 | .093651 | .625624 | .750942 |

## Text experiments
CPU-only, fresh weights, 6,144 training bits per arm, four 1,024-bit panels per clean/noisy/complemented condition. Reused metadata and legal panels. Exposure-matched, not compute-matched. Detached grammar feature does not consistently improve likelihood; small improvements from direct conditioning are not stronger than the constant/shuffled controls on metadata. No promotion. All training exposure is tiny relative to model size. The true observation-error rate on text is unknown.

| Run | Parameters | Training bits | Updates | Clean loss | Noisy loss | Neural-only clean |
|---|---:|---:|---:|---:|---:|---:|
| fusion_all | 446,944 | 6,144 | 96 | 0.560272 | 0.584298 | 0.743912 |
| fusion_none | 445,792 | 6,144 | 96 | 0.560628 | 0.584527 | 0.743980 |
| legal_base | 445,792 | 6,144 | 96 | 0.559718 | 0.582410 | 0.745044 |
| legal_em | 445,792 | 6,144 | 96 | 0.560875 | 0.583678 | 0.745709 |
| legal_inject_all | 446,944 | 6,144 | 96 | 0.559399 | 0.582198 | 0.745021 |
| legal_inject_constant | 446,944 | 6,144 | 96 | 0.559639 | 0.582360 | 0.744926 |
| legal_inject_robust | 446,944 | 6,144 | 96 | 0.559373 | 0.582167 | 0.744987 |
| legal_inject_shuffle | 446,944 | 6,144 | 96 | 0.559497 | 0.582252 | 0.744979 |
| legal_inject_zero | 446,944 | 6,144 | 96 | 0.559718 | 0.582410 | 0.745044 |
| legal_markov | 445,792 | 6,144 | 96 | 0.559978 | 0.581551 | 0.745142 |
| legal_markov_iid | 445,792 | 6,144 | 96 | 0.560530 | 0.583395 | 0.744999 |
| legal_markov_shuffle | 445,792 | 6,144 | 96 | 0.560666 | 0.583158 | 0.744290 |
| legal_robust | 445,792 | 6,144 | 96 | 0.561257 | 0.583161 | 0.745264 |
| meta_base | 205,120 | 6,144 | 96 | 0.626476 | 0.679069 | 0.746778 |
| meta_dense | 205,120 | 6,144 | 96 | 0.628649 | 0.681547 | 0.747617 |
| meta_em | 205,120 | 6,144 | 96 | 0.626511 | 0.679033 | 0.747056 |
| meta_legacy | 205,120 | 6,144 | 96 | 0.626288 | 0.678975 | 0.746761 |
| meta_scramble | 205,120 | 6,144 | 96 | 0.626741 | 0.679154 | 0.747102 |
| wider_base | 445,792 | 6,144 | 96 | 0.610236 | 0.657309 | 0.719288 |
| wider_em | 445,792 | 6,144 | 96 | 0.610219 | 0.657472 | 0.719307 |
| wider_inject_all | 446,944 | 6,144 | 96 | 0.609624 | 0.656719 | 0.718452 |
| wider_inject_constant | 446,944 | 6,144 | 96 | 0.609021 | 0.656132 | 0.717634 |
| wider_inject_robust | 446,944 | 6,144 | 96 | 0.609640 | 0.656735 | 0.718473 |
| wider_inject_shuffle | 446,944 | 6,144 | 96 | 0.609182 | 0.656262 | 0.717865 |
| wider_inject_zero | 446,944 | 6,144 | 96 | 0.610236 | 0.657309 | 0.719288 |
| wider_markov | 445,792 | 6,144 | 96 | 0.611220 | 0.658213 | 0.719492 |
| wider_markov_iid | 445,792 | 6,144 | 96 | 0.610104 | 0.657255 | 0.719078 |
| wider_markov_shuffle | 445,792 | 6,144 | 96 | 0.609942 | 0.657034 | 0.717823 |
| wider_robust | 445,792 | 6,144 | 96 | 0.611311 | 0.658278 | 0.719803 |

Completed text runs: 29; aggregate bits: 178,176; updates: 2,784. Two additional wide optimizer smoke runs: 32 aggregate training bits, four updates.

## Scale and verification
The structurally conditioned 50,164,876 and 128,154,340 parameter models completed two AdamW updates each, with finite gradients and parameters. Grammar receives 256 preceding warm-up bits, followed by 16 trainable bits. This is viability testing only, without a held-out wide evaluation or baseline comparison. Peak process RSS: 1323.01 MiB and 2719.07 MiB. Six new tests plus 20 inherited targeted tests passed (26 total). Verification includes brute-force censored likelihood and posterior count equality, EM trace checks, HMM reference parity, soft-emission zero-noise parity, arbitrary grammar chunking and causal prefixes, exact neural zero-initialization parity, neural eight-bit-aligned streaming and gradient checks. Full historical suite not rerun. CUDA, mixed precision, sustained wide training and conversational generation unverified.

## Reproduction
From the extracted `v314` folder, install NumPy, Numba, PyTorch. Regenerate corpus using inherited scripts and compare hashes in result JSONs. No corpus bytes are distributed.
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results314
python license_corpus292.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest test_v309 test_v310 test_v311 test_v312 test_v313 test_v314 -q
OPENBLAS_NUM_THREADS=1 python synthetic314.py
OPENBLAS_NUM_THREADS=1 python markov_bench314.py
OPENBLAS_NUM_THREADS=1 python stress314.py
OPENBLAS_NUM_THREADS=1 python robust_bench314.py
bash run314.sh
bash confirm314.sh wider 31402 corpus/confirmation.bin
bash confirm314.sh legal 31403 corpus/licenses292.bin
bash robust_text314.sh
bash fusion314.sh
bash wide314.sh
```

## Next direction
Replace externally enumerated bit strings with a differentiable neural distribution over variable-duration objects, with posterior-weighted operator learning directly on completed objects and a held-out evidence criterion for creating and retiring objects. Use ambiguous codebooks, unpredictable noise, transformation compositions and actual text in matched audits; do not claim linguistic abstraction from synthetic recovery alone. Preserve probabilistic segmentation and non-greedy prediction. Develop bounded GPU-compatible blockwise inference before full training.
