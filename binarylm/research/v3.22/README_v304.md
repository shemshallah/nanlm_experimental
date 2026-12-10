# NaNGenesis v3.04 — Associative consolidation and contextual plasticity

## Promotion
The v3.03 `collapsed_half` pilot is the parent and default in `train304.py`. The large-scale `scale304.py` default remains `base` (v2.99). No v3.04 candidate is promoted unconditionally: the stronger write rates improve standalone pilots but regress with the historical full memory fusion. No trained weights included. The exact v3.03 archive is included in history.

## Implemented mechanisms
- `basis`: one learned acquisition/retrieval projection shared among all six banks; each bank projects its own normalized representation. Initialization copies the first parent's address matrix, while all bank value matrices are preserved.
- `anchor`: all banks use the first bank's causal address trajectory, with independent value matrices. Mathematically the memory columns can be concatenated; this implementation retains per-bank state and separate solves. `blend` mixes normalized local and anchor addresses. `consolidated` adds half the tanh of the preceding bank's same-time retrieved value to the current value target. These do not implement unrestricted cyclic computation or autonomous basis growth.
- `scrambled`: bank-specific static signed coordinate permutation, applied consistently to keys and queries. This is an orthogonal symmetry control, not a semantic mismatch. Expected to reproduce `anchor` to numerical tolerance.
- `clock_basis`: within each bank, the four retention operators share a single learned key trajectory, with independent partitioned values. `clock_full` retrieves the full value vector at each retention timescale and averages results; `clock_full_mix` learns a softmax mixture; `clock_full_narrow` reduces address width further. Full-value modes increase associative matrix storage fourfold relative to clock_basis, except narrow mode which approximately matches it. No reduction in number of temporal solves.
- `plastic_rate`, `plastic_decay`, `plastic_joint`, `plastic_strong`: context-dependent write rate beta in (0,1) and log decay scaled by exp(2*tanh(score)). Zero-initialized selectors preserve parent dynamics at beta=.5 except strong mode, initialized at .75. Fixed-rate controls .125, .25, .75, .9, 1.0. Exact block-parallel triangular solution with per-row beta and cumulative log decay; independently checked against sequential recurrence. All modifications preserve the six banks and eight predictive phase hypotheses, transition encoding and literal context mixer. Historical full fusion remains available using --full.

## Results and limitations
40 completed fresh-weight experiments, 499,584 aggregate training bits and 3,912 optimizer updates. Exposures are matched within panels, not compute budgets. Cross-bank sharing loses; cross-clock sharing improves the first screen but not wider integrated likelihood. Faster writes improve three standalone panels; full fusion reverses the improvement. Wide 50M and 128M smoke comparisons are mixed and use only 128/64 bits of training respectively, with 64 evaluated bits, so nominal noisy audits duplicate clean. None supports scaling promotion. Dataset bytes regenerated from installed public package descriptions and common licenses; training and confirmation SHA-256 match the v3.03 recorded files. These are small reused panels, not broad language validation. All 17 targeted tests from v3.02/v3.03/v3.04 passed; entire older suite not rerun. CPU only; no CUDA or mixed precision, peak GPU memory, sustained training, checkpoint recovery or conversational generation verified. Static coordinate permutation is not evidence of semantic transfer. Experimental choices: key sharing axes, consolidation gain, rate and decay ranges, seeds and widths. Results JSONs record exact arguments, hashes, panel losses and histories.

## Reproduction
From v304/ (Python with torch, numpy, numba):
```
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292
python license_corpus292.py
python -m unittest test_v302 test_v303 test_v304 -v
python train304.py --mode rate_one --width 128 --steps 160 --chunk 64 --batch 2 --eval-bits 1024 --seed 30402 --out results304/repro.json
python train304.py --mode rate_one --width 96 --steps 120 --chunk 64 --batch 2 --eval-bits 1024 --seed 30404 --dev corpus/licenses292.bin --full --out results304/repro_fusion.json
python scale304.py --mode rate_one --width 1052 --steps 4 --chunk 32 --eval-bits 32 --seed 30405 --out results304/repro50.json
python scale304.py --mode rate_one --width 1684 --steps 2 --chunk 32 --eval-bits 32 --seed 30405 --out results304/repro128.json
```
Compare `--mode collapsed_half` on the same arguments. Corpus binary bytes and checkpoints excluded. Corpus manifests included. All previously tested implementations preserved in parent archive.

## Completed runs
| Run | Parameters | Training bits | Clean bits/bit | Noisy bits/bit | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| fusion_collapsed_half | 445,792 | 15,360 | 0.554703 | 0.585055 | 0.774524 |
| fusion_plastic_strong | 450,400 | 15,360 | 0.559292 | 0.589972 | 0.775341 |
| fusion_rate_one | 445,792 | 15,360 | 0.566737 | 0.597443 | 0.787304 |
| fusion_rate_threequarter | 445,792 | 15,360 | 0.556481 | 0.587945 | 0.772454 |
| legal_clock_basis | 425,056 | 20,480 | 0.471744 | 0.513501 | 0.606176 |
| legal_collapsed_half | 445,792 | 20,480 | 0.469907 | 0.512385 | 0.599053 |
| legal_plastic_joint | 450,400 | 20,480 | 0.468318 | 0.510939 | 0.595620 |
| legal_rate_one | 445,792 | 20,480 | 0.468393 | 0.509790 | 0.579345 |
| legal_rate_threequarter | 445,792 | 20,480 | 0.469221 | 0.511851 | 0.594096 |
| scale128_collapsed_half | 128,134,132 | 64 | 1.157736 | 1.157736 | 1.207137 |
| scale128_rate_one | 128,134,132 | 64 | 1.150072 | 1.150072 | 1.186898 |
| scale50_collapsed_half | 50,152,252 | 128 | 1.057860 | 1.057860 | 1.064197 |
| scale50_rate_one | 50,152,252 | 128 | 1.066605 | 1.066605 | 1.074924 |
| screen_anchor | 194,880 | 7,680 | 0.764350 | 0.781954 | 0.784625 |
| screen_basis | 194,880 | 7,680 | 0.768561 | 0.787214 | 0.789717 |
| screen_blend | 194,880 | 7,680 | 0.766037 | 0.783919 | 0.786485 |
| screen_clock_basis | 195,904 | 7,680 | 0.752789 | 0.773443 | 0.773600 |
| screen_clock_full | 195,904 | 7,680 | 0.753091 | 0.773552 | 0.773660 |
| screen_clock_full_mix | 197,440 | 7,680 | 0.752774 | 0.773302 | 0.773392 |
| screen_clock_full_narrow | 193,600 | 7,680 | 0.764818 | 0.782268 | 0.785460 |
| screen_collapsed_half | 205,120 | 7,680 | 0.759729 | 0.779007 | 0.781845 |
| screen_consolidated | 194,880 | 7,680 | 0.765906 | 0.783474 | 0.786411 |
| screen_plastic_decay | 206,656 | 7,680 | 0.759489 | 0.778797 | 0.781629 |
| screen_plastic_joint | 208,192 | 7,680 | 0.759106 | 0.778430 | 0.781327 |
| screen_plastic_rate | 206,656 | 7,680 | 0.759374 | 0.778665 | 0.781564 |
| screen_rate_eighth | 205,120 | 7,680 | 0.761213 | 0.780599 | 0.781303 |
| screen_rate_one | 205,120 | 7,680 | 0.755338 | 0.776008 | 0.779953 |
| screen_rate_quarter | 205,120 | 7,680 | 0.760931 | 0.780111 | 0.781883 |
| screen_rate_threequarter | 205,120 | 7,680 | 0.756070 | 0.775836 | 0.779280 |
| screen_scrambled | 194,880 | 7,680 | 0.764350 | 0.781954 | 0.784625 |
| wide_clock_basis | 741,760 | 20,480 | 0.537977 | 0.602918 | 0.596205 |
| wide_clock_full | 741,760 | 20,480 | 0.539456 | 0.604329 | 0.598224 |
| wide_clock_full_mix | 744,832 | 20,480 | 0.540014 | 0.604593 | 0.599110 |
| wide_collapsed_half | 778,624 | 20,480 | 0.536312 | 0.601323 | 0.597641 |
| wide_plastic_joint | 784,768 | 20,480 | 0.532044 | 0.597705 | 0.592729 |
| wide_plastic_strong | 784,768 | 20,480 | 0.526059 | 0.593329 | 0.586194 |
| wide_rate_nine | 778,624 | 20,480 | 0.525895 | 0.593350 | 0.586719 |
| wide_rate_one | 778,624 | 20,480 | 0.523632 | 0.589783 | 0.584250 |
| wide_rate_quarter | 778,624 | 20,480 | 0.544382 | 0.607678 | 0.607871 |
| wide_rate_threequarter | 778,624 | 20,480 | 0.528516 | 0.595570 | 0.588112 |
