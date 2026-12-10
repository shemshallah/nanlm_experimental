# NaNGenesis v3.11 — Experience-conditioned computational operators

## Status
The executable default remains `resonance_local` (v3.09, user-directed experimental promotion). `filter_uniform_fast` is the v3.08 fallback; no v3.11 variant is promoted. The v3.10 archive is embedded byte-for-byte (SHA256 `6edcd88149652bac95f701252d14712006bbc90116aee7836901fd6b41849991`). No weights are included.

## Implementation
`operators311.py` uses the existing six-bank resonant recurrence and shared acquisition/retrieval geometry. A bounded diagonal gain modulates the existing feedforward hidden activations (equivalent to scaling output matrix columns), associative reads, acquired values, or the feedforward input. Fixed modal gains use eight scalar controls per bank; learned gains use a zero-initialized projection plus bias. Acquired-value variants use normalized associative reads, current values, residuals or fixed signed head-permuted controls; the deep-only mode restricts modulation to the deepest two banks. Fixed modes add no trainable parameters or persistent tensors. Learned modes add parameters. A fixed signed permutation is not an adequate null for a learned unrestricted projection (the projection can undo it); no causal meaning is inferred from such a comparison. The gain magnitudes and group assignments are experimental choices. No explicit new low-rank matrix is stored or optimized online. All predictions remain causal under the existing aligned-chunk protocol.

## Results and limitations
32 completed fresh-weight experiments, 254,976 aggregate training bits, 1,998 optimizer updates. Initial fixed local and static gains are stronger than the resonant gain; wider metadata reverses the gains. Legal text favors acquired modulation over resonance but v3.08 wins the standalone comparison. Large models complete two updates each; this is an optimizer smoke test only (64 held-out bits per condition, no inserted noise in these tiny panels). One interrupted deep-only arm was rerun. All 12 targeted v309-v311 unittest cases pass (including every new mode in subtests, exact zero/default/learned-initialization parity, finite gradients, causal prefix and aligned split-stream parity). Earlier suites were not rerun. CPU only; no sustained wide learning, GPU throughput, mixed precision or conversational generation verified. Reused metadata and legal text evaluation panels, no claim of general language ability. Exposure matched, not compute matched. The corpus is excluded; generate it with the inherited scripts and verify the hashes against JSON results.

## Reproduction
Requires torch, numpy, numba. From extracted project root (or v311/):
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results311
python license_corpus292.py
OMP_NUM_THREADS=1 python -m unittest test_v309 test_v310 test_v311 -q
python train311.py --mode op_acquired --width 96 --seed 31102 --steps 100 --batch 2 --chunk 64 --eval-bits 768 --out results311/repro.json
python scale311.py --mode op_acquired --width 1052 --seed 31104 --steps 2 --chunk 32 --eval-bits 32 --out results311/repro_scale.json
```
`train311.py` and `scale311.py` default to the promoted resonance path. `--mode filter_uniform_fast` restores v3.08, `--full` enables inherited full fusion in training. `run311.sh` supports parallel pilot reproduction through environment variables.

## All completed experiments
| Run | Parameters | Training bits | Clean bits/bit | Noisy bits/bit | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| fusion_filter_uniform_fast | 445,792 | 8,960 | 0.540932 | 0.562039 | 0.783366 |
| fusion_op_acquired | 445,792 | 8,960 | 0.542325 | 0.565077 | 0.788907 |
| fusion_resonance_local | 445,792 | 8,960 | 0.548038 | 0.572382 | 0.798820 |
| legal_filter_uniform_fast | 445,792 | 8,960 | 0.537011 | 0.558157 | 0.783347 |
| legal_op_acquired | 445,792 | 8,960 | 0.538889 | 0.562082 | 0.788622 |
| legal_op_input | 445,792 | 8,960 | 0.541500 | 0.565704 | 0.794944 |
| legal_op_input_local | 445,792 | 8,960 | 0.540896 | 0.564543 | 0.790790 |
| legal_op_input_scramble | 445,792 | 8,960 | 0.543307 | 0.567557 | 0.794763 |
| legal_resonance_local | 445,792 | 8,960 | 0.544929 | 0.569486 | 0.799292 |
| scale1052_op_acquired | 50,152,252 | 64 | 1.042710 | 1.042710 | 1.047325 |
| scale1052_resonance_local | 50,152,252 | 64 | 1.044829 | 1.044829 | 1.049836 |
| scale1684_op_acquired | 128,134,132 | 64 | 1.115134 | 1.115134 | 1.150604 |
| scale1684_resonance_local | 128,134,132 | 64 | 1.107482 | 1.107482 | 1.143414 |
| screen_op_learned | 206,704 | 5,120 | 0.731834 | 0.756193 | 0.760646 |
| screen_op_learned_static | 206,704 | 5,120 | 0.732058 | 0.756392 | 0.760831 |
| screen_op_local | 205,120 | 5,120 | 0.726751 | 0.751384 | 0.755783 |
| screen_op_read | 205,120 | 5,120 | 0.730989 | 0.755916 | 0.760773 |
| screen_op_resonant | 205,120 | 5,120 | 0.729790 | 0.754331 | 0.758496 |
| screen_op_scramble | 205,120 | 5,120 | 0.731468 | 0.755664 | 0.760407 |
| screen_op_static | 205,120 | 5,120 | 0.728982 | 0.753509 | 0.758020 |
| screen_op_value | 205,120 | 5,120 | 0.731622 | 0.756341 | 0.761476 |
| screen_resonance_local | 205,120 | 5,120 | 0.732105 | 0.756440 | 0.760873 |
| wide_filter_uniform_fast | 445,792 | 12,800 | 0.616166 | 0.667370 | 0.666604 |
| wide_op_acquired | 445,792 | 12,800 | 0.639399 | 0.689239 | 0.696926 |
| wide_op_acquired_deep | 445,792 | 12,800 | 0.642221 | 0.692092 | 0.699772 |
| wide_op_acquired_error | 445,792 | 12,800 | 0.642268 | 0.689215 | 0.699649 |
| wide_op_acquired_local | 445,792 | 12,800 | 0.638538 | 0.688454 | 0.695611 |
| wide_op_acquired_scramble | 445,792 | 12,800 | 0.644931 | 0.695743 | 0.700806 |
| wide_op_local | 445,792 | 12,800 | 0.642467 | 0.690397 | 0.700880 |
| wide_op_resonant | 445,792 | 12,800 | 0.640597 | 0.687779 | 0.697425 |
| wide_op_static | 445,792 | 12,800 | 0.638476 | 0.683440 | 0.695133 |
| wide_resonance_local | 445,792 | 12,800 | 0.622904 | 0.671965 | 0.676246 |
