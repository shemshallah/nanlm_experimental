# NaNGenesis v3.18 — Predictive state closure

**Promotion:** unchanged user-promoted v3.09 resonance branch (`--mode resonance_local --kind base`); v3.08 fallback retained. New variants are candidates only. No checkpoints or corpus bytes distributed. Parent archive included byte-for-byte.

## Reconstruction
`closure318.py` maintains a normalized law over all H-bit futures. Predict the leading bit before observation, condition on that bit, remove it and extend each remaining tail with a learned Bernoulli conditional. Closed mode preserves the overlapping tail marginal exactly in mathematical arithmetic; probabilities are guarded by finite-precision clamps. Relaxed mode permits a learned tail reweighting. Free mode uses the identical network parameterization to predict a new distribution without enforcing overlap. The standalone embedding table is registered but unused in the standalone likelihood loss; it participates in the joint neural model. H=3 or 5, hidden width 16, two-layer tanh extension network. State transition is sequential. `field318.py` injects posterior predictive embeddings and normalized entropy (not boundary probabilities) into the six-bank core through inherited zero-initialized projections, and adds a learned zero-initialized log-odds gain. `joint_closure_aux` adds a training-only joint future log likelihood for complete windows; no future labels used in forward prediction. `joint` retains v3.15 flat objects. Base path remains unchanged.

## Controlled experiments
Noisy parity Markov task x[t]=x[t-1] XOR x[t-3] XOR Bernoulli(.08), entropy 0.402179 bits/bit. Dependent variable-length object stream inherited from bench315; 5 patterns and .9 cyclic transitions with random fallback. IID null uses independent fair bits. Train 100 updates, 16 streams of 64 bits, random training excerpts with replacement; score after 8-bit burn-in during training; evaluate independent stream after 128-bit burn-in, no optimizer updates. Each arm 102400 training-bit exposures. Labels and boundaries not supplied. Context control is an order-8 learned literal context table, not an optimal order-3 count predictor. No claim of semantic discovery or superiority to optimal Markov predictors. `flat24` matches capacity approximately, not exactly. H=5 has 1376 registered params, flat24 1224. Joint scoring aux weight .5. 

| Run | Registered parameters | Loss (bits/bit) | Accuracy |
|---|---:|---:|---:|
| dependent_31801_closed | 368 | 0.264934 | 0.960317 |
| dependent_31801_closed_H5_A.5 | 1,376 | 0.175235 | 0.965402 |
| dependent_31801_closed_H5_A0 | 1,376 | 0.173788 | 0.966270 |
| dependent_31801_flat | 328 | 0.230290 | 0.960193 |
| dependent_31801_flat24_H3 | 1,224 | 0.244942 | 0.952877 |
| dependent_31801_free | 368 | 0.538575 | 0.838914 |
| dependent_31801_relaxed | 368 | 0.250283 | 0.963542 |
| dependent_31802_closed_H3_A0 | 368 | 0.339462 | 0.946553 |
| dependent_31802_closed_H5 | 1,376 | 0.169344 | 0.967386 |
| dependent_31802_flat24_H3 | 1,224 | 0.253290 | 0.951141 |
| dependent_31802_flat_H3_A0 | 328 | 0.266177 | 0.939732 |
| dependent_31802_free_H5 | 1,376 | 0.788667 | 0.695685 |
| iid_31803_closed_H3_A0 | 368 | 1.000249 | 0.506572 |
| markov_31801_closed | 368 | 0.408488 | 0.920635 |
| markov_31801_context_H3_A0 | 320 | 0.446619 | 0.919891 |
| markov_31801_flat | 328 | 0.446908 | 0.904886 |
| markov_31801_free | 368 | 1.002640 | 0.483631 |
| markov_31801_relaxed | 368 | 0.404196 | 0.920635 |
| markov_31802_closed | 368 | 0.391002 | 0.924479 |
| markov_31802_flat | 328 | 0.450599 | 0.903770 |
| markov_31802_free | 368 | 1.000787 | 0.496652 |
| markov_31802_relaxed | 368 | 0.392019 | 0.924479 |

## Text experiments
Fresh weights, inherited metadata training corpus and reused held-out metadata/legal panels, matched exposure not compute. Corpus regeneration matched prior train SHA256. `train318.py` uses ordinary inherited predictive objective and .5 auxiliary object loss (when active). Neural-only loss includes object forecast when enabled, not isolated six-bank likelihood. Four evaluation excerpts per condition. Noise gaps use inherited gaps generator; short panels may contain few inserted gaps. No promotion: three-bit closure tied/negative on metadata, five-bit closure and joint auxiliary nearly tied on legal, flat objects stronger. Full fusion uses inherited directional and episodic mechanisms.

| Run | Parameters | Train bits | Clean | Noise | Flip | Neural-plus-object clean |
|---|---:|---:|---:|---:|---:|---:|
| fusion_base | 451,305 | 6,400 | 0.557221 | 0.583208 | 0.557103 | 0.765125 |
| fusion_joint | 451,305 | 6,400 | 0.551909 | 0.578103 | 0.557029 | 0.760770 |
| fusion_joint_closure_long | 452,353 | 6,400 | 0.556570 | 0.582578 | 0.557436 | 0.765831 |
| legal_base | 451,305 | 6,400 | 0.552838 | 0.578041 | 0.552880 | 0.762483 |
| legal_joint | 451,305 | 6,400 | 0.547704 | 0.572970 | 0.552822 | 0.758181 |
| legal_joint_closure | 451,345 | 6,400 | 0.552199 | 0.577471 | 0.552226 | 0.762234 |
| legal_joint_closure_aux | 452,353 | 6,400 | 0.552125 | 0.577259 | 0.553720 | 0.763418 |
| legal_joint_closure_long | 452,353 | 6,400 | 0.552164 | 0.577291 | 0.553321 | 0.763142 |
| text64_base | 208,905 | 5,120 | 0.774146 | 0.791660 | 0.773856 | 0.800934 |
| text64_joint | 208,905 | 5,120 | 0.770123 | 0.787567 | 0.777034 | 0.796524 |
| text64_joint_closure | 208,945 | 5,120 | 0.774467 | 0.791740 | 0.775159 | 0.801108 |
| text64_joint_closure_free | 208,945 | 5,120 | 0.775116 | 0.792384 | 0.775136 | 0.801689 |
| text64_joint_closure_relaxed | 208,945 | 5,120 | 0.774410 | 0.791653 | 0.775300 | 0.800903 |

## Large-width smoke tests
Two actual AdamW updates each, one stream, 16 total bits per arm. Finite gradients and weights. No held-out evaluation.
- Width 1052: 50,210,437 parameters; peak process RSS 1319.80 MiB.
- Width 1684: 128,226,445 parameters; peak process RSS 2718.27 MiB.

## Verification and limitations
20 targeted tests passed (16 inherited plus 4 new); exact closure overlap and full trajectory enumeration verified in FP64 on ordinary normalized states, causal streaming and finite gradients, joint field streaming at 8-bit-aligned chunk sizes. No claim of exactness under extreme underflow/clipping. 22 controlled synthetic runs, 2,252,800 aggregate training-bit exposures (repeated samples across arms); 13 text runs plus two scale tests, 76,832 aggregate text training bits, 1,204 text optimizer updates. CPU-only. All synthetic tasks, horizon and hidden widths, aux strengths and seeds are chosen experimental settings. Full historical suite not rerun. Exponential horizon size, sequential recurrence, short corpus exposure, reused validation data, and no CUDA, sustained wide training or generation verification. No new model promoted.

## Reproduction
Install PyTorch, NumPy, Numba. Restore corpora using `python metadata_corpus.py --out corpus`, `python confirmation_corpus.py`, `mkdir -p results292; python license_corpus292.py`; ensure hashes match recorded runs. `python reproduce318.py` reruns all new experiments sequentially and targeted tests. Per-run JSON records settings and loss history. Use `python train318.py --help` for alternate configurations. Earlier entry points remain intact. Parent SHA256: f77a1cadc0b59a5b1be919af19016a23d9bc9dfc78649565ebb197ad79fdd0fe
