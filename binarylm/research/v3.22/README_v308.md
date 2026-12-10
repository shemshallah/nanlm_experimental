# NaNGenesis v3.08 — Hierarchical temporal intelligence

Promotion: `train308.py` defaults to `filter_uniform_fast` as a provisional likelihood-focused pilot. `collapsed_half` remains the exact prior pilot / matched control, v2.99 remains the conservative large-scale reference, and `key_lag4_fast` remains a strong alternative. Library class `Compressed` retains its parent default for compatibility. No checkpoint weights retained. The complete v3.07 archive is preserved byte-for-byte in history.

## Implementation
- `EventBank`: variable-duration pooled projected keys and values, shared bank boundaries (or per-head clocks for hybrid variants), completed-event key acquisition and partial-event query. Fixed hierarchical periods (1,1,2,2,4,8), or adjacent key cosine novelty/repeat threshold .2 with deterministic periodic bounds. `event_pos*` binds within-event positions via cyclic coordinate permutations before pooling. Hybrid variants keep selected heads synchronous while compressing the remaining heads. `event_exact` recovers the parent up to floating-point tolerance. `event_held_query` and `event_fixed_lag` are aliases. No learned boundary objective or sparse feedforward execution. No claim of learned alphabet.
- `FilterBank`: boundary-free causal FIR on normalized shared coordinates. For each head, combine lags (0,1,2,4,8,16), normalize again, and use the result for both acquisition and retrieval. Uniform filter uses equal weights, beta=.5; `filter_uniform_fast` beta=1. Both preserve parameter count and add 16 historical key vectors per bank. `filter_delay4` uses fixed softmax logits (0,0,0,4,0,0) and beta=1; `filter_delay4_learned` makes these trainable; `filter_learned` starts uniform with beta=.5. Learned and signed versions add 144 parameters. Filter weights are global per head, not context-specific. The signed version is implemented/tested but not benchmarked. No extra bank sweep.

## Findings
Event pooling loses predictive detail. Positional binding and selective compression recover some but not all performance. The selective hybrid loses in the wider comparison. The uniform fast filter improves clean/noisy integrated and neural-only loss across three matched configurations, including legal text. It also improves the legal-text comparison with the inherited full fusion. The slower uniform filter is slightly stronger on the legal panel; the fast filter wins on width 128 metadata. The fixed delayed candidate is still much stronger on that latter panel. Binary accuracy decreases from 81.38% to 80.73% there despite improved likelihood. Do not infer general language intelligence or scaling from these small pilots. Wide smoke tests at 50M and 128M complete; 50M effectively tied, 128M slightly better after only two updates and 64 evaluated bits. Wide noise panel has no inserted noise gaps. All 30 targeted v303-v308 unittest cases pass (including mode subtests, prefix causality, 8-bit-aligned stream splitting, gradients, exact-parent parity, sequential event recurrence). First attempted test split used 7 raw bits, rejected by inherited phase lattice's T%8 constraint; corrected test to 8-bit chunks. A combined test/scale call timed out; interrupted 50M arm reran successfully. No full historical suite or GPU tests.

## Reproduction
Extract and enter v308/. Requires torch, numpy, numba and the local package metadata and license sources. Corpus bytes and weights not distributed; compare recorded corpus hashes/versions. CPU only; training panels use package descriptions and held-out package descriptions / license text.
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results308
python license_corpus292.py
python -m unittest test_v303 test_v304 test_v305 test_v306 test_v307 test_v308 -q
python train308.py --mode filter_uniform_fast --width 96 --seed 30802 --steps 100 --chunk 64 --batch 2 --eval-bits 768 --out results308/repro.json
python scale308.py --mode filter_uniform_fast --width 1052 --seed 30805 --steps 4 --chunk 32 --eval-bits 32 --out results308/repro50.json
python scale308.py --mode filter_uniform_fast --width 1684 --seed 30805 --steps 2 --chunk 32 --eval-bits 32 --out results308/repro128.json
```
All experiments use fresh weights, equal exposures within groups, not compute-matched. Corpus panels reused; initialization, width and exposure confounded across groups. Thresholds, position bindings, lags and write rates selected experimentally. No CUDA, mixed precision, sustained wide training, generation or autonomous segmentation claim.

## Completed arms
40 arms; 409,984 aggregate bits; 3,212 optimizer updates.

| Run | Parameters | Train bits | Clean | Noise | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| confirm_collapsed_half | 778,624 | 15,360 | 0.574994 | 0.625682 | 0.606482 |
| confirm_filter_uniform | 778,624 | 15,360 | 0.570597 | 0.620189 | 0.602500 |
| confirm_filter_uniform_fast | 778,624 | 15,360 | 0.566413 | 0.619412 | 0.596974 |
| confirm_key_lag4_fast | 778,624 | 15,360 | 0.543337 | 0.599176 | 0.577218 |
| legal_collapsed_half | 445,792 | 15,360 | 0.480510 | 0.528430 | 0.626712 |
| legal_filter_delay4 | 445,792 | 15,360 | 0.505884 | 0.539875 | 0.643498 |
| legal_filter_uniform | 445,792 | 15,360 | 0.472790 | 0.521666 | 0.611037 |
| legal_filter_uniform_fast | 445,792 | 15,360 | 0.473459 | 0.522803 | 0.614420 |
| legal_full_collapsed_half | 445,792 | 15,360 | 0.483453 | 0.531841 | 0.626828 |
| legal_full_filter_uniform_fast | 445,792 | 15,360 | 0.475475 | 0.525458 | 0.614677 |
| legal_key_lag4_fast | 445,792 | 15,360 | 0.484230 | 0.529323 | 0.625883 |
| legal_rate_one | 445,792 | 15,360 | 0.543266 | 0.575664 | 0.730027 |
| scale128_collapsed_half | 128,134,132 | 64 | 1.163024 | 1.163024 | 1.179677 |
| scale128_filter_uniform_fast | 128,134,132 | 64 | 1.114780 | 1.114780 | 1.121313 |
| scale50_collapsed_half | 50,152,252 | 128 | 1.058508 | 1.058508 | 1.062795 |
| scale50_filter_uniform_fast | 50,152,252 | 128 | 1.058490 | 1.058490 | 1.056008 |
| screen_clock_hierarchy | 205,120 | 7,680 | 0.820601 | 0.837871 | 0.843525 |
| screen_collapsed_half | 205,120 | 7,680 | 0.822690 | 0.837875 | 0.847153 |
| screen_event_fixed | 205,120 | 7,680 | 0.838284 | 0.852328 | 0.859527 |
| screen_event_fixed_fast | 205,120 | 7,680 | 0.837317 | 0.850166 | 0.859500 |
| screen_event_held_query | 205,120 | 7,680 | 0.842353 | 0.855080 | 0.859209 |
| screen_event_hybrid_fast | 205,120 | 7,680 | 0.830916 | 0.845991 | 0.851665 |
| screen_event_hybrid_one | 205,120 | 7,680 | 0.822510 | 0.836282 | 0.847167 |
| screen_event_hybrid_pos | 205,120 | 7,680 | 0.830115 | 0.846651 | 0.854367 |
| screen_event_hybrid_slow | 205,120 | 7,680 | 0.826077 | 0.839050 | 0.850474 |
| screen_event_mixed_pos | 205,120 | 7,680 | 0.830856 | 0.844857 | 0.852354 |
| screen_event_novel | 205,120 | 7,680 | 0.835914 | 0.847638 | 0.856944 |
| screen_event_pos | 205,120 | 7,680 | 0.837001 | 0.848921 | 0.857700 |
| screen_event_pos_fast | 205,120 | 7,680 | 0.829197 | 0.841353 | 0.851090 |
| screen_event_pos_raw | 205,120 | 7,680 | 0.824321 | 0.842534 | 0.847110 |
| screen_event_raw_query | 205,120 | 7,680 | 0.841141 | 0.855079 | 0.862652 |
| screen_event_repeat | 205,120 | 7,680 | 0.832532 | 0.846043 | 0.853294 |
| wide_clock_hierarchy | 445,792 | 12,800 | 0.616990 | 0.664979 | 0.657237 |
| wide_collapsed_half | 445,792 | 12,800 | 0.626491 | 0.671192 | 0.669825 |
| wide_event_hybrid_one | 445,792 | 12,800 | 0.650628 | 0.684646 | 0.692394 |
| wide_filter_delay4 | 445,792 | 12,800 | 0.606584 | 0.658413 | 0.651832 |
| wide_filter_delay4_learned | 445,936 | 12,800 | 0.606585 | 0.658415 | 0.651834 |
| wide_filter_learned | 445,936 | 12,800 | 0.627771 | 0.673023 | 0.671070 |
| wide_filter_uniform_fast | 445,792 | 12,800 | 0.607578 | 0.661382 | 0.648575 |
| wide_key_lag4_fast | 445,792 | 12,800 | 0.607281 | 0.659024 | 0.652314 |
