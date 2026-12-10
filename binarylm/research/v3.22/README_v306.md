# NaNGenesis v3.06 — Bidirectional associative algebra

Promotion: v3.03 `collapsed_half` remains the pilot default. v2.99 remains the large-scale reference. The v3.04 `rate_one` candidate and v3.05 complementary fusion are available. No new v3.06 mechanism is promoted. Exact v3.05 archive included in history. No weights.

## Implemented
- `reverse`, `reverse_strong`, `reverse_deep`: a separate corrective reverse association from normalized current value to normalized preceding address, acquired only from completed groups. The reverse read augments the forward query. This is not a guaranteed mathematical inverse. `reverse_scramble` uses a deterministic signed coordinate permutation of the target but does not undo it at retrieval. `reverse_noread` is a matched unused reverse-state control; `direct_history` reads preceding key directly. `transpose` reuses the forward memory transpose, without materializing a prefix matrix.
- `persistence`, `local_half`, `local_strong`, `local_only`: add current projected value or remove the associative read. `innovation` learns value differences, adding the current value at readout; `innovation_only` omits that addition. `error_feedback` variants add/subtract residual of current completed value versus updated forward prediction. These are causal at the bank group level. Local-only mode does not functionally use acquisition projection rows.
- `value_rms`, `read_rms`, `both_rms`, `read_soft`, `read_global`, `value_soft`, `read_tanh`: independent value/read normalization and soft magnitude controls.
- `key_pair`, `key_product`, `key_difference`, `key_mix`, `key_product_only`: causal adjacent-state address construction; raw normalized historical key state retained. `key_lag`, `key_lag2`, `key_lag4`, `key_lag8`, `key_lag16` delay both acquisition and retrieval coordinates. `key_lag_query` and `key_lag_write` isolate one-sided delay; `key_lag_fast` and `key_lag4_fast` use beta=1 rather than beta=.5. All use existing rectangular projections and exact block triangular correction. No additional trainable parameters. Reverse variants add a second rectangular matrix; lag variants store raw-key history only. At 1052 width, half-width keys 528, six banks, lag4 adds 6*528*4*4=50,688 bytes per stream. At 1684 width, half-width keys 840, lag4 adds 80,640 bytes. (Actual address sizes from scale logs should be consulted.)

## Results and decision
67 completed fresh-weight arms; 1,185,664 aggregate training bits; 9,272 optimizer updates. 22 targeted tests pass (v303-v306, 5 new), including exact parent rollback, no-read parity, independently sequential forward and transpose solver parity, causal target exclusion, normalization, finite gradients and splits including chunks shorter than the largest tested delay. Not the entire historical suite.
Reverse learning did not beat its scrambled control. Local value shortcuts help the first screen but regress in wider confirmation. Normalization slightly helps metadata, regresses on legal text. Delaying both coordinates improves the wider and legal one-step comparisons, but regresses at the smallest/shortest configuration. At width 128, 4-step delay and faster writes give 0.487647 vs 0.511808 clean bits/bit; full inherited fusion gives 0.490863 vs 0.514600. At width 96 legal evaluation the same fast lag4 arm gives 0.472692 vs 0.472114, slightly worse on clean, better noisy. 50M and 128M both complete actual AdamW updates; 128M regresses. No promotion.

## Reproduction
Extract archive and enter v306/. Dependencies: torch, numpy, numba. Regenerate corpus bytes (not included):
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results306
python license_corpus292.py
python -m unittest test_v303 test_v304 test_v305 test_v306 -v
python train306.py --mode key_lag4_fast --width 128 --seed 30604 --steps 180 --chunk 64 --batch 2 --eval-bits 1024 --out results306/repro.json
python train306.py --mode key_lag4_fast --width 128 --seed 30604 --steps 180 --chunk 64 --batch 2 --eval-bits 1024 --fusion full --out results306/repro_fusion.json
python scale306.py --mode key_lag4_fast --width 1052 --seed 30605 --steps 4 --chunk 32 --eval-bits 32 --out results306/repro50.json
python scale306.py --mode key_lag4_fast --width 1684 --seed 30605 --steps 2 --chunk 32 --eval-bits 32 --out results306/repro128.json
```
Use `--mode collapsed_half` for matched parent control. Raw JSONs include args, hashes, histories and metrics. Scale evaluation is 64 bits total; no noise gaps at this length.

## Limitations
CPU only; reused public package metadata and license panels, not chat corpus; exposure matched, not compute matched. Short training and varied widths/seeds/durations confound explanations of differences. Delays, normalization floors and coupling coefficients experimentally chosen. No proof of inverse algebra, compositional generalization, autonomous discovery, sustained scaling, CUDA, mixed precision or Kaggle throughput. Gradient tests establish finite tensor gradients, not nonzero gradients for every coordinate. No checkpoint included.

## All completed arms
| Run | Parameters | Training bits | Clean bits/bit | Noisy bits/bit | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| confirm_collapsed_half | 778,624 | 23,040 | 0.511808 | 0.578486 | 0.567652 |
| confirm_key_lag | 778,624 | 23,040 | 0.509985 | 0.576508 | 0.564825 |
| confirm_key_lag16 | 778,624 | 23,040 | 0.503937 | 0.571987 | 0.560489 |
| confirm_key_lag2 | 778,624 | 23,040 | 0.497596 | 0.565939 | 0.552454 |
| confirm_key_lag4 | 778,624 | 23,040 | 0.491015 | 0.561925 | 0.543576 |
| confirm_key_lag4_fast | 778,624 | 23,040 | 0.487647 | 0.556828 | 0.540190 |
| confirm_key_lag8 | 778,624 | 23,040 | 0.492225 | 0.561017 | 0.546577 |
| confirm_key_lag_fast | 778,624 | 23,040 | 0.503737 | 0.569387 | 0.557711 |
| confirm_key_lag_query | 778,624 | 23,040 | 0.524604 | 0.589369 | 0.582421 |
| confirm_key_lag_write | 778,624 | 23,040 | 0.507349 | 0.574286 | 0.564113 |
| confirm_rate_one | 778,624 | 23,040 | 0.501083 | 0.570145 | 0.554827 |
| fusion_collapsed_half | 778,624 | 23,040 | 0.514600 | 0.581110 | 0.568241 |
| fusion_key_lag | 778,624 | 23,040 | 0.512282 | 0.579042 | 0.564805 |
| fusion_key_lag4 | 778,624 | 23,040 | 0.493119 | 0.564469 | 0.543614 |
| fusion_key_lag4_fast | 778,624 | 23,040 | 0.490863 | 0.560091 | 0.541434 |
| legal_both_rms | 445,792 | 30,720 | 0.477280 | 0.518810 | 0.630519 |
| legal_collapsed_half | 445,792 | 30,720 | 0.472114 | 0.515805 | 0.620606 |
| legal_key_difference | 445,792 | 30,720 | 0.468495 | 0.511402 | 0.609785 |
| legal_key_lag | 445,792 | 30,720 | 0.468242 | 0.509395 | 0.611781 |
| legal_key_lag4 | 445,792 | 30,720 | 0.478401 | 0.514960 | 0.631759 |
| legal_key_lag4_fast | 445,792 | 30,720 | 0.472692 | 0.508399 | 0.620487 |
| legal_key_lag8 | 445,792 | 30,720 | 0.470800 | 0.512355 | 0.644379 |
| legal_key_product_only | 445,792 | 30,720 | 0.471626 | 0.510976 | 0.620228 |
| legal_rate_one | 445,792 | 30,720 | 0.479363 | 0.519594 | 0.640576 |
| legal_read_rms | 445,792 | 30,720 | 0.477446 | 0.518995 | 0.631163 |
| legal_read_soft | 445,792 | 30,720 | 0.480325 | 0.522399 | 0.632423 |
| scale_1052_collapsed_half | 50,152,252 | 128 | 1.018691 | 1.018691 | 1.011566 |
| scale_1052_key_lag4_fast | 50,152,252 | 128 | 1.016496 | 1.016496 | 1.003866 |
| scale_1684_collapsed_half | 128,134,132 | 64 | 1.114697 | 1.114697 | 1.156433 |
| scale_1684_key_lag4_fast | 128,134,132 | 64 | 1.140100 | 1.140100 | 1.199363 |
| screen_collapsed_half | 205,120 | 7,680 | 0.729028 | 0.750221 | 0.745862 |
| screen_direct_history | 205,120 | 7,680 | 0.729200 | 0.750496 | 0.745532 |
| screen_error_feedback | 205,120 | 7,680 | 0.729073 | 0.749799 | 0.745413 |
| screen_error_feedback_deep | 205,120 | 7,680 | 0.730226 | 0.751066 | 0.746431 |
| screen_error_feedback_half | 205,120 | 7,680 | 0.728268 | 0.749416 | 0.744715 |
| screen_error_feedback_negative | 205,120 | 7,680 | 0.729406 | 0.750760 | 0.748013 |
| screen_innovation | 205,120 | 7,680 | 0.737239 | 0.756960 | 0.753744 |
| screen_innovation_only | 205,120 | 7,680 | 0.734480 | 0.755999 | 0.751854 |
| screen_key_lag | 205,120 | 7,680 | 0.746975 | 0.765669 | 0.761869 |
| screen_key_lag2 | 205,120 | 7,680 | 0.731930 | 0.752139 | 0.748482 |
| screen_key_lag4 | 205,120 | 7,680 | 0.732151 | 0.755085 | 0.748816 |
| screen_local_half | 205,120 | 7,680 | 0.726310 | 0.747748 | 0.742460 |
| screen_local_only | 205,120 | 7,680 | 0.734550 | 0.754472 | 0.747755 |
| screen_local_strong | 205,120 | 7,680 | 0.724897 | 0.743611 | 0.739369 |
| screen_persistence | 205,120 | 7,680 | 0.723731 | 0.744550 | 0.739290 |
| screen_reverse | 205,120 | 7,680 | 0.729226 | 0.750505 | 0.745685 |
| screen_reverse_deep | 205,120 | 7,680 | 0.728477 | 0.749810 | 0.745179 |
| screen_reverse_scramble | 205,120 | 7,680 | 0.727833 | 0.749330 | 0.744599 |
| screen_reverse_strong | 205,120 | 7,680 | 0.729979 | 0.751344 | 0.745856 |
| screen_transpose | 205,120 | 7,680 | 0.732526 | 0.753881 | 0.748079 |
| wide_both_rms | 445,792 | 20,480 | 0.530405 | 0.593660 | 0.598170 |
| wide_collapsed_half | 445,792 | 20,480 | 0.532734 | 0.597199 | 0.600814 |
| wide_key_difference | 445,792 | 20,480 | 0.531039 | 0.597690 | 0.596255 |
| wide_key_lag | 445,792 | 20,480 | 0.523730 | 0.591776 | 0.588743 |
| wide_key_mix | 445,792 | 20,480 | 0.532651 | 0.598365 | 0.600472 |
| wide_key_pair | 445,792 | 20,480 | 0.541240 | 0.605518 | 0.610815 |
| wide_key_product | 445,792 | 20,480 | 0.533055 | 0.597628 | 0.600409 |
| wide_key_product_only | 445,792 | 20,480 | 0.532025 | 0.596596 | 0.599601 |
| wide_local_half | 445,792 | 20,480 | 0.542087 | 0.606570 | 0.610858 |
| wide_local_only | 445,792 | 20,480 | 0.553809 | 0.615421 | 0.625602 |
| wide_persistence | 445,792 | 20,480 | 0.548225 | 0.612590 | 0.618331 |
| wide_read_global | 445,792 | 20,480 | 0.533609 | 0.596892 | 0.601077 |
| wide_read_rms | 445,792 | 20,480 | 0.531675 | 0.595063 | 0.599937 |
| wide_read_soft | 445,792 | 20,480 | 0.530341 | 0.593883 | 0.598026 |
| wide_read_tanh | 445,792 | 20,480 | 0.535972 | 0.599562 | 0.604576 |
| wide_value_rms | 445,792 | 20,480 | 0.534157 | 0.598369 | 0.602580 |
| wide_value_soft | 445,792 | 20,480 | 0.533991 | 0.598231 | 0.602307 |
