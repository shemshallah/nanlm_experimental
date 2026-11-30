# Bank-by-bank analysis

Checkpoint: `artifacts/run/final.pt`  
Bits: 9,992,404,992  
Byte-boundary states: 262,144

| Bank | Eff. rank / 16 | Spectral entropy | Activity var | Mean gate | Half-life (bits) | ACF 1B | ACF 8B | ACF 32B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | 6.124 | 0.654 | 0.1033 | 0.13902 | 4.6 | 0.414 | 0.012 | 0.015 |
| abstract_u | 5.584 | 0.620 | 0.0436 | 0.06437 | 10.4 | 0.808 | 0.136 | 0.059 |
| abstract_v | 5.602 | 0.621 | 0.0248 | 0.07304 | 9.1 | 0.855 | 0.233 | 0.153 |
| deep_p | 2.640 | 0.350 | 0.0197 | 0.03795 | 17.9 | 0.879 | 0.190 | 0.143 |
| deep_r | 3.088 | 0.407 | 0.0056 | 0.01650 | 41.7 | 0.976 | 0.519 | 0.290 |

## Causal readout ablation

| Ablation | bits/bit | Δ vs baseline |
| --- | ---: | ---: |
| baseline | 0.4167 | — |
| memory | 0.5625 | +0.1458 |
| abstract_u | 0.4432 | +0.0265 |
| abstract_v | 0.4203 | +0.0036 |
| deep_p | 0.4207 | +0.0039 |
| deep_r | 0.4185 | +0.0018 |
| all_banks | 0.4797 | +0.0629 |

## Cross-bank CKA

| | memory | abstract_u | abstract_v | deep_p | deep_r |
| --- | ---: | ---: | ---: | ---: | ---: |
| memory | 1.000 | 0.606 | 0.355 | 0.213 | 0.055 |
| abstract_u | 0.606 | 1.000 | 0.619 | 0.406 | 0.232 |
| abstract_v | 0.355 | 0.619 | 1.000 | 0.766 | 0.271 |
| deep_p | 0.213 | 0.406 | 0.766 | 1.000 | 0.426 |
| deep_r | 0.055 | 0.232 | 0.271 | 0.426 | 1.000 |
