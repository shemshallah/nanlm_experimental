# NaNGenesis v3.16 — Hierarchical developmental abstraction

## Status
No promotion. v3.09 resonance_local remains the user-directed experimental baseline and v3.08 filter_uniform_fast the fallback. v3.15 remains available. Exact parent SHA256: c34622f7956e6d6406e4eecc6c3124995f8acb0b727cadd71fda1b4699096db8.

## Implementation
hierarchy316.py implements a two-level probabilistic renewal model, not unrestricted recursion. State is [batch, regime, object, age]. Two regimes share eight object emissions and per-age hazards. At object end, the model either follows a regime-specific object transition or changes regime according to a learned matrix and enters via a regime-specific distribution. The linked variant instead retains the previous object identity at regime changes and applies the target regime's transition law. Reset control forces the regime transition branch at every renewal; a regime can still transition to itself. No supplied object boundaries, regime labels, or dictionary. All paths marginalized, no hard segmentation. Initial state uniform over all states. Registered parameters include inactive entry logits in linked and inactive switch/object-transition logits in reset. Flat controls retain inactive direct emission matrix inherited from v3.15. Parameter matching is approximate; hierarchy and flat16 have 128 states, flat8 has 64 and flat9 has 72. Field integration uses inherited zero-initialized posterior-object projection and latent log-odds mixing, not explicit regime embedding projections. The hierarchy forecast carries regime information indirectly. No actual operator composition or arbitrary recursive hierarchy is implemented. No changes to promoted bank weights or default.

## Controlled environment
Five literal patterns from v3.15, two hidden regimes with 4% switch probability per completed object, 95% regime-dependent forward/reverse cyclic next object rule; otherwise uniform random next identity. Training sampled random 64-bit crops from 12,000 generated objects, batch 16, 8-bit warmup excluded from loss, AdamW lr .03. Evaluation cropped 3 bits, first 128 bits excluded, no weight updates. Seeds matched within comparison; 150 steps for 31501, 180 for 31602/31603. Noise control 120 steps on independent random bits. Boundary F1 threshold .5; random F1 meaningless. No regime recovery metric, no claim of discovered true regimes.

| Run | Registered params | Training bits | Loss (bits/bit) | Boundary F1 |
|---|---:|---:|---:|---:|
| linked_31501 | 356 | 153,600 | 0.316322 | 0.000000 |
| linked_31602 | 356 | 184,320 | 0.225049 | 0.209937 |
| linked_31603 | 356 | 184,320 | 0.285000 | 0.009993 |
| matched_31501 | 369 | 153,600 | 0.212881 | 0.274482 |
| matched_31602 | 369 | 184,320 | 0.280537 | 0.240658 |
| matched_31603 | 369 | 184,320 | 0.202790 | 0.339437 |
| noise_flat16 | 712 | 122,880 | 1.000578 | N/A |
| noise_hier | 356 | 122,880 | 1.000338 | N/A |
| switch_flat16 | 712 | 153,600 | 0.254203 | 0.145714 |
| switch_flat16_31602 | 712 | 184,320 | 0.185592 | 0.326241 |
| switch_flat16_31603 | 712 | 184,320 | 0.181749 | 0.217143 |
| switch_flat8 | 328 | 153,600 | 0.251058 | 0.002843 |
| switch_flat8_31602 | 328 | 184,320 | 0.310961 | 0.239808 |
| switch_flat8_31603 | 328 | 184,320 | 0.292508 | 0.000000 |
| switch_hier | 356 | 153,600 | 0.227387 | 0.001416 |
| switch_hier_31602 | 356 | 184,320 | 0.226394 | 0.212228 |
| switch_hier_31603 | 356 | 184,320 | 0.284723 | 0.009986 |
| switch_reset | 356 | 153,600 | 0.451614 | 0.004412 |

Hierarchical loss improves over flat8 across three seeds, but flat9 (369 parameters) has lower mean loss and flat16 is stronger overall. Linked does not improve mean loss. Reset control greatly regresses on one synthetic seed but nearly matches hierarchy on text. No consistent boundary recovery. Noise near one bit/bit.

## Text experiments
All fresh weights, 64 updates x 2 lanes x 32 bits, same seed per panel; width 64 metadata, width 96 legal evaluation, train metadata for both. Four 512-bit panels per condition. Reused corpora; CPU only; exposure matched, not compute matched. Integrated loss includes context mixer. Neural loss includes object forecast where enabled. Full external fusion not retested.

| Run | Params | Clean | Noise | Flip | Neural path clean |
|---|---:|---:|---:|---:|---:|
| legal_base | 451,305 | 0.541071 | 0.561757 | 0.541181 | 0.773391 |
| legal_joint | 451,305 | 0.540350 | 0.561106 | 0.541040 | 0.777965 |
| legal_joint_hier | 451,333 | 0.540728 | 0.561498 | 0.541112 | 0.775569 |
| legal_joint_linked | 451,333 | 0.540721 | 0.561489 | 0.541104 | 0.775563 |
| text_base | 208,905 | 0.854392 | 0.867145 | 0.855179 | 0.870322 |
| text_joint | 208,905 | 0.850124 | 0.862931 | 0.854803 | 0.865478 |
| text_joint_flat16 | 209,289 | 0.848301 | 0.861137 | 0.855184 | 0.863860 |
| text_joint_hier | 208,933 | 0.848302 | 0.861213 | 0.855945 | 0.864164 |
| text_joint_reset | 208,933 | 0.848232 | 0.861142 | 0.855990 | 0.864091 |

Hierarchy effectively tied with flat16 and reset on metadata; flat8 wins legal. No promotion.

## Wide smoke tests
- 50,209,417 parameters, 2 AdamW updates, 16 bits, finite gradients/weights, peak RSS 1331.84 MiB. No held-out evaluation.
- 128,225,425 parameters, 2 AdamW updates, 16 bits, finite gradients/weights, peak RSS 2728.12 MiB. No held-out evaluation.

## Verification and limitations
8 targeted tests passed (4 inherited v3.15 and 4 new): dense references for normal and linked hierarchy, causal/streaming parity and gradients, field integration. Entire historical suite not rerun. 18 synthetic experiments, 3,010,560 sampled bits. 9 text pilots and 2 scaling checks, 36,896 text bits, 580 text optimizer updates. Synthetic task designed by experimenter. Regime count and capacities predetermined. Sequential recurrence, CPU only, no full GPU training or generation. Aligned neural chunks required. One initial command timed out before completing and was rerun. No corpus bytes or weights packaged.

## Reproduction
See README_v315.md for corpus preparation. Run bash reproduce316.sh. All JSON outputs and logs from completed trials included. Parent archive included byte-for-byte.
