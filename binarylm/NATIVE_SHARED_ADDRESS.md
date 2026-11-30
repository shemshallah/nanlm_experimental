# Native shared-address screen

This is the first native test of the v1.11/v1.12 shared-geometry hypothesis.
All runs use the real five-bank model, the 38k inherited checkpoint, the
uniform-gap 0–8 corpus, 1B training bits, and 1,024 held-out 8-bit motifs.
Unless stated otherwise, the shared head is an additive residual with
`gain = 0.01`, 8-dimensional keys, orthogonal projection, and no position term.

## Arms and gap behaviour

Full-motif advantage / induction (bits 1–7) / source attention same − different.

| Arm | Gap 4 full / ind / src | Gap 9 full / ind / src | Gap 12 full / ind / src |
| --- | --- | --- | --- |
| Shared `h` only | 0.023 / 0.031 / 0.081 | 0.021 / 0.025 / 0.071 | 0.014 / 0.018 / 0.066 |
| Shared window 12 | **0.047 / 0.056 / 0.236** | **0.037 / 0.044 / 0.216** | **0.030 / 0.037 / 0.201** |
| `h` + window concat | 0.029 / 0.036 / 0.114 | 0.027 / 0.031 / 0.104 | 0.019 / 0.023 / 0.100 |
| `h` + window + banks concat | 0.002 / 0.007 / 0.046 | 0.008 / 0.008 / 0.036 | 0.001 / 0.001 / 0.033 |
| Banks only, per-bank norm | 0.025 / 0.026 / 0.007 | 0.014 / 0.015 / 0.004 | 0.003 / 0.007 / 0.003 |
| Window 12 + innovation concat | 0.022 / 0.028 / 0.124 | 0.023 / 0.027 / 0.116 | 0.011 / 0.018 / 0.106 |
| Scale-space 1,2,4,8,12, router | 0.026 / 0.035 / 0.199 | 0.032 / 0.037 / 0.188 | 0.024 / 0.030 / 0.177 |
| Scale-space, max combine | 0.020 / 0.022 / 0.017 | 0.014 / 0.014 / 0.015 | 0.007 / 0.007 / 0.015 |
| v1.10 hybrid + window 12 (dual) | **0.088 / 0.094 / 0.196** | 0.011 / 0.018 / 0.180 | 0.007 / 0.015 / 0.167 |
| `h` + window, protected view gate | 0.046 / 0.053 / 0.224 | 0.036 / 0.042 / 0.205 | 0.029 / 0.035 / 0.192 |
| `h` + window + banks, protected + per-bank | 0.044 / 0.050 / 0.202 | 0.034 / 0.038 / 0.185 | 0.027 / 0.031 / 0.173 |
| Dual + confidence router | 0.094 / 0.098 / 0.222 | 0.013 / 0.016 / 0.204 | 0.012 / 0.018 / 0.189 |
| Window + bank differences, protected | 0.046 / 0.054 / 0.224 | 0.036 / 0.042 / 0.206 | 0.028 / 0.034 / 0.192 |
| Dual + offset corruption + router | **0.071 / 0.074 / 0.265** | **0.037 / 0.041 / 0.242** | **0.030 / 0.035 / 0.223** |

## Findings

1. **The canonical window transfers.** The 12-bit shared window is the only
   arm with strong, content-specific source attention (same − different
   0.20–0.24) and it does **not** cliff at gap 9. The effect decays smoothly
   through gap 16. This confirms the lab result natively.

2. **The effect is weaker at gap 4 than v1.10.** The window-only shared head
   gets full +0.047 at gap 4, versus +0.231 for the v1.10 hybrid on the fixed
   gap corpus. The shared head buys gap invariance by giving up short-range
   strength.

3. **Banks cannot be the sole address.** Per-bank normalized banks show
   near-uniform source attention (same − different 0.003–0.007) and only a
   weak behavioural effect. They carry context, not exact configurations.

4. **Naive concatenation is harmful.** Adding `h` to the window roughly halves
   source attention (0.236 → 0.114); adding raw banks collapses it (0.046).
   The higher-dimensional/noisier view dominates the projection. Per-bank
   normalization alone does not fix this.

5. **Innovation concat dilutes the window.** The counterfactual innovation is
   implemented exactly (verified against `nn.GRUCell`), but concatenating it
   with the window reduces source attention from 0.236 to 0.124.

6. **Scale-space needs a match-aware selector.** A uniform router is slightly
   worse than fixed 12; a max over scale scores is much worse (source 0.017),
   because short scales match everywhere. The selector must prefer long,
   specific matches or use a reliability prior.

7. **Protected view gates preserve the window.** Initializing the `h` gate
   near zero and the window gate near one reproduces the window-only source
   attention (0.224 at gap 4) and behaviour. Adding banks under the same
   protection changes nothing. The extra views are simply not useful yet; at
   least they no longer destroy the window.

8. **Bank density matrices are nearly rank-one on the retrieval task.** Across these retrieval
   models, the five 16-dimensional banks have effective rank 1.01–1.59 and
   purity 0.72–0.997. The banks have collapsed to a one-dimensional manifold.
   This explains why banks-only addressing is near-uniform: there is almost no
   content information in the bank state space. The deepest bank is the only
   one consistently above rank 1.2, and even it is far from 16. On random
   binary input the same banks have rank 3.1–5.5, so the collapse is
   task-conditioned, not a fixed capacity limit. The bank **weight** matrices
   remain full-rank (effective rank 10–14 of 16); the collapse is in the
   activity dynamics, not the weights. Cross-bank differences restore rank:
   the concatenated `m_i − m_{i−1}` view has effective rank 7.16. But adding
   that higher-rank view to the protected window changes nothing: gap-4 full
   0.046, gap-9 full 0.036, source attention 0.22–0.26, identical to the
   window-only arm. Rank is necessary but not sufficient; the higher-rank
   directions are not predictive for this task.

9. **Scaffold withdrawal is not automatic.** Training `h` + window with 50%
   window dropout did not transfer the window capability into `h`. With the
   window present, gap-4 induction was 0.028; with the window gate zeroed,
   0.026; the `h`-only baseline was 0.031. The scaffold-removed model is
   actually below the `h`-only baseline, so the independence index is not
   positive. Dropout alone does not produce absorption.

10. **The dual head shows decoding interference.** The v1.10 hybrid plus the
   shared window is the best gap-4 arm (+0.088 full), but at gap 9 it collapses
   to +0.011 **despite source attention of 0.180**. The shared head still finds
   the source; the positional head's out-of-distribution logit cancels it.
   This is a decoding/calibration failure, not an address failure.

11. **Post-hoc source agreement is not enough.** The copy head attends to the
   shared head's source slot with mass 0.122 at gap 4, 0.134 at gap 8, but only
   0.058 at gap 9. A hard gate that suppresses copy when this mass is low
   recovers the shared-only gap-9 level (0.020 vs 0.017) but loses 17–25% of
   the short-range gain (gap 4: 0.074 vs 0.089; gap 8: 0.060 vs 0.080). A hand
   gate trades one regime for the other; the arbitration must be learned with
   positional-uncertainty examples.

12. **The confidence router is not enough.** Gating the positional logit by the
   shared head's attention confidence improves gap 4 (+0.094) and gap 8
   (+0.081), but gap 9 remains at +0.013 even though source attention is 0.204.
   The router cannot distinguish the useful gap-4 positional logit from the
   harmful gap-9 one, because the shared head is confident in both. This is a
   confident mistake; the next gate needs positional uncertainty, not attention
   confidence.

## Calibration and abstention

Target-position BPB / accuracy / mean confidence / fraction > 0.75 confidence:

| Arm | Gap 4 | Gap 9 | Gap 12 |
| --- | --- | --- | --- |
| Dual | 0.632 / 0.651 / 0.586 / 0.025 | 0.700 / 0.505 / 0.573 / 0.007 | 0.700 / 0.512 / 0.577 / 0.005 |
| Dual + confidence router | 0.629 / 0.652 / 0.587 / 0.029 | 0.700 / 0.505 / 0.570 / 0.010 | 0.693 / 0.527 / 0.570 / 0.007 |
| Dual + offset corruption + router | 0.659 / 0.593 / 0.605 / 0.047 | 0.694 / 0.526 / 0.606 / 0.021 | 0.693 / 0.523 / 0.608 / 0.016 |

Offset corruption is the first native intervention that repairs the gap-9
arbitration collapse: full advantage rises from 0.011 (dual) to 0.037, matching
the shared-only arm, while gap-4 full remains 0.071 and gap-12 full remains
0.030. It dominates shared-only at short range and matches it at gap 9. This
confirms the standalone offset-corruption result natively.

The native dual and router are **cautious rather than calibrated**. Only 1–3%
of target predictions exceed 75% confidence; mean confidence is 0.57–0.59 even
when accuracy is 0.65. At gap 9 accuracy is chance (0.505) and BPB is 0.700,
slightly worse than the 0.693 random baseline. Offset corruption raises confidence slightly (0.605 at gap 4, 0.606 at gap 9)
and the high-confidence fraction from 1% to 2–5%, but gap-9 BPB remains 0.694
and accuracy 0.526. The model has a relative same-versus-different edge, not
absolute predictive strength. This is the same failure mode as the standalone
v1.14 router: arbitration improves, calibration does not.

## Consequence

The next native architecture should not sum the heads or concatenate views.
It should:

- protect the canonical window as the primary address,
- add `h`, banks, and innovation as **separately normalized, reliability-gated
  components**,
- route between the positional and shared logits using match confidence,
- and only then add a persistent delta operator for beyond-buffer memory.

The confidence router and protected view gates are implemented. The first
scaffold-withdrawal run shows that absorption needs more than dropout: the
window is still a crutch, and removing it does not leave a capability behind.
The next absorption attempt needs a shared readout or a staged fade, not a
single dropout schedule.

The confidence router improved short-range performance but did not fix gap 9.
The next arbitration signal must estimate **positional** uncertainty: the
learned offset is out of distribution even when the content address is
confident. Candidate signals are the distance from trained offsets, the
variance of an offset ensemble, or an explicit gap/onset estimator trained on
the same stream.
