# NaNGenesis v1.10 — contextual keys: content-addressed induction, not universal onset

v1.10 replaces the isolated-bit copy key with a **contextual key built from the
GRU state before the observed bit**. It also adds the controls that v1.9
lacked: a post-state key comparator, a no-copy baseline, a per-position
induction metric, and a direct measurement of attention mass at the true source
position.

The result is narrower and more interesting than a generic "memory works"
claim:

- the full-motif and induction effects at gap 4 are **positive across all three
  corpus/motif draws** and across the three key variants;
- the contextual head puts **37–58% of its attention on the exact earlier
  source bit** at gap 4, and the source mass is **content-specific**: the same
  position is not attended when the continuation is different;
- in the fixed-gap model, this content-specific source attention is **absent at gap 8**;
- the first bit is an **onset-inference** problem, not an address-selection
  problem, and remains the weakest part of the mechanism;
- the five-bank recurrent model **already retrieves without the copy head**;
  the copy head roughly doubles the gap-4 effect rather than creating it.

The v1.9 correction is included: all six v1.9 runs shared one initialization
seed, so they measured corpus/motif sensitivity, not initialization
sensitivity. See [`ANALYSIS_v1.9.md`](ANALYSIS_v1.9.md).

---

## 1. Architecture

For each observed bit `x_n ∈ {-1,+1}`, the contextual head stores

```
k_n = W_k z_{n-1}          # state before the observed bit
v_n = x_n
q_t = W_q z_t
score(t,n) = q_t · k_n / sqrt(d) + b_{t-n}
r_t = Σ_n softmax(score) v_n
logit_t = logit_base(t) + s · γ(z_t) · r_t
```

where `z` is the 48-dimensional GRU state, `d = 16`, `b` is a learned
relative-position bias, `γ` is a sigmoid gate, and `s` is a learned scale.

Three variants were trained:

| Variant | Key | Position term |
| --- | --- | --- |
| post-state | `W_k z_n` (includes `x_n`) | scalar `b_{t-n}` |
| pre-state | `W_k z_{n-1}` (excludes `x_n`) | scalar `b_{t-n}` |
| hybrid | `W_k z_{n-1}` | vector `p_{t-n}` inside the dot product |

The compact model has 13,091 parameters with the old positional head,
12,899 with the scalar contextual head, and 13,923 with the hybrid. The base
GRU and five banks are unchanged. The objective remains next-bit prediction.

## 2. Behavioral results at gap 4

Each row is three runs with different corpus/motif draws but the same
initialization seed (`1234`), except the old positional row, which has six.
The probe uses 1,024 paired trials and only the 192 held-out 8-bit motifs.

| Arm | First bit | Full motif | Induction (bits 1–7) |
| --- | ---: | ---: | ---: |
| Old positional (6 runs) | +0.132 ± 0.166 | +0.153 ± 0.176 | +0.156 ± 0.179 |
| Post-state scalar (3) | +0.062 ± 0.043 | +0.172 ± 0.031 | +0.187 ± 0.030 |
| Pre-state scalar (3) | +0.061 ± 0.031 | **+0.191 ± 0.019** | **+0.210 ± 0.026** |
| Hybrid vector (3) | +0.066 ± 0.043 | **+0.231 ± 0.052** | **+0.255 ± 0.054** |

Values are mean ± standard deviation across runs. The corresponding 95%
t intervals for the hybrid are first `[−0.041, +0.173]`, full
`[+0.102, +0.361]`, induction `[+0.121, +0.389]`. With three runs the
first-bit mean is not distinguishable from zero even though each run's
trial-level interval excludes zero. The full and induction effects are
distinguishable from zero at the run level.

The old positional head has the largest first-bit average because one run
produced +0.446; its median first-bit advantage is +0.092. The contextual
heads are less extreme and more consistent, and they add the induction metric
that the old head was never tested on.

The old positional head also shows a gap-4 induction effect (+0.156 ± 0.179)
and passes the shuffled-prefix control in five of six runs. Content sensitivity
at the single trained offset is therefore **not unique to contextual keys**.
The old key's limitation is expected to appear when the offset varies or when
several associations compete, not on the fixed gap-4 task. The contextual
heads are more consistent across corpus/motif draws and make the source
attention directly measurable; they do not create short-gap copying from
nothing.

## 3. Attention reaches the source—at gap 4

The diagnostic plants `[motif][noise g][motif]` and reads the copy attention at
the target steps. At step `t = m + g + k`, the source bit `x_k` is at window
index `64 − m − g`. The table reports mean attention mass at that index over
512 trials and all eight positions. Uniform attention is `1/64 = 0.0156`.

| Arm | Gap | Same | Different | Same − different |
| --- | ---: | ---: | ---: | ---: |
| Post-state | 4 | 0.253 | 0.047 | +0.206 |
| Post-state | 4 | 0.300 | 0.068 | +0.232 |
| Post-state | 4 | 0.238 | 0.052 | +0.186 |
| Pre-state | 4 | 0.451 | 0.087 | +0.365 |
| Pre-state | 4 | 0.391 | 0.085 | +0.306 |
| Pre-state | 4 | 0.367 | 0.082 | +0.285 |
| Hybrid | 4 | 0.502 | 0.086 | +0.415 |
| Hybrid | 4 | 0.578 | 0.130 | +0.448 |
| Hybrid | 4 | 0.420 | 0.068 | +0.352 |
| All arms | 8 | 0.001–0.015 | 0.0001–0.002 | +0.001–0.013 |

At gap 4 the correct prefix drives 37–58% of the attention mass onto the exact
source position, 23–37 times the uniform rate. The different-continuation
control has the *same target position* but a different continuation, so a
fixed-offset head would attend equally in both conditions. It does not. The
address selection is therefore content-dependent, not only position-dependent.

In the fixed-gap model, the gap-8 effect disappears: source mass is below or
near the uniform rate, and the small behavioral advantage is not accompanied by
source attention. Gap-8 should not be described as retrieval. The
randomized-gap model does attend at gap 8 because that gap is inside its
training range (section 8).

## 4. The first bit is an onset problem

At the first target position, the input prefix is identical in the same and
different conditions. The model has not yet seen any of the repeated motif, so
there is no prefix to match against the stored key. The first-bit advantage can
only come from inferring that the gap has ended and retrieving the first
motif's first bit by position or by a learned repeat prior.

The source-mass diagnostic confirms this: at `k = 0`, same and different mass
are identical by construction, and the mass at the source is only 0.04–0.09.
For `k ≥ 1`, the query contains the first `k` bits of the repeated motif, the
source key contains the same prefix, and the mass rises to 0.5–0.6.

This is why "first-bit retrieval" and "induction" should not be conflated. The
first bit tests gap-onset timing; induction tests content-addressed retrieval.
A mechanism can pass one and fail the other, and the contextual heads do
exactly that.

## 5. The no-copy baseline

The same corpus and initialization were trained with **no copy head**. The
five-bank GRU model alone was probed at 1,024 held-out trials:

| Gap | First bit | Full motif | Induction |
| ---: | ---: | ---: | ---: |
| 0 | +0.077 | +0.038 | +0.032 |
| 2 | −0.042 | +0.004 | +0.011 |
| 4 | +0.019 | **+0.134** | **+0.150** |
| 8 | −0.009 | −0.006 | −0.006 |

The base model already learns a gap-4 repeat effect of +0.134 full / +0.150
induction (inherited optimizer) or +0.123 / +0.137 (matched fresh optimizer).
The copy head raises this to +0.231 / +0.255—roughly a doubling, not a creation
from zero. The gap-4 effect is therefore a property of the recurrent field plus
training, with the copy head as an additional readout.

The matched fresh-optimizer baseline controls for the fact that the copy runs
reset Adam for their new parameters. It reduces the baseline by about 0.01
bits/bit, so the inherited-optimizer baseline was mildly advantaged; the
qualitative conclusion is unchanged.

## 6. Initialization sweep

Four initialization seeds were trained on the **same corpus and motif set**
(hybrid head). The base weights are inherited and identical; only the new copy
parameters and their optimizer state differ.

| Init seed | First bit | Full | Induction | Source same − diff |
| ---: | ---: | ---: | ---: | ---: |
| 1234 | +0.039 | +0.224 | +0.251 | +0.415 |
| 2345 | +0.097 | +0.206 | +0.222 | +0.379 |
| 3456 | −0.008 | +0.246 | +0.282 | +0.439 |
| 4567 | −0.003 | +0.203 | +0.232 | +0.404 |

Run-level mean ± SD:

- first bit: +0.031 ± 0.048, 95% t `[−0.046, +0.108]`;
- full motif: **+0.220 ± 0.020**, 95% t `[+0.188, +0.251]`;
- induction: **+0.247 ± 0.027**, 95% t `[+0.203, +0.290]`;
- source same − diff: **+0.409 ± 0.026**, 95% t `[+0.369, +0.450]`.

Full retrieval, induction, and source attention are robust to initialization.
The first-bit onset effect is not: two of four initializations are slightly
negative. This is the cleanest evidence that the two metrics are different
mechanisms.

## 7. Location invariance

The first motif was shifted by 16 random prefix bits, keeping the relative
layout and the source index fixed. At gap 4:

| Seed | Prefix | First | Full | Induction | Source same − diff |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | +0.028 | +0.222 | +0.250 | +0.395 |
| 1 | 16 | +0.053 | +0.188 | +0.208 | +0.387 |
| 2 | 0 | +0.107 | +0.291 | +0.317 | +0.445 |
| 2 | 16 | +0.055 | +0.211 | +0.234 | +0.393 |

The source attention is nearly invariant to the 16-bit shift (0.395 → 0.387
and 0.445 → 0.393), and the behavioral effect survives at roughly 70–80% of its
original size. At gaps 0–3 the shifted model still shows content-specific
source mass (0.07–0.13), so this is not an absolute-position lookup.

## 8. Randomized-gap exploratory run

The fixed-gap model could be solving gap 4 with a single learned offset. To test
that, a pre-state scalar head was trained on a **uniform gap distribution 0–8**
(`gap-max 8`, all mass in the short-gap branch). The probe then includes gaps
9, 10, 12, and 16, which were never trained.

| Gap | First bit | Full | Induction | Shuffled induction | Source same − diff |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | +0.079 | +0.055 | +0.052 | +0.046 | +0.163 |
| 8 | +0.049 | +0.057 | +0.058 | +0.063 | +0.185 |
| 9 | +0.034 | +0.004 | +0.000 | −0.002 | +0.014 |
| 10 | +0.041 | +0.007 | +0.002 | −0.000 | — |
| 12 | +0.023 | +0.013 | +0.011 | +0.007 | +0.029 |
| 16 | +0.015 | +0.020 | +0.021 | +0.020 | — |

The trained-range effect is now roughly flat (+0.05 to +0.07 full) instead of
peaking at gap 4, and source attention is present at gaps 4 and 8 (0.163 and
0.185 same − diff). But it **collapses at gap 9**: source mass falls to 0.014
and the induction effect to zero. Gaps 12 and 16 show a small behavioral
advantage without substantial source attention, so they are not evidence of
content retrieval.

The first-bit prior behaves differently: it is positive at every gap and decays
smoothly from +0.108 at gap 0 to +0.015 at gap 16. That is consistent with a
learned timing prior, not with content addressing.

The conclusion is negative and useful: **content keys do not automatically make
retrieval position-invariant.** Training on a range of gaps removes the
single-offset shortcut inside that range but does not extrapolate beyond it.
A progressive range curriculum, or a position-free key with a smooth decay
bias, is required for longer gaps.

## 9. What is established

| Claim | Status |
| --- | --- |
| Global held-out motif control | fixed and used |
| Gap-4 full/induction effect | positive in 3/3 pre, 3/3 hybrid, and 4/4 init runs; run-level CI excludes zero |
| Content-specific source attention at gap 4 | 3/3 post, 3/3 pre, 3/3 hybrid, 4/4 init runs |
| First-bit gap-4 effect | positive in 3/3 corpus draws and 2/4 inits; run-level CI includes zero |
| Gap-8 retrieval | **not established** in the fixed-gap model; trained in the randomized-gap run but not beyond |
| Unseen-gap extrapolation | **not established**; source attention collapses at gap 9 |
| Base model contribution | present and substantial |
| Initialization robustness | full/induction robust; first-bit not |
| Location invariance | gap-4 effect survives a 16-bit absolute shift |
| Competing associations | not yet tested |
| Universal memory mechanism | not claimed |

## 10. What is not established

- The first-bit onset effect is not robust at the run level, and it is not the
  same mechanism as induction.
- Retrieval beyond the trained gap range is not supported by source attention.
- The copy head is not the sole source of the gap-4 effect: the no-copy baseline
  already retrieves, so attribution must be to the recurrent field plus the
  readout, not to attention alone.
- All runs still share the inherited base checkpoint and the 1B-bit budget.
- The probe's `oracle_*` fields are idealized copy references, not a computed
  Bayesian baseline for the sensory generator.

## 11. Next experiments

1. **Progressive gap curriculum.** The uniform 0–8 run did not extrapolate to
   gap 9. Train on nested ranges (0–4, then 0–8, then 0–16) and probe the
   boundary after each stage, so the content mechanism is forced to extend
   gradually instead of jumping to an unseen offset.
2. **Dual head.** Keep the old positional head for onset and add the contextual
   head for induction, summing both logits. The two mechanisms solve different
   subproblems.
3. **Competing associations.** Plant `A→B` and `C→D` at different offsets, then
   present `A` again; the model must select `B`, not the most recent
   continuation.
4. **Collective bank queries.** Build the query from `z_t` plus the five bank
   states, and ablate banks to test whether deep banks contribute to
   addressing.
5. **Selective associative operator.** An 8×8 or 16×16 delta-rule matrix with
   normalized keys, after the attention mechanism is stable across gaps.
6. **Bayesian onset baseline.** Compute the optimal first-bit predictor under
   the known gap distribution and compare the model's onset loss to it.

## 12. Deliverable

v1.10 includes the pre/post/hybrid checkpoints, the randomized-gap checkpoint,
the no-copy baselines, the initialization sweep, the prefix location controls,
all strict and unseen-gap probes, the source-attention diagnostics, the
seed-level statistics script, and the corrected v1.9 analysis.

The primary five-bank lineage remains at **39.99B bits / 63,732 updates**,
**0.7941** bits/bit. No new banks were added.
