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
- the contextual head puts **35–58% of its attention on the exact earlier
  source bit** at gap 4, and the source mass is **content-specific**: the same
  position is not attended when the continuation is different;
- this content-specific source attention is **absent at gap 8**;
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
| All arms | 8 | 0.001–0.011 | 0.0001–0.002 | +0.001–0.013 |

At gap 4 the correct prefix drives 35–58% of the attention mass onto the exact
source position, 20–40 times the uniform rate. The different-continuation
control has the *same target position* but a different continuation, so a
fixed-offset head would attend equally in both conditions. It does not. The
address selection is therefore content-dependent, not only position-dependent.

At gap 8 the effect disappears: source mass is below or near the uniform rate,
and the small behavioral advantage is not accompanied by source attention.
Gap-8 should not be described as retrieval.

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
induction. The copy head raises this to +0.231 / +0.255—roughly a doubling, not
a creation from zero. The gap-4 effect is therefore a property of the recurrent
field plus training, with the copy head as an additional readout.

This baseline inherited Adam moments from the 38k checkpoint while the copy
runs reset the optimizer for their new parameters. A matched fresh-optimizer
baseline is included in the release to control for that difference.

## 6. What is established

| Claim | Status |
| --- | --- |
| Global held-out motif control | fixed and used |
| Gap-4 full/induction effect | positive in 3/3 pre, 3/3 hybrid runs; run-level CI excludes zero |
| Content-specific source attention at gap 4 | 3/3 pre and 3/3 hybrid runs |
| First-bit gap-4 effect | positive in every run, but run-level mean not separated from zero with 3 runs |
| Gap-8 retrieval | **not established**; no source attention |
| Base model contribution | present and substantial |
| Initialization robustness | under test (fixed-corpus init sweep) |
| Location invariance | under test (random prefix control) |
| Competing associations | not yet tested |
| Universal memory mechanism | not claimed |

## 7. What is not established

- The first-bit onset effect is not robust at the run level, and it is not the
  same mechanism as induction.
- Gap-8 and longer-gap retrieval is not supported by source attention.
- The no-copy baseline shows that the recurrent field, not only the copy head,
  learns short-gap repetition.
- All runs still share the inherited base checkpoint and the 1B-bit budget.
- The probe's `oracle_*` fields are idealized copy references, not a computed
  Bayesian baseline for the sensory generator.

## 8. Next experiments

1. **Randomized-gap curriculum.** Train on a uniform gap distribution (0–8 or
   0–16) so a single learned offset cannot solve the task, then probe gaps
   excluded from training. This is the clean test of whether content keys
   generalize beyond the trained timing.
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

## 9. Deliverable

v1.10 includes the pre/post/hybrid checkpoints, the no-copy baselines, the
initialization sweep, the prefix location controls, all strict and unseen-gap
probes, the source-attention diagnostics, the seed-level statistics script, and
the corrected v1.9 analysis.

The primary five-bank lineage remains at **39.99B bits / 63,732 updates**,
**0.7941** bits/bit. No new banks were added.
