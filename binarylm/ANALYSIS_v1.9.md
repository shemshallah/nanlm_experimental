# Seed-level analysis and correction for v1.9

This note corrects two claims in the v1.9 write-up and separates trial-level
from run-level uncertainty.

## 1. What varied across the six v1.9 runs

All six runs used the same model initialization seed (`--seed 1234`). The
trainer was launched without an explicit `--seed`, so the copy head started
from the same parameters every time. What varied was:

- the global motif set (`--motif-seed`), and
- the generated corpus/noise stream (`--seed` passed to the corpus builder).

Therefore the six runs are **six corpus/motif draws with one initialization**,
not six independent initializations. The v1.9 phrase "different motif sets and
copy-head initializations" is wrong. The correct description is "six
corpus/motif draws."

This matters because the observed spread could come from the motif set, the
noise stream, or their interaction. It cannot be attributed to initialization
without a crossed experiment.

## 2. Trial-level and run-level statistics

Each probe reports a 95% bootstrap interval over 1,024 paired trials. That
interval is conditional on one trained model and one motif set. The relevant
between-run summary is:

| Metric | Gap | Run values | Mean | SD | 95% t interval | Positive runs | Sign test |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| First bit | 4 | 0.104, 0.464, 0.081, 0.025, 0.161, 0.008 | +0.140 | 0.168 | [−0.036, +0.317] | 6/6 | p = 0.016 |
| Full motif | 4 | 0.163, 0.489, 0.063, 0.031, 0.106, 0.062 | +0.152 | 0.171 | [−0.028, +0.332] | 6/6 | p = 0.016 |
| First bit | 8 | 0.012, 0.076, 0.067, −0.025, 0.073, −0.002 | +0.033 | 0.044 | [−0.013, +0.079] | 4/6 | p = 0.344 |
| Full motif | 8 | 0.007, 0.051, 0.019, −0.018, 0.018, 0.007 | +0.014 | 0.022 | [−0.009, +0.038] | 5/6 | p = 0.109 |

The sign test asks only whether the direction is consistent; it ignores
magnitude. The t interval asks about the mean magnitude and is dominated by the
seed-2 outlier. Both are reported.

Leave-one-out:

- Dropping seed 2 (the +0.464 outlier) gives first-bit gap 4 mean +0.076 with
  95% t interval [−0.001, +0.153]; full-motif gap 4 mean +0.085 with interval
  [+0.021, +0.148].
- No other single run changes the qualitative picture.

So the **full-motif gap-4 effect is robust to dropping the outlier**; the
**first-bit gap-4 effect is not**. The first-bit result depends on one run with
an unusually strong copy head.

## 3. Gap-8 labeling

The v1.9 summary said "only seeds 2 and 3 reach gap 8." That statement used the
first-bit advantage confidence interval. It is correct under that definition:

- seed 2 first-bit gap 8: +0.076 [0.006, 0.145]
- seed 3 first-bit gap 8: +0.067 [0.050, 0.084]
- seed 5 first-bit gap 8: +0.073 [−0.009, 0.149] (not significant)

Seed 5 *does* pass the shuffled-prefix comparison at gap 8 (+0.056
[0.028, 0.085]). That is a different metric: it says the correct prefix beats a
shuffled prefix, not that the first bit is retrieved better than a different
motif. The two results must not be conflated.

## 4. Consequence for the next experiment

The next run must cross the two variables that v1.9 confounded:

| Design | Motif set | Corpus stream | Init seed |
| --- | --- | --- | --- |
| A | fixed | fixed | varied (≥4) |
| B | varied (≥4) | fixed | fixed |
| C | fixed | varied (≥4) | fixed |

Only design A measures initialization sensitivity. Designs B and C measure
environment sensitivity. A crossed 3×3 subset is enough to estimate the
variance components without another large compute budget.

Until that experiment is run, v1.9 supports this claim only:

> With one fixed initialization, six corpus/motif draws all produced a positive
> gap-4 full-motif point estimate, and four produced a first-bit interval
> excluding zero. The effect size is heterogeneous, with one large outlier.

It does not support a claim about initialization robustness, universal
generalization, or a stable gap-8 capability.
