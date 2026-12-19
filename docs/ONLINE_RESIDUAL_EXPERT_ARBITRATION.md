# Online residual expert arbitration

## Purpose

Keep the proven exact width-2 online residual memory untouched and test whether
a mixture of context-specific residual experts can extract additional signal
without sacrificing robustness on noise panels.

## Protocol

Each segment begins with an empty memory and resets all arbitration state.
Every specialist width `w` maintains its own causal residual memory using the
same masked protocol as `binarylm/online_residual_memory`:

- Stored residuals are target minus incumbent probability, never target minus
  the corrected probability.
- The canonical evidence mask `(ex>=12)|(rss>0.05)` gates both memory updates
  and arbitration updates; every bit is still scored.
- A bit at byte `t` only uses earlier observed bits. Context width `0` uses
  only the current byte's observed prefix and bit index, not earlier bytes.
- Width-2 specialist predictions are verified against the original exact
  reference in unit tests.

The prediction is a probability-space mixture over the incumbent and every
specialist:

`p_t = sum_j w_{j,t} p_{j,t}`

The incumbent has an explicit floor in every weight vector
(`w_incumbent >= incumbent_floor`), so bad initialization or a bad early
specialist record cannot eliminate it. Arbitration uses exponential weights
(Hedge) from each expert's actual Bernoulli log loss, updating only on masked
events after the target bit is scored. The per-event log-loss difference
against the incumbent is clipped to `loss_clip` bits for the weight update
only; scoring is uncapped. This prevents a single extreme event from
hijacking the mixture.

The full variant uses specialist widths `(4, 2, 1, 0)`. The required ablation
drops width 0 and uses `(4, 2, 1)`.

## Calibration

Only `train_calib__0..3` are used. The calibration grid spans expert prior
weight vectors (uniform, incumbent-anchored, and width-2-anchored priors),
learning rates, and incumbent floors. `loss_clip=1.0` bit is a fixed robust
update bound. Full and no-width-0 variants are calibrated independently. No
Wiki-valid or Dev panel is used for selection.

## Evaluation gates

Stage A reproduces the original exact reference on all four panels and both
multi-seed controls. Stage B compares full and no-width-0 arbitration against:

- exact width-2 online memory (reference),
- the previously rejected hierarchy `(4,2,1,0)` baseline,
- multi-seed sign-destroyed and mismatched-context controls.

A variant passes only when Stage A passes, it beats both negative controls on
every panel, it beats exact width-2 on both clean panels, and neither noise
panel regresses relative to the incumbent. Weight trajectories, final/mean
weights, standalone expert losses, and width-0 clean/noise influence are
reported in the evaluator JSON. This remains a draft research candidate; no
canonical model weights are modified.
