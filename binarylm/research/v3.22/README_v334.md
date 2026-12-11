# v3.34 — Prediction-driven associative plasticity
Retain v3.33 joint model as leading development candidate, not universal
default. At 50M all four clean/noisy loss conditions favor joint over
both separate arms, with clean audit interaction -0.00444405. Feedback
lesion after training slightly improves clean audit, consistent with a
developmental effect but not definitive proof. 128M factorial incomplete.
v3.32 50M global signed audit 0.279156 at 1,048,576 bits, better than
calibrated arithmetic on all four integrated panels. Conditional variant
best neural audit at 50M (0.536295). No general promotion.

For bank i+1, the earlier bank's forecast of just-completed group t is
scored against t. Surprise S=-log P_i(x_t|past), detached from gradients.
Rate b=.5+.5 sigmoid((S-ln256)/2) in surprise mode; reverse flips the
argument. Constant .75, fixed 1 controls. Bank 1 unchanged; all five
downstream banks receive the existing feedback and modulated rate.
Exact variable-rate triangular solver (algebra306.solve) retains causal
writes, four existing retention clocks, modal query and state layout.
Only the rate changes, not parameter count, retention, or target.
No new persistent state beyond inherited previous group laws.
The .75 control is midpoint matched, NOT empirical mean-rate matched;
reverse and surprise rates are complementary for the same observed
surprise, but training trajectories differ. Not exact attribution to
rate direction alone. Record actual per-bank rate means and standard
deviations; no extra trainable gates. Lesion resets rates to 1 while
keeping feedback, feedback lesion removes both feedback and its surprise
controller; final-bank lesion removes all depth composition. All are
inference interventions, not retrained controls.
Full-size causal, split, normalization, router/feedback gradients.
50,215,706 and 128,014,922 expected. Seed 32301, 1,048,576 training bits
and 4096 updates per arm; 131072 ordinary evaluation bits. Same excerpt
selection as v3.32. Eight jobs, 8,388,608 scheduled training bits.
CPU only, no micro-model runs, no GPU readiness, same legacy files,
no independent corpus validation or checkpoints. New rate bounds,
midpoint and direction are design choices. No v3.34 results at commit.
