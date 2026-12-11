# v3.47 — Repair and joint curvature

v3.46 run 48871039195 failed at operator compilation on both scales:
Numba matrix multiplication needs SciPy, absent on runners. No model
prediction benchmark completed; this was a dependency failure.
Replace 5x5 contractions with explicit loops, no SciPy dependency.
Retain separate global and contextual Newton arms and add joint Newton.
For active head h, g_h is scaled feature, C_h inverse curvature,
u_h=C_h*g_h, s_h=g_h^T*u_h. Original head denominator 1+F*s_h.
Joint denominator 1+F*sum_h(s_h) shared across active heads.
The joint update matches the diagonal blocks of Sherman-Morrison
on block-diagonal C, then discards cross-head covariance. This is an
approximation, not exact full joint Newton across multiple steps.
Global head unchanged. Prior, clipping, damping, state sizes unchanged
per contextual operator. All three learn from final emitted forecast
errors. No new gradient-trained parameters, no changes to neural trunk.
Comparison retains all six v3.45 laws (nine total). Same long panels
and two prompts as v3.46, matched checkpoint and frozen delta artifacts.
Local standalone compiled-kernel check used an equivalent explicit-loop
implementation: 2 lanes, 257 random feature/bit observations, exact
split and prefix causality and immutable input state for all three
operators. Minimum covariance eigenvalues .0150013/.0149988/.0186185
(global/context/joint), all positive. Independent global precision
accumulation and direct solve reproduced weights/covariance <1e-12.
This is arithmetic validation, not model accuracy or CPU throughput.
check347.py repeats these checks against the actual repository code
before full-size evaluation. Two jobs, 524288 evaluated bits each,
no extra training and no micro neural models. Repeated validation,
not independent test. No GPU modifications. v3.45 128M completed:
adaptive 2.610146 dev clean, 3.568815 Wiki valid clean, native
2.868703/4.036411. Generation remains inconsistent. v3.40 128M pending.
Do not promote joint until evidence. v3.46 workflow updated in place
rather than add duplicate trigger; source history preserved in Git.
