# v3.49 — Symbiotic experiential operators

v3.47/v3.48 50M completed: clean dev / WikiText validation BPB
native 2.870082 / 3.979138; adaptive 2.594227 / 3.499010;
contextual Newton 2.482007 / 3.242671; long trajectory 2.423435 /
3.058738. Long trajectory beats short in all four panels. All-eight
teacher-forced clean WikiText correctness .494629 vs native .314758.
Long horizon capped by 65536-bit segment; conditional mean source
distance ~10400 bits on clean WikiText. Both mechanisms retained as
development candidates; 128M results still pending at publication.
Joint denominator not superior to independent contextual Newton on
50M; use independent as control. Trajectory generation mixed (one of
two samples valid UTF8, repeated prompt-derived fragment); no claim
of improved autonomous generation.

v3.49 compares native, all six v3.45 laws, matched contextual Newton,
matched long trajectory, equal arithmetic parallel mixture, and three
new compositions. Newton then trajectory: trajectory reliability
updated against corrected forecast. Trajectory then Newton: local
online adaptation of the actual trajectory law with features from
adaptive, native and contextual Newton predictors. Joint experiential:
arithmetic mix of trajectory and Newton, corrected by shared-denominator
contextual learning of adaptive/Newton/trajectory deviations. All use
strict-prefix observations; each arm has distinct online state. No
gradient training. 12 laws, one frozen trained trunk, both previously
trained persistent interfaces. Fixed feature/mixture choices and
context scales, no semantic understanding claim. Sequential
composition not necessarily additive; report interaction in BPB
(L_joint-L_newton-L_trajectory+L_adaptive); negative means gain exceeds
sum of isolated gains on same loss scale, not proof of causal synergy
across unrelated tasks. Parallel mixture is a non-learning control.
Same long dev and WikiText validation panels for paired comparisons,
no test split. Prior selection on these panels means not independent
confirmation. 524288 bits per model. Arithmetic checks on both
operators, cold and warm model prefix/chunk checks, standalone memory
parity and immutable parameter fingerprints. Six modes x four fixed
prompts, 32-byte temperature1 samples, no decoding constraints.
Generation is a diagnostic, not an established language benchmark.
Higher state and CPU cost, no CUDA implementation or speedup claim.
No change to user's GPU lineage. Only promote after results.
