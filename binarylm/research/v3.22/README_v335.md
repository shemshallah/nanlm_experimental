# v3.35 — Align forecasts with completed observations
v3.33 fully completed. 50M joint clean audit .29438263 vs signed .29836912,
error .29889577, adaptive .29843825. 128M signed .29193483 vs joint
.29375200, error .30079225, adaptive .29403459. Scale-specific candidate
selection, no universal promotion. v3.34 and remaining v3.32 control
still running.

IMPORTANT semantic correction: shared_phase299 uses g lanes and J=8/g.
For g=1 a law emitted at group index t forecasts the following eight bits,
whose complete group is observed at t+8. Prior v3.28/v3.31/v3.33/v3.34
score the law at t-1 against group t (adjacent overlapping group). That
is causal but not correctly time-aligned forecast error. Their measured
losses remain valid; their mechanistic interpretation must be qualified.
This implementation carries J prior laws per bank. Adjacent mode retains
the prior rule for a matched control; aligned uses J=8/g. Initially missing
forecasts use uniform laws. Feedback residuals still use tied prototypes.
Existing signed composition, all six resonance banks and phase lattice
retained. v3.34 write-rate controller not incorporated before results.

Native mode adds a direct outcome-space associative operator inside the
categorical output hook. Current completed group one-hot minus the
uncorrected signed forecast issued J groups earlier becomes a residual
target for the earlier carrier address. Four normalized heads use the
existing exact triangular solve with beta=.5; zero padded previous
addresses mark invalid startup writes. Read from the current address
with prefix-inclusive updated memory; mean the four residuals, center
over outcomes, apply bounded tanh and a learned 4*sigmoid gain initially 2,
then normalize the corrected base log law. No external predictor or
alignment oracle. Extra dynamic state: four 263x256 memory matrices
per lane plus J past addresses/laws. Targets use detached uncorrected
forecasts; this is not a guarantee of calibrated residual logits.
All modes register one additional scalar, 50,215,707 or 128,014,923.
Native arm has additional state and compute. Lesion switches off native
memory while retaining aligned feedback and signed composition; feedback
lesion disables both feedback and dependent memory. Report delay, lanes,
feedback surprise, memory RMS and native gain. Full-size causal, split,
normalization, router/feedback and native gain gradients asserted.

Same seed/excerpt/exposure as v3.33 (33301, 524288 bits, 2048 steps),
6 arms, 131072 ordinary evaluation bits per arm, clean lesion panels.
No new independent corpus validation; same legacy files. No checkpoints,
GPU proof or micro-models. No measured v3.35 results at publication.
