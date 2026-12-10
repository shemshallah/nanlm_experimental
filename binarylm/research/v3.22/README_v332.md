# v3.32 — Conditional innovation and calibration
v3.30 signed audit: 50M 0.360753 vs arithmetic 0.362289; 128M 0.359407
vs arithmetic 0.364781. Both regress on clean development. Mean inverse
temperature 0.5067/0.5116, close to the imposed lower bound. This suggests
a calibration confound, not proof that signed pathways cause all gains.
No general promotion. v3.31 feedback still under test.

This experiment uses a 48-output router. In conditional mode, each of
eight internal binary-tree depths has five signed depth-innovation
coefficients and one inverse temperature. All possible prefix branches
are computed from the six bank forecasts before the subsequent group
is seen. For each prefix, normalize the signed conditional log-law
composition, then recursively multiply conditional probabilities to
reconstruct the full 256-outcome law. The existing phase lattice can
therefore consume a consistent joint law without modification or oracle
alignment. No true byte-boundary supervision. This is not independent
per-prefix trainable parameters: all prefixes at one depth share the
same context-conditioned coefficients.

Controls: calibrated arithmetic pool (six adaptive weights plus separate
temperature), and global signed innovation (v3.30 rule). Temperature-only
effect is tested relative to a learned arithmetic pool, not an exact
causal isolation of all optimization differences. Conditional mode has
48 active router outputs while controls use 7 or 6; all have identical
registered parameter counts 50,259,885 and 128,059,101. Not matched
active capacity or FLOPs. Range and initialization unchanged from v3.30.
No extra persistent state. Log per-depth temperatures, signed coefficient
summaries, clean neutral and final-bank lesions. Additional Brier and
10-bin ECE computed per audit segment; means are segment means, not a
pooled calibration estimate. Full-size causal/split/normalization and
router gradient checks. 1,048,576 training bits per arm, 4096 updates,
131,072 ordinary evaluation bits, seed 32301. Different training excerpt
than earlier runs due to larger exposure. Same legacy corpus files,
not independent corpus verification. 330-minute timeout, CPU only.
No micro-model trials, checkpoints or GPU results. No measured v3.32
results at publication.
