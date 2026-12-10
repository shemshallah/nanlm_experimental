# v3.33 — Symbiotic prediction factorial
Integrate v3.31 causal interbank error with v3.30 signed global composition.
v3.31 50M integrated audit 0.356337 versus adaptive 0.363381 and sensory
0.359007; 128M results still incomplete when this was written. v3.30 signed
improves audit at both scales but regresses on clean development. No
universal promotion; v3.32 conditional depth and calibration remain separate.

A single model class with four modes forms a 2x2 factorial:
adaptive = arithmetic/no error; error = arithmetic/error;
signed = signed/no error; joint = signed/error.
Same initialization, registered parameter count (50,215,706 or 128,014,922),
training excerpt, optimizer and exposure within each scale. Earlier bank
laws are reused for the next bank's causal prediction error and final
composition. Gradients flow through the earlier laws inside the chunk,
previous laws detached between chunks. No extra external predictor; shared
decoder, existing resonance memories and phase lattice remain active.
Error uses the exact v3.31 expected-minus-observed convention of observed
minus expectation and gain .5*sigmoid (initial .25).
Signed gates and temperature reproduce v3.30; no conditional tree changes.

For losses A,E,S,J, interaction contrast I=J-E-S+A; negative I indicates
super-additive loss reduction, not proof of statistical significance.
Require J to beat both individual arms on held-out panels before considering
integration beneficial. Record feedback-only lesion with output rule
unchanged, neutral signed coefficient lesion with feedback unchanged,
both-off lesion for joint, and original final-bank lesion. Neutral signed
output is first/last geometric interpolation, NOT arithmetic control.
All lesions are inference interventions; factorial training arms test
training effects. Full-scale causal, split, normalization, router and
active feedback gradients asserted. Log actual feedback RMS, gains,
signed negative fractions and mean inverse temperature.

New seed 33301, 524,288 training bits/arm, 2048 updates, 131,072 ordinary
eval bits, 65,536 per clean lesion. Eight jobs, 4,194,304 total scheduled
training bits. Same legacy files, not independent corpus verification.
Parameter matched but extra compute in feedback arms; no GPU performance,
no checkpoints, no micro-models. No results at publication. Calibration
confound is being tested separately by v3.32; this factorial does not
isolate the temperature component of signed prediction.
