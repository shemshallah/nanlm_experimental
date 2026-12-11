# v3.53 — consolidated protected experience

v3.49 trajectory then Newton promoted for CPU development, both scales:
WikiText clean 2.816013/2.833717 BPB vs native 3.979138/4.036411;
wins all four panels, superadditive only on legacy dev. v3.51
protected trajectory preserves all-observed loss and prevents source
contamination; mixed follow-up 3.007784/3.082717 vs unprotected
3.039879/3.113904. v3.52 hierarchy 172289 params negligible gain
over local control; no promotion. Generation still unreliable.

ConsolidatedField shares a single native trunk and identical
original trained residual/posterior projections. Compare original
v3.49 ordered composition to protected counterpart. During genuine
observations all four protected output laws must match original
within rounding (max log-law difference <5e-4). During generated
blocks, persistent semantic table writes stop, arbitration
likelihood history freezes, Newton coefficients/curvature freeze,
trajectory source/credit storage freezes. Query tails, clock and
native trunk advance. On genuine resumption, persistent table
writes require contiguous genuine suffix, preventing synthetic
prefixes becoming indexed evidence. Newton may condition genuine
outcomes on generated query history; recurrent native/episodic
states still acquire generated observations, so not whole-model
epistemic isolation. Snapshot hash verifies all protected outer
evidence is unchanged over identical hypothetical branches and
unconstrained generation. No byte/character constraint.

Four actual full-size jobs: 50M/128M on original v3.39 and newer
v3.40 (4.19M trained bits). Strict trunk fingerprints and original
v3.43 delta provenance; v3.40 transfer intentionally applies
old frozen interface weights to changed representation, not trained
or established compatible. Same long validation panels, 524288
scored bits/model, same 16k/16k/16k mixed branch and four prompts.
Original-vs-protected comparators share trunk. No extra training,
no fresh test split, no GPU changes. Cost higher due to concurrent
state copies. Checkpoint artifacts copied into 30-day retention
within workflow, not claimed preserved until upload succeeds.
