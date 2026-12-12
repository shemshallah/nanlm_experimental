# v3.61 — Multi-memory conditional arbitration
v3.60 50M control/recovery passed: WikiText clean 2.393511/2.395074,
legacy dev 2.387924/2.352374; noise 2.995578/2.995992 WikiText.
Promote selective evidence transfer for CPU development; no claim
of independent test/general language mastery. Additional training
and evidence compared with v3.54 cold. v3.59 50M both passed but
learned geometry regressed clean WikiText; don't promote. 128M pending.
v3.58 128M and v3.60 original trunk pending.

Four full-scale jobs on actual v3.56 50M/128M control/recovery
checkpoints with exact verified weights and inherited interface deltas.
Retain v3.60 two-branch adaptive law as matched control (verify parity).
One shared native trunk, four separately evolving outer evidence
branches: cold, WikiText TRAIN at offset 16000000, WikiText TRAIN at
32000000, legacy TRAIN at 6800000; 262144 bits each acquired prime.
All reset query/native state. Total 786432 prior acquisition bits,
three times v3.60, so capacity/exposure difference explicit. No
validation/test used for prime; training-file checksums enforced.
Compare native, each branch, original two-way selector, five-way
global fixed-share (includes native), and context-conditioned five-way
selector. Context router learns relative likelihood statistics at
4/8 raw-bit suffixes, blends with global prior, clips/decays evidence.
Same five laws in global/context arm isolate router effect. No domain
labels or greedy decode. All external evidence and reliability state
freeze during generated activity, including new conditional selector
scores/counts; query clocks advance. No claim of full neural evidence
isolation. Exact operator split/causal/freeze/normalization tests.
Eight prompts on native, original adaptive, global5, contextual5.
Same four 131072-bit validation panels per lineage as v3.60.
Archive three reusable evidence snapshots with hashes and source
provenance, safe tensor serialization and reload verification.
No additional gradient training, no independent test, no GPU changes.
Extra memory/compute costs; CPU reference; results pending.
