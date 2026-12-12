# v3.56 — Native predictive recovery

v3.55 specialization still running at publication; do not promote
unmeasured context trees. v3.54 consolidated outer experiential
system verified, free generation weak. This experiment changes the
training objective of the native trunk, not the GPU lineage or
the frozen outer operators. Uses actual v3.40 50M/128M checkpoints
and inherited Adam moments, identical initialization within scale.

Both arms perform two forwards/backwards per 256-bit block from
the same incoming clean state; first pass full native loss, second
pass native loss only on genuine suffix [128:256). Equal weights.
Control replays clean block. Recovery arm replaces middle [64:128)
with temperature1 bit samples from first-pass causal teacher law.
These are teacher-conditioned proposals, NOT autonomous rollouts;
a deliberate controlled intervention on query history. Genuine
suffix identical, no loss on speculative bits, clean carry alone
advances to next block. Stochastic sampling consumes same RNG
calls in control; identical optimizer update count. No greedy,
tokenizer, character filter or target string. New objective trains
all native weights, no additional parameters.

WikiText raw TRAIN release checksum verified (distinct from VALID);
new 524288-bit span starts at bit 8000000. 2048 updates per arm,
1048576 forward bits per arm, unique genuine training exposure
524288 bits. Four full-sized CPU runs. Native dev and WikiText
clean complete losses; separate suffix-only matched protocol with
model-conditioned perturbations. Changed-prefix counts reported:
perturbation severity is endogenous and can change with training.
Eight fixed 32-byte temperature1 free generation prompts before
and after; validity, printable fraction, repeated grams are
diagnostics not linguistic coherence. Causal/key/split/norm gates
before/after, full weights/Adam/recurrent checkpoint archived.
No test split use. No new results claimed until completion.
Compare recovery to control, not merely before/after new-domain
training. If it fails, don't promote. Prior consolidated interface
transfer requires separate verification after any trunk updates.
