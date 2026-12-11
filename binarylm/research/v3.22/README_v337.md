# v3.37 — Native causal episodic induction
v3.35 completed: native categorical memory neural audit .600758/.632570
at 50M/128M, lesions .634446/.655406. Retain it as a developmental
candidate despite 128M integrated regression. v3.36 50M native objective
control .563127 neural audit vs mixed .571250. Native bit memory
.555993; lesion .557249, small direct contribution. Context-only audit
.350921, integrated .279481. 128M v3.36 pending. v3.34 variable rates
not promoted. v3.32 complete; calibrated 128M audit .278014 beats
global .282320 and conditional .282801 on that matched million-bit run.
Avoid universal promotion.

Both v3.37 arms retain aligned feedback, global signed composition and
native categorical residual memory (v3.35). Train without external
statistical context or fusion. Add six causal episodic kernels over
the last 1024 bits, raw contexts 4/8/12/16/32/64 bits, learned 16-dim
phase key projection per head, trainable Hamming penalty and semantic
similarity weight. Use strict-past mask including within chunk and
fixed window across chunk boundaries, validity by context length.
Each episode records its raw prefix, learned key, subsequent observed
bit. No labels of byte boundaries, no external context counts.
Kernel-weighted bit frequencies with symmetric beta prior form six
normalized laws. Learned seven-way probability router mixes these with
the existing native law. Mass-dependent prior suppresses heads with
no matches. Router initialized zero, evidence prior active initially.
Raw-context kernel is explicit engineered nonparametric memory;
"native" means within the same streaming model and no external
statistical predictor in training, not purely neural emergence.
Phase features are inherited detached; stored projected keys are
detached between chunks; updates change address geometry across
optimizer steps. Raw history and detached key state stored explicitly,
extra dynamic memory and computation not matched. Same registered
parameters both modes, use exact formula parent +6318 +
96*(12*rank+2)+12+7*(12*rank+8)+7, rank4: 50,220,918/128,020,134.
Record context-only, native and integrated losses/accuracy; episode,
raw-only (remove learned similarity, retain router), categorical
lesion (with episode disabled), final bank lesion. Lesions not retrained
controls. Verify full-size output/key causality, chunk equivalence,
normalization both before and AFTER training, active retrieval lesion
displacement and first address/router/penalty/categorical gain gradients.
Post-training checks use 128 bits; do not establish all possible contexts.
Seed32301, 1048576 bits per arm, 4096 updates, 131072 ordinary eval bits.
Four jobs only, 50M/128M; no micro-models. Same legacy files, no independent
corpus, checkpoint or GPU proof. No measured v3.37 results at publication.
