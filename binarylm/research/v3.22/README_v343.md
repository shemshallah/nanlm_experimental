# v3.43 — Persistent semantic predictive assimilation
GPU quota unavailable. Prioritize memory lifetime and adaptation over
additional dense parameters or repeated fresh-weight training. v3.42
cached and recompute paths exact on both full-size CPU models for
warm output, state, gradient and 24-update losses. Cached CPU speedups
1.0245x/1.0007x (50/128); recompute .9534x/.8907x. No GPU proof.
Keep cached as optional or use it for this frozen trunk; reference
remains available. v3.40 still training at publication.

Hypothesis: current episodic retrieval's 1024-bit history loses useful
rare transitions; learned dense associative matrices superpose events.
Add persistent exact-tagged sufficient-statistic memory using the
native bit forecast and phase representation. Do not remove any
promoted mechanism. Six context scales 4/8/12/16/24/32 raw bits;
4096 slots per scale, exact tags, collision eviction (no mixing across
tags). Short keys injective; longer contexts bounded and evictable.
Each slot stores count, ones, sum of predicted probability, sum of
Bernoulli variance, and four semantic moments for each statistic.
The normalized four-dimensional learned coordinates use the inherited
detached phase key and native log odds. Kernel 1+lambda*q_t dot q_j
is nonnegative, yields exact compressed statistics for a fixed address
geometry; older coordinates become stale as projection weights change.
Two matched variants: neural-prior posterior p=(ones+8*p0)/(N+8);
residual logit adjustment (ones-expected)/(Fisher+2). Six-head
learned router, bounded innovations, shared zero-initialized signed
gain. The residual is of the frozen native law, not corrected law.
Prior observations only, no self-target leakage. Acquisition is
persistent within a continuous stream, not across independent streams.
Explicit raw contexts and engineered hash memory, not spontaneous
symbol formation. New state per lane 6*4096*20 FP32 plus tags
(~2.16 MB), plus existing memory. Dense table copies and chunk-local
pairwise masks add cost; no efficiency claim until measurement.

Train only the new interface (not a tiny-model training trial):
actual frozen v3.39 50M/128M trunks, verify original weight fingerprint
before and after. 4 full-size jobs, 524288 new bits each, 2048 steps,
one paired training stream outside v3.38-v3.40 reserved spans.
No optimizer or weight changes in the trunk; parent checkpoint and
original Adam remain reusable. Trainable interface: 50*24 + 6 + 6*(50+12) + 6 + 1 = 1585 parameters. Zero-gain initial parity,
active post-training and warm prefix/split tests, adversarial collision
unit check, gradients for gain then semantic projection and router.
Evaluate same frozen base and corrected law in the same forward pass,
clean/noisy legacy dev and new checksum-pinned WikiText validation.
No WikiText test reuse. Two dev lesions: raw-only semantic removal
and memory reset every 1024 bits with trunk state preserved. The reset
also resets startup validity; it tests persistence with a small
boundary confound, not pure horizon matching. Report per-quartile
loss, support, routing. No independent corpus test claim; external
validation split used for model selection. Only interface delta saved,
not new trunk weights. Requires v3.39 parent artifact; preserve it
before expiry. No new measured v3.43 results yet, no GPU requirement.
