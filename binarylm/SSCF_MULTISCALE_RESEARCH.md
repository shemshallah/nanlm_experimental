# SSCF Byte-Derived Bit-First Predictive Expert

This is the sole replacement experiment after closing PR #13.

## Corrected hypothesis

The candidate is **bit-first at its prediction and loss interface**, not a
256-way byte classifier. The frozen incumbent remains a byte-context model,
but its 256-way distribution is factorized exactly into eight conditional
Bernoulli probabilities using the observed MSB-first prefix:

\[
P(b_7,\ldots,b_0\mid c)
=\prod_{k=0}^{7}P(b_{7-k}\mid b_7,\ldots,b_{8-k},c).
\]

The learned expert receives the frozen trunk's 608-D byte-context stream.
Three causal temporal scales (dilations 1, 2, 4), context-conditioned scale
arbitration and a recurrent byte-context integrator create a predictive state.
A second autoregressive decoder emits one bit logit at a time, MSB to LSB,
conditioning each bit on the already observed prefix of that byte. Crucially,
it also receives the incumbent conditional-bit prior and its magnitude at each
position. It predicts a per-bit innovation and a learned per-bit trust gate;
the gated innovation is added to the incumbent prior. This lets the predictor
condition its correction on both byte-derived context and the incumbent's own
uncertainty, instead of forcing a downstream router to infer trust from raw
expert logits.

Training uses bitwise Bernoulli likelihood, reported in bits per byte (BPB).
The target byte is used only to teacher-force *earlier* bits when scoring later
bits; no bit is conditioned on itself or a future bit. The frozen 50M trunk and
canonical SSCF checkpoint are not modified.

## Train

\`\`\`bash
python binarylm/train_sscf_multiscale.py \\
  --checkpoint binarylm/sscf_unified.pt \\
  --base-ckpt /path/bytectx50m_v3c.pt \\
  --wiki-train /path/wiki.train.raw \\
  --out /path/sscf_bitfirst.pt \\
  --steps 10000
\`\`\`

The last 2MB of Wiki-train are reserved for fixed-window, train-domain
checkpoint selection; the same windows are evaluated at every step and report
both incumbent and candidate holdout BPB. The canonical calibration span is
excluded from random training windows. Wiki-valid and Dev are never opened by
the trainer.

## Four-panel evaluation

\`\`\`bash
python binarylm/eval_sscf_multiscale.py \\
  --checkpoint binarylm/sscf_unified.pt \\
  --base-ckpt /path/bytectx50m_v3c.pt \\
  --expert-ckpt /path/sscf_bitfirst.pt \\
  --m2-data /path/m2_data.npz \\
  --wiki-train /path/wiki.train.raw \\
  --wiki-valid /path/wiki.valid.raw \\
  --dev-file /path/dev.txt \\
  --out /path/sscf_bitfirst_results.json
\`\`\`

The evaluator scores the candidate directly as a stream of conditional bit
logits, compares it against the unchanged incumbent on all four panels, and
reports per-bit-position BPB for both the bit expert and the routed system.
The prior-conditioned/trust-gated decoder is a new checkpoint format
(`sscf-bitfirst-prior-gated-v2`); v1 checkpoints are intentionally rejected
rather than silently loaded into a different architecture.

Training uses a paired clean/corrupted-prior objective. Every batch receives a clean supervised pass; a configurable minority of sequences also receives a perturbed-prior pass. The perturbed pass is scored against the exact perturbed prior supplied to the decoder (not the original clean prior), and a consistency penalty aligns the final clean and perturbed predictive distributions for the same next-byte event. This prevents the augmentation from degenerating into nuisance-input exposure without teaching prior recovery. The paired objective is implemented as clean BPB loss + 0.25 corrupted BPB loss + 0.05 smooth-L1 predictive consistency + a small residual penalty. Holdout selection remains clean-prior only.

The corruption process perturbs a minority of sequences:
the incumbent conditional logits are randomly temperature-scaled and
Gaussian-perturbed while the true target bits remain unchanged. The model must
learn to use its byte-derived context when the incumbent prior is miscalibrated,
while fixed clean holdout selection and all reported evaluation use the
unmodified incumbent prior. Defaults are 15% of sequences, logit noise 1.5,
and a prior-temperature range of 0.5–1.5. Corrupted priors are clamped to the decoder's supported [-8, 8] range. These are configurable with
`--prior-corruption-prob` and `--prior-corruption-noise`.
For true autoregressive sampling from a 256-way byte prior, use
`BitFirstPredictiveExpert.generate_byte_from_byte_logits`; the older
`generate_byte_from_context` API expects a fixed conditional-prior chain.
Promotion still requires Wiki-clean below 1.10 BPB, no regressions on the
other panels, repeated windows/seeds, and generation-quality checks.
