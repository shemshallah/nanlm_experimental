# SSCF Multi-Scale Predictive Expert

This is the sole replacement experiment after closing PR #13.

## Hypothesis

The incumbent's bounded bit-level router has little remaining headroom for
post-hoc residual corrections. This candidate instead learns a new predictive
representation directly from the frozen trunk's 608-dimensional hidden stream.

The adapter preserves the incumbent wiki expert as its anchor and learns only the additional byte-logit contribution. It has three causal depthwise temporal scales (dilations 1, 2, 4),
feature-conditioned gates, learned scale fusion, a recurrent integrator, and a
256-way next-byte head. It is trained with next-byte cross-entropy on
Wiki-train only. The frozen 50M trunk and canonical SSCF checkpoint are not
modified.

## Train

\`\`\`bash
python binarylm/train_sscf_multiscale.py \\
  --checkpoint binarylm/sscf_unified.pt \\
  --base-ckpt /path/bytectx50m_v3c.pt \\
  --wiki-train /path/wiki.train.raw \\
  --out /path/sscf_multiscale.pt \\
  --steps 10000
\`\`\`

The last 2MB of Wiki-train are reserved for train-domain checkpoint selection. The trainer saves both the latest resumable state and the best selected weights. No
Wiki-valid or Dev files are opened during training. Resume with \`--resume\`.

## Four-panel evaluation

\`\`\`bash
python binarylm/eval_sscf_multiscale.py \\
  --checkpoint binarylm/sscf_unified.pt \\
  --base-ckpt /path/bytectx50m_v3c.pt \\
  --expert-ckpt /path/sscf_multiscale.pt \\
  --m2-data /path/m2_data.npz \\
  --wiki-train /path/wiki.train.raw \\
  --wiki-valid /path/wiki.valid.raw \\
  --dev-file /path/dev.txt \\
  --out /path/sscf_multiscale_results.json
\`\`\`

The evaluator compares the unchanged incumbent and the candidate using the
same cached features, labels, frozen trunk, and four panels. It also reports
the byte-expert-only scores so a weak router result can be distinguished from
a weak learned representation. No promotion is allowed without all-panel
non-regression, Wiki-clean below 1.10 BPB, repeated windows/seeds, and
generation-quality checks.
