# v3.55 — hierarchical predictive specialization

All four v3.54 jobs passed. 50/128M v3.40 dev BPB 2.145480/2.146143
versus native 2.650156/2.627890. Matched WikiText 2.836873/2.833755
versus old 2.816013/2.833717, no material external gain from continued
trunk training. Evidence-protected follow-up improves all four
lineages 7.16..8.17%, original-vs-protected observed prediction parity
<=1.91e-6 log units, unchanged outer evidence hashes. Promote v3.54
CPU architecture. Free generation still inconsistent; no GPU promotion.
All four checkpoints preserved in run 48895310917, expire Jan10 2027.

v3.55: two complete depth16 context trees, 131071 nodes per tree,
four float64 stats/node (~4.19MB/tree/lane), no new trainable weights.
Each node tracks KT counts, bounded log likelihood ratio of KT vs
consolidated neural/experiential parent, and stop/descend ratio.
Compute node law bottom-up from deepest valid prefix, emit root
probability, then update every visited node on genuine observation.
Two representation arms: exact raw history, relative history using
x[t] XOR x[t-8]; convert relative forecast back to raw coordinates.
Lag 8 is engineered, not learned or byte-aligned segmentation.
All contexts strictly previous bits, causal parent law. Relative
tree can share transition statistics across distinct raw histories.
Clipping log odds prevents irreversible lock-in; CTW-inspired,
not exact classical CTW or proof of learned semantic abstraction.
Fixed equal mixture and online fixed-share selection over parent,
raw and relative predictors; isolate additional capacity and
representation effects. Query clocks and tail advance on generated
bits, learned counts, ratios and switching weights freeze. Genuine
resumption may condition true outcomes on generated query history.
Native trunk still processes hypothetical inputs as in v3.54.

Actual four full-sized models (two scales, two checkpoint lineages)
on identical 524288-bit validation panels, mixed 16k/16k/16k branch,
four prompt temperature1 generation samples per mode, no filters.
Strict parent hashes, parity, prefix/chunk and evidence fingerprints.
Operator synthetic repeated motif, split/causal and freeze tests.
CPU reference only; extra dynamic state copies; no CUDA timing.
Repeated validation, no held-out test usage. No GPU changes.
