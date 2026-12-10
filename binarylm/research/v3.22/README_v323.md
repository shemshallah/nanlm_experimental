# v3.23 — Recursive factor transport, full-scale experiment

Parent: v3.22 snapshot ef4f04d587b79f1826f87a871f2d0f3150fd51ca.
No promotion and no measured new results at publication. Existing parent code unchanged.
This version is a native continuation of v3.22, not the earlier independent morphogenesis pilot.

Each existing bank feedforward activation is partitioned into four latent factor groups.
A bounded trainable residual multiplies two nonlinear factors. In cross mode the second
factor comes from the previous bank's already-composed activation at the same completed
group. All six banks participate; the graph is differentiable across banks. Local mode
uses the same operations without cross-bank transport. Parent mode bypasses both.
24 zero-initialized scalar gate parameters in every arm; exact initial prediction parity
is tested at actual model sizes. No extra output head, persistent memory or token input.
The underlying resonance, corrective memory and phase lattice are unchanged. The
grouping is engineered; autonomous structural growth has not been implemented.

50,209,413 and 128,008,629 registered parameters expected. The 128M arms use fixed wide
address and FF initialization before training, identically seeded, not runtime growth.
Each arm: 65,536 noise-augmented raw-bit training exposures, 256 AdamW updates, same seed
and data stream at both scales. Clean and noisy evaluation on two disjoint excerpts per
held-out file, 4096 bits each. File hashes and stream hashes are logged; this is legacy
public repo text with fresh weights, not a new independent corpus or document-level
deduplication. Only one seed; no significance claim. Full-size parity, causality, split,
normalization, gate gradients, finite optimization and both neural/integrated NLL
reported. CPU only; GPU throughput and memory not yet established. No checkpoint
distributed. The parent and local arms are necessary controls; promotion requires
replication and gains over both rather than merely over the old parent.

Workflow: .github/workflows/nangenesis-v323-wide.yml. Six full-size jobs, no micro-models.
