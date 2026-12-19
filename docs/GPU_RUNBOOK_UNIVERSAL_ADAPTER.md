# T4 / Colab execution runbook — universal byte adapter

This runbook is intentionally fail-closed. It does not train or alter the canonical
checkpoint. The first GPU campaign is an **inference/evaluation experiment**: compare
the frozen final SSCF routed bit logits against causal retrieval and conservative
fusion on the standard holdouts.

## 0. Runtime contract

- Runtime: Python 3.11, CUDA-enabled PyTorch compatible with the selected Colab T4 image.
- Install only NumPy and the repository's declared runtime dependencies; do not silently
  upgrade PyTorch inside an existing validated runtime.
- Keep the canonical trunk, SSCF checkpoint, and optimizer lineage read-only.
- Use the reference retrieval implementation first. Do not start a full 540 MB index
  build until the on-disk sharded implementation and RAM/disk estimator have passed.
- Use a fresh output directory. Never overwrite a checkpoint or prior index.

## 1. Clone and pin

```bash
git clone https://github.com/shemshallah/nanlm_experimental.git
cd nanlm_experimental
git fetch origin research/universal-corpus-adapters
git checkout --detach origin/research/universal-corpus-adapters
git rev-parse HEAD
```

Record the exact HEAD SHA in the experiment manifest.

## 2. Verify artifacts before CUDA work

Place the existing training/validation/dev files and the exact canonical base and SSCF
checkpoints in the Colab workspace or mounted Drive. Verify their hashes against the
trusted manifest from the prior validated run; do not substitute similarly named files.

For the standard Wiki train calibration interval, the retrieval index must exclude
`17500000:17508192`. The exclusion is applied to every context-plus-continuation
record whose span intersects the interval. Any additional train-derived evaluation
window must also be excluded. Validation and dev holdouts must never be indexed.

## 3. Build the disk-sharded index on CPU

Use the production sharded builder; it writes temporary record streams to disk,
aggregates one first-byte partition at a time, and publishes independently checksummed
`.npy` shards with a manifest. It does not concatenate the global unique arrays.

```bash
PYTHONPATH=. python scripts/build_sharded_causal_index.py \
  --train /content/data/wiki.train.raw \
  --out /content/adapter/wiki-byte-index \
  --context-bytes 4 --stride 4 --chunk-records 1000000 \
  --exclude-range 17500000:17508192
```

The index remains CPU/disk resident. The current shard build holds one partition's
raw records and its unique arrays during aggregation; actual peak RAM, build time,
and temporary disk requirements must be recorded on the real corpus. The design
avoids a single global in-memory unique-array concatenation, but it is not a claim
of constant memory independent of shard size.

## 4. Run fail-closed preflight

```bash
PYTHONPATH=. python scripts/gpu_preflight_universal_adapter.py \
  --train /content/data/wiki.train.raw \
  --index /content/adapter/wiki-byte-index \
  --base-checkpoint /content/checkpoints/bytectx50m_v3c.pt \
  --sscf-checkpoint /content/checkpoints/sscf_unified.pt \
  --device cuda \
  --expected-exclusion 17500000:17508192
```

The preflight verifies CUDA availability, source SHA-256, index format, exclusion
metadata, and checkpoint presence/hashes. It does not load the model or claim that
the GPU evaluation has run.

## 5. First GPU campaign

Only after preflight and sharded-index parity tests pass:

1. Load the frozen SSCF system in eval mode on the T4.
2. Produce the **final routed** conditional-bit logits for each canonical segment.
   Do not substitute the frozen trunk or a single Wiki expert.
3. Transfer logits and byte segments to CPU for exact retrieval scoring initially.
4. Evaluate incumbent, retrieval-only, mixed, randomized-label, and mismatched-context
   controls. Preserve MSB-first bit order.
5. Calibrate strength/count-scale only on the declared train-only calibration interval.
   The retrieval index must exclude that entire interval.
6. Evaluate the untouched Wiki-clean, Wiki-noise, Dev-clean, and Dev-noise panels.
7. Save JSON metrics, environment report, source/index hashes, checkpoint hashes,
   code SHA, calibration choices, and exact segment offsets.

## 5. Run the routed SSCF + retrieval evaluation

After preflight passes, run the end-to-end harness. It loads the frozen SSCF
checkpoint on the T4, computes final routed conditional-bit logits for all four
canonical panels and the four train-only calibration windows, selects fusion
strength/count-scale using only those train-only windows, and scores retrieval
plus randomized-label and mismatched-context controls.

```bash
PYTHONPATH=. python scripts/evaluate_sscf_causal_adapter.py \
  --m2-data /content/data/m2_data.npz \
  --wiki-train /content/data/wiki.train.raw \
  --wiki-valid /content/data/wiki.valid.raw \
  --dev-file /content/data/dev.txt \
  --base-checkpoint /content/checkpoints/bytectx50m_v3c.pt \
  --sscf-checkpoint /content/checkpoints/sscf_unified.pt \
  --index /content/adapter/wiki-byte-index \
  --out /content/adapter/results/t4-causal-retrieval.json \
  --device cuda
```

The harness uses the final routed SSCF bit logits, not a single expert. It keeps
the retrieval index on CPU/disk and only sends SSCF inference through the GPU.
It writes checkpoint/data/index fingerprints, calibration search results, panel
metrics, controls, elapsed time, and peak CUDA memory to the JSON report.

## 6. GPU memory discipline

- Start with batch/segment chunks sized to fit T4; never materialize all four panels'
  model activations simultaneously.
- Use `torch.inference_mode()` and `model.eval()`.
- Record peak allocated and reserved CUDA memory, wall time, and bytes/sec.
- Do not enable mixed precision until exact or tolerance-bounded parity with the
  validated FP32 path is established.
- The index is CPU-resident for this first experiment; no need to copy it to GPU.

## 7. Promotion rule

No promotion from a single Wiki-clean gain. Require all four canonical panel gates,
retrieval controls, repeated deterministic runs, and adapter-disable/core-only
measurements. The universal-learning claim additionally requires a second distinct
corpus adapter and cross-source transfer evaluation.
