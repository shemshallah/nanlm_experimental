# Transport-only rollback and training plan

This branch starts at the last pre-JEPA commit, `6c109cb0d28865fbeeb4ec02f3242e5220289488`.
It contains no JEPA package, Transport-JEPA sidecar, latent-memory builder, or JEPA trainer hooks.

## Preserved transport laws

- **Legacy standard transport** remains in `transport365.Transport.read` and the original `Fusion` / `Integrated` hybrid. Its retrieval law and trained hybrid fusion are not replaced.
- **Repaired transport** is the additive strict-past `DisjointTransportView`: disjoint 8–11, 12–15, and 16-byte shells; uniform prior; one representative per 4096-byte temporal neighborhood; deterministic candidate budget of 16,384.
- The repaired path binary-searches the strict-past occurrence boundary **before** applying the candidate budget. This prevents future repeated-key occurrences from crowding historical matches out of the sample.
- The repaired native trainer uses `TransportByteFusion`, a separate zero-initialized, bounded native-logit correction (maximum gain 0.25). The native model and parent optimizer history remain intact; transport parameters use a fresh optimizer group.

## Matched training arms

Run `run_transport_only_arms.sh` with the same parent checkpoint, raw train/valid files, seed, byte offset, scale, steps, batch, and chunk for all three arms:

1. `native`: exact no-transport control.
2. `legacy`: standard full-index transport reference. This law can see later positions in the training index, so treat it as a historical comparison, not a causal production arm.
3. `repaired`: strict-past repaired transport.

Each JSON report contains before/after validation BPB, the per-step `loss_curve_bpb`, transport gain, shell weights, and throughput. The runner intentionally does not overwrite the preserved 1.446-BPB hybrid checkpoint.

Example environment (set paths to the exact files and matched offset in the active Colab runtime):

```bash
export TRAIN_RAW=/path/to/wiki.train.raw
export VALID_RAW=/path/to/wiki.valid.raw
export PARENT_CKPT=/path/to/preserved-native-parent.pt
export RUN_DIR=/path/to/transport_only_run
export SEED=34101
export START_BYTE=YOUR_MATCHED_TRAINING_OFFSET
export DEVICE=cuda SCALE=50 STEPS=4096 BATCH=2 CHUNK=256
bash binarylm/research/v3.22/run_transport_only_arms.sh
```

## CPU benchmark interpretation

`benchmark_transport_only.py` measures retrieval only. The checked-in CI stress case uses a synthetic 1 MiB periodic corpus and 16 KiB query window. It is a performance regression test, not a BPB evaluation or an end-to-end trainer speed claim.

## Promotion gates

- Keep the exact historical 1.446-BPB hybrid as the incumbent control.
- Reproduce its original evaluation panels before claiming a direct comparison.
- Require repaired transport to beat the native control on matched validation and training loss curves without noise/dev regression.
- Require all-8 accuracy and generation not to degrade.
- Do not promote a transport checkpoint solely from a retrieval microbenchmark.


## Incumbent hybrid integration

There are now two deliberately different adapters:

- `HybridDisjointTransportView` is a **diagnostic pooled adapter**. It replaces the long legacy lane with a weighted repaired-shell pool. Its tensor shape matches the old Fusion, but its feature distribution does not. It is not a drop-in replacement.
- `HybridParallelDisjointTransportView` is the **production experiment path for v3.79**. It returns the original `Transport.read` tensor byte-for-byte and computes repaired shells alongside it. The original `Integrated.fusion` receives exactly its original input, so the incumbent `transport365` law remains unchanged.

The parallel view exposes `last_legacy_features` and `last_repaired_features`; `Integrated` publishes both as `last_legacy_transport_features` and `last_repaired_transport_features`. It also publishes `last_transport_parallel_safe`. v3.79 refuses to run unless this safety flag is true and both feature families are present. It cannot silently consume the pooled diagnostic tensor.

Install the parallel sidecar only after the actual incumbent `Integrated` object has been constructed:

```python
from hybrid_transport_swap import install_parallel_disjoint_transport
from symbiotic379 import ShellSymbioticPredictor

# If calibration bytes overlap the indexed training corpus, set the exact
# absolute raw-byte offset. The sidecar advances this byte clock across chunks.
parallel = install_parallel_disjoint_transport(
    integrated, before_start=calibration_start_byte, seed_history=True,
    positions_are_source_offsets=True
)
incumbent_plus_sidecar = ShellSymbioticPredictor(symbiotic378)
```

Calibration must satisfy one of two temporal contracts. Either use a full
source-coordinate index and configure the exact absolute raw-byte offset with
`positions_are_source_offsets=True`, or build a prefix-only index that ends
immediately before the calibration stream and call
`collect_shell_calibration(..., index_is_strict_prefix=True)`. For the
prefix-only case, use `seed_history=True` so the final 64 indexed bytes seed
the calibration context.

**Disjointness alone is not a causal guarantee.** An index made by concatenating
the prefix and suffix around a held-out calibration span contains future
positions even though the calibration bytes themselves are absent. Do not use
`disjoint_from_index=True` for that layout, and do not apply original source
offsets to compressed/concatenated positions. Use a source-coordinate full
index with the strict cutoff, a prefix-only calibration index, or an explicit
original-position map. The collector rejects an unspecified temporal contract.

The controller also has a bounded second-order interaction path: 21 learned
pair coefficients model which retrieval sources reinforce or cancel one
another beyond a simple weighted mixture. Its interaction signal is exactly
zero at initialization, preserving the incumbent prediction.

The original `Transport365` law and learned Fusion remain untouched. The
exact incumbent reproduction is **1.445703244768083 BPB**. The older pooled
adapter with frozen Fusion scored **1.6940 BPB** (+0.2483 worse); that result
is not a measure of the new parallel path.

The paired helper for the pooled diagnostic remains available, but it is not
the v3.79 integration path. Neither helper loads `consol366c.pt` or constructs
the checkpoint runtime. The repository's `gpu377.py` is tied to the v3.56
lineage and must not be used as a `consol366c.pt` loader. The verified
consol366c runtime wiring and four-panel paired evaluation are still
outstanding.

v3.79 requires training-only calibration and must be compared with the
incumbent on all four clean/noisy WikiText/dev panels and generation. No
hybrid BPB gain has yet been demonstrated.

## v3.81 full-stack multi-view arbitration

The v3.79/v3.80 outer controllers receive the final symbiotic anchor law plus transport candidates. That is a lossy interface: native, contextual, calibrated, robust, and earlier symbiotic expert laws have already been collapsed into the anchor. A transport correction cannot condition on relationships that are no longer visible.

`symbiotic381.py` retains every named upstream law in `model378.last_laws` (except the selected `symbiotic378` anchor), then appends the three repaired disjoint-shell laws. A shared source encoder uses learned source embeddings, per-source signed coefficients, fast/slow global reliability, 256-context reliability, support, and attention. The anchor is included as an explicit zero-delta fallback. Correction heads are zero-initialized, so the original prediction is exact before fitting.

Training adds a target-derived soft oracle teacher over the anchor and every candidate. The teacher is used only as a calibration loss after the prediction; it is never available at inference. This teaches the router which expert would have reduced loss at each position, while the primary objective remains binary NLL.

The runner now collects v3.79 and v3.81 rows from the same independent prefix-only calibration interval and evaluates v3.79, v3.80, and v3.81 on the same four clean/noisy panels and generation prompts. The report includes:
- Per-source oracle headroom, a non-deployable upper bound that distinguishes missing predictive information from a routing failure.
- v3.81 parameter movement, calibration NLL change, mean correction size, attention entropy, and signed coefficient magnitude.
- Per-panel BPB deltas and generation reliability-state checks.
- Exact incumbent trunk/Fusion fingerprints and original transport365 law.

The oracle upper bound is diagnostic only and must never be reported as model BPB or used for promotion. If oracle headroom is near zero, the current candidate set contains little conditional information beyond the anchor; the next experiment must improve the transport evidence itself or expose additional trunk state. If oracle headroom is substantial but v3.81 fails to realize it, the remaining problem is controller learning/generalization.

Generation helpers snapshot and restore nested wrapper generated/mode flags. They also verify that the v3.78 residual, v3.71 router, and outer sidecar reliability states remain frozen during sampling. This prevents a candidate generation run from silently changing the state used by subsequent incumbent restoration probes.

v3.81 is an experimental candidate only. The incumbent and original transport365 implementation remain unchanged. No promotion or merge is authorized by these additions.
