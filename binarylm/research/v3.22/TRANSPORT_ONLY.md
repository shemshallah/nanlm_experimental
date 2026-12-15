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


## Incumbent hybrid integration (shape-compatible, not drop-in compatible)

`HybridDisjointTransportView` preserves the legacy `[batch,time,3,3]`
tensor shape and retains the legacy short/mid lanes. It replaces the long
lane with a support-weighted pool of the three repaired shells. This is only
a structural adapter: it does **not** preserve the learned feature
distribution expected by the incumbent v3.65 `Fusion`.

The measured frozen-Fusion comparison confirms the mismatch:

- Exact incumbent reproduction: **1.445703244768083 BPB**.
- Repaired transport with frozen incumbent Fusion: **1.6940 BPB**.
- Difference: **+0.2483 BPB**, worse.

Therefore this adapter is useful for controlled diagnostics, not as a
production drop-in. Do not describe equal tensor shape as semantic
compatibility, and do not promote the frozen-Fusion swap.

The additive v3.79 controller instead receives the original legacy features
and the three repaired shell features separately. It can arbitrate the
incumbent fused law, all three legacy lanes, and all three repaired shells.
Its wrapper anchors to `symbiotic378` when that law is available, otherwise
to `symbiotic371`, so it extends the highest available incumbent layer.
Its new parameters require training-only calibration. The incumbent weights
remain frozen; the controller has not yet demonstrated a hybrid BPB gain.

The helper below performs a structural paired swap only after the actual
incumbent `Integrated` object has been loaded. The caller must supply a
verified panel evaluator and reset recurrent state for each invocation:

```python
from hybrid_transport_swap import compare_transport_views

def evaluate_incumbent_panels():
    return run_verified_panels(offsets=(286324, 858848))

paired = compare_transport_views(integrated, evaluate_incumbent_panels)
```

This helper restores the legacy transport even if evaluation fails. It does
not load `consol366c.pt`, construct the incumbent runtime, or prove parity.
The repository's current `gpu377.py` is tied to the v3.56 lineage and must
not be used as a `consol366c.pt` loader; it also has no
`--transport-parity` option. The actual consol366c runtime wiring and
four-panel paired evaluation remain outstanding.
