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

## Direct 1.446 hybrid parity gate (run this before any transport training)

The native-trainer arms above are diagnostic only. They are not the 1.446 hybrid.
Use the existing `gpu377.py` hybrid runner with the exact incumbent arguments,
checkpoint artifacts, data files, seed, and panel settings that produced the
1.4464/1.4457 reference. Add:

```bash
--transport-swap-parity
```

This mode first evaluates the original legacy transport path, then swaps only
`Integrated.transport` to `DisjointTransportView` and evaluates the exact same
hybrid again. The trunk, dictionaries, base calibrators, trained Transport365
Fusion, robust evidence, symbiotic370/371 controllers, and v3.77/v3.78 fusions
remain frozen and shared. There is no refit or optimizer update between arms.
It reports all four panels, both hybrid heads, and per-panel BPB deltas in
`transport_swap_parity`, while restoring the legacy view for the ordinary
generation/report path.

Acceptance sequence:
1. Legacy arm must reproduce the incumbent panel metrics (including the
   approximately 1.446 transport/hybrid result) with the original arguments.
2. Confirm legacy output is identical to the no-swap run within deterministic
   tolerance.
3. Read repaired-vs-legacy deltas on the same panels. This is the first valid
   estimate of whether repaired retrieval preserves or improves the incumbent.
4. Only if this passes should any hybrid Fusion recalibration be considered.
