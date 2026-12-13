# v3.67 — Robust evidence arbitration (Tesla T4 handoff)

This branch integrates the actual v3.65 transport index and fusion with a causal, prequential v3.67 router. The router state is O(batch × experts × 256 contexts); it allocates no retrieval table and never copies dictionary arrays. The native trunk stays on the T4; transport, dictionary reads, fusion, and arbitration run on CPU.

## Architectural change

The old contextual/global selectors choose among predictors using
their existing online evidence. v3.67 adds a second arbitration layer:

- Global expert skill is updated from proper log score, relative to the
  contemporaneous expert mean, with a promoted 0.97 decay for faster shift response and temperature 0.7 for sharper evidence weighting.
- Cold start favors contextual3, then native/calibrated-large; transport
  experts must earn additional weight from observed prequential performance.
- Context skill is tracked for the preceding 8-bit context, with
  shrinkage until enough observations exist.
- Reliability is updated only AFTER the current bit has been predicted.
- A small nonzero weight floor prevents total expert lockout.
- The router freezes during generation and whenever `trusted=False`. Promoted defaults are `temperature=0.7` and `decay=0.97`; explicit function arguments remain available for controlled ablations.
- The fused output is a probability mixture, not an unnormalized vote.

The runner builds the actual `Transport` index from WikiText training bytes, excluding the separate fusion-calibration span, trains the v3.65 `Fusion` on that train-only span, and exposes `transport_short`, `transport_mid`, `transport_long`, and `transport365` as separate router experts. The router also sees the native, adaptive, contextual, dictionary, and calibrated laws. No validation bytes are used to build or fit the transport system.

## Files

- `robust367.py`: Numba router, compact state, causality/split/freeze/shift checks, and generic `RobustEvidence` wrapper.
- `gpu367.py`: read-only CUDA T4 evaluation runner integrating v3.63 evidence, actual v3.65 transport/fusion, and v3.67 arbitration. It never updates or overwrites trunk weights.
- `.github/workflows/v367-preflight.yml`: CPU syntax and operator tests.

## Colab / Tesla T4 preflight

From `/content/nanlm_experimental/binarylm/research/v3.22`:

```bash
python -m py_compile robust367.py transport365.py gpu367.py
python -u robust367.py --self-test
python -u transport365.py
python - <<'PY'
import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory)
assert "T4" in torch.cuda.get_device_name(0)
PY
```

The example below deliberately uses `resume339_s50_chunk02.pt` as the recovery-anchor baseline. To evaluate the newer gated-distillation candidate instead, set `--parent` to that candidate's actual checkpoint path and add `--expected-weights-hash 80655bdd` (the runner refuses a mismatch). The prior run logs identify the candidate by its weights hash but do not record its Drive filename, so do not guess the path. Keep the recovery checkpoint, both interface artifacts, and optimizer history immutable. The candidate must expose the expected `metadata.scale` plus `weights` or `state_dict` payload; if its saved schema differs, export its trunk weights using the verified checkpoint-export path, retaining optimizer state separately.

Example command (adjust only paths to the files already in Drive):

```bash
python -u gpu367.py --device cuda --scale 50 \
  --parent /content/drive/MyDrive/NaNLM_colab/ckpt/resume339_s50_chunk02.pt \
  --residual /content/nanlm_colab_work/interfaces/residual/delta343.pt \
  --posterior /content/nanlm_colab_work/interfaces/posterior/delta343.pt \
  --train /content/drive/MyDrive/NaNLM_colab/data/wiki.train.raw \
  --valid /content/drive/MyDrive/NaNLM_colab/data/wiki.valid.raw \
  --out /content/drive/MyDrive/NaNLM_colab/ckpt/gpu367_s50_report.json \
  --adapted-out /content/drive/MyDrive/NaNLM_colab/ckpt/gpu367_s50_evidence.pt \
  --chunk 256 --eval-bits 65536 --all-panels
```

The runner is read-only with respect to the parent weights. It verifies `--expected-weights-hash` when supplied, so the gated candidate cannot be silently confused with the recovery anchor. It reacquires training-only evidence, fits the transport fusion on a disjoint train-only calibration span, and recalibrates when no matching promoted artifacts are supplied. The earlier transport index reached about 7.9 GiB peak RSS because it materialized a large argsort permutation and a second sorted-key copy. v3.67 replaces that with an in-place-sorted 12-byte `(8-byte key, 4-byte source position)` record, removing the multi-gigabyte permutation and duplicate key array while preserving the original long-context match weighting. The compact sorted index is persisted as read-only `.npy` memory maps under `/content/drive/MyDrive/NaNLM_colab/transport365_index`, keyed to the verified training hash and excluded calibration span. The first run builds the cache; subsequent runs reuse it. Actual peak RSS is reported by the runner; the router adds only compact state. Copy the report and evidence bundle to Drive before ending the Colab session.

## T4 memory and acceptance policy

- Native trunk only on CUDA; outer predictors and router remain CPU.
- No TF32; preserve FP32 causal/recurrent state.
- Start at scale 50, chunk 256, four CPU threads.
- Transport365 is enabled in this runner. Its index is CPU-resident and read-only after construction; do not move it to CUDA.
- Record peak RSS and CUDA allocation separately.
- Compare clean WikiText, noisy WikiText, clean legacy, noisy legacy,
  native-only, contextual3 and robust367. Do not promote on clean BPB
  alone.
- Promotion requires no regression on every noisy/general panel, plus
  repeatability on additional non-overlapping held-out segments.

This is an evaluation-ready T4 branch, not a claim that a GPU run has already occurred. The runner tests the recovery trunk and the integrated hybrid without training trunk weights. Native gated-distillation training remains a separate next step: load the gated candidate with its optimizer lineage intact and compare it to a matched hard-control arm.
