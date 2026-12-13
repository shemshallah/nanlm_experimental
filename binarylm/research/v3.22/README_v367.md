# v3.67 — Robust evidence arbitration (Tesla T4 handoff)

This branch adds a causal, prequential router over the existing v3.63
evidence laws. It is deliberately small: router state is O(batch ×
experts × 256 contexts), it allocates no retrieval table, and it does
not copy or move the dictionary arrays. It runs on the CPU alongside
the existing CPU outer operators; the native trunk remains on the T4.

## Architectural change

The old contextual/global selectors choose among predictors using
their existing online evidence. v3.67 adds a second arbitration layer:

- Global expert skill is updated from proper log score, relative to the
  contemporaneous expert mean.
- Context skill is tracked for the preceding 8-bit context, with
  shrinkage until enough observations exist.
- Reliability is updated only AFTER the current bit has been predicted.
- A small nonzero weight floor prevents total expert lockout.
- The router freezes during generation and whenever `trusted=False`.
- The fused output is a probability mixture, not an unnormalized vote.

A transport law is automatically included if an attached transport
implementation publishes a `transport*` entry in `last_laws`. The
current public v3.63 stack does not contain the user's local transport365
implementation, so this branch does not claim to reproduce transport365
or its 1.527/9.90 measurements. It does provide the robust arbitration
slot for that law once its source is brought into the repository.

## Files

- `robust367.py`: router, state, causality/split/freeze/shift checks,
  and `RobustExtendedEvidence` adapter.
- `gpu367.py`: read-only CUDA T4 acceptance/evaluation runner based on
  the verified v3.64 handoff. It evaluates native, existing evidence
  laws, and robust367. It does not train or overwrite model weights.

## Colab / Tesla T4 preflight

From `/content/nanlm_experimental/binarylm/research/v3.22`:

```bash
python -u robust367.py --self-test
python - <<'PY'
import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory)
assert "T4" in torch.cuda.get_device_name(0)
PY
```

Use the 50M recovery lineage first. Keep the native recovery checkpoint
and both interface artifacts immutable. The v3.64 handoff's exact
source/data hashes and paths still apply. If evaluating the gated
distillation candidate, supply that candidate as `--parent` only after
confirming its payload has the strict `weights`/scale schema expected by
`gpu367.py`; otherwise convert it using the existing verified
checkpoint-export path, preserving optimizer state separately.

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
  --device cuda --scale 50 --chunk 256 --eval-bits 65536 --all-panels
```

The runner is read-only with respect to the parent weights. It reacquires
training-only evidence and recalibrates when no matching promoted artifacts
are supplied. Copy the report and evidence bundle to Drive before ending
the Colab session.

## T4 memory and acceptance policy

- Native trunk only on CUDA; outer predictors and router remain CPU.
- No TF32; preserve FP32 causal/recurrent state.
- Start at scale 50, chunk 256, four CPU threads.
- Do not load transport365's full index into RAM for this first test.
  Its source is not present in this repository snapshot; integrate it
  through a read-only/memory-mapped adapter before enabling it.
- Record peak RSS and CUDA allocation separately.
- Compare clean WikiText, noisy WikiText, clean legacy, noisy legacy,
  native-only, contextual3 and robust367. Do not promote on clean BPB
  alone.
- Promotion requires no regression on every noisy/general panel, plus
  repeatability on additional non-overlapping held-out segments.

This is an evaluation-ready T4 branch, not a claim that a GPU run has
already occurred. Native gated-distillation training remains a separate
next step: the gated candidate must be loaded with its optimizer lineage
intact and compared to a matched hard-control arm.
