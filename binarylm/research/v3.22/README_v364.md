# v3.64 GPU handoff / v3.63 promotion
All four v3.63 jobs passed (48998251980). Contextual3 WikiText
50 control 1.835193, 50 recovery 1.836588,
128 control 1.832957, 128 recovery 1.837728 BPB.
All four legacy panels improve vs v3.61 contextual5, noisy
WikiText improves vs v3.62, generation validity mixed.
Promote v3.63 contextual3 CPU predictor; v3.62 64M specialized
path retained for generation. Canonical promoted363.load()
reconstructs verified 64/512M dictionaries, loads known calibration
artifacts. No new GPU training claim.

gpu364.py is read-only neural checkpoint acceptance. GPU trunk
only; CPU outer operators; one native execution per block, native
state on CUDA, transfer causal n/k to CPU. FP32 no TF32. No
weight update, no optimizer write, no automatic interruption.
Existing v3.42 CUDA checkpoints load strict native state dict
and validate scale. Custom weights cannot reuse known primes
or calibrators: reacquire three training-only primes and fit
two calibrators on separate training-only 65536-bit span.
v3.43 interfaces intentionally transferred, benefits must be
measured on new trunk. Dictionary hashes pinned. Optional adapted
bundle stores primes/calibration (not weights) tied to exact trunk
fingerprint and interface hashes. Reject overwrite of inputs.
Known benchmark path accepts matching promoted prime and both
calibration artifacts, verifies lineage and hashes/provenance.

CPU reference and active-device native/outer parity, strict
prefix/chunk/norm/evidence freeze checks. CPU bridge workflow
two known actual lineages checks matched 1.836588/1.832957 BPB
within 1e-4, one actual custom-weight branch exercises recalibration.
CPU tests are not CUDA certification. User's saved checkpoint not
accessible to this runner until provided locally. No claim it will
score sub2, no speed claim. Exact source paths preserved.
After acceptance, native training can continue with train342;
reacquire/recalibrate after changes. Future distillation of integrated
law into native neural weights requires separate experiment.

Colab from repository binarylm/research/v3.22:
  gh run download 48834382920 -n wide343-50-residual -D /content/nanlm_colab_work/interfaces/residual
  gh run download 48834382920 -n wide343-50-posterior -D /content/nanlm_colab_work/interfaces/posterior
  python -u gpu364.py --device cuda --scale 50 \
    --parent /content/nanlm_colab_work/ckpt/resume339_s50_chunk01.pt \
    --residual /content/nanlm_colab_work/interfaces/residual/delta343.pt \
    --posterior /content/nanlm_colab_work/interfaces/posterior/delta343.pt \
    --train /content/drive/MyDrive/NaNLM_colab/data/wiki.train.raw \
    --valid /content/drive/MyDrive/NaNLM_colab/data/wiki.valid.raw \
    --out /content/drive/MyDrive/NaNLM_colab/ckpt/hybrid364_s50.json \
    --adapted-out /content/drive/MyDrive/NaNLM_colab/ckpt/hybrid364_s50_evidence.pt
gh auth required for Actions artifact downloads; do not paste token
into chat. Install numpy/numba if missing; retain current CUDA torch.
Copy completed native checkpoint to Drive before changing sessions.
