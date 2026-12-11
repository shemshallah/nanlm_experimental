# NaNGenesis v3.41 — promoted native development / GPU handoff

Canonical entry point: nangenesis341.NaNGenesis(scale=50 or 128).
Same state dictionary and forward computation as v3.37 EpisodicField,
default episodic. 50,220,918 / 128,020,134 parameters. Native training
objective: 2*bit NLL + .25*phase NLL. No external context predictor in
training or inference. Retain the categorical-only ablation.

Promotion is developmental, not a claim of universal quality. Evidence:
v3.35 and v3.37 categorical memory lesions; v3.37 episodic and raw-only
lesions both scales; v3.38 repeat at 50M, mixed at 128M; v3.39 exact
checkpoint restart and improvement both scales. Keep signed composition,
resonant banks, aligned feedback, categorical memory, episodic retrieval,
native-only objective. No variable surprise writes or weak bit residual
memory. Preserve historical implementations for reproducibility. The
128M categorical control is the stronger independent WikiText result,
so the larger episodic model remains a candidate, not a proven winner.
v3.38 word-like fragments are not sustained coherent text.

## Kaggle / CUDA handoff
Use a GPU-enabled notebook; attach/download a trusted trained checkpoint
from v3.39 (run 48723070902; expires Dec14 UTC) or v3.40 (run 48824363073,
when completed). Do not start from random weights unless intentional.
Clone this repository and checkout the v3.41 commit. Use the notebook's
CUDA-enabled PyTorch; install numpy/numba only if missing. Do not replace
CUDA PyTorch with the CPU wheel.

From binarylm/research/v3.22, first use the raw train and validation
splits of the NaNROUTER wikitext103 release, downloaded separately and
verified against the manifest. Use no test split for training/selection.
The data loader is memory-mapped and unpacks only requested bytes.
Example shell command (paths are placeholders):
    python train341_native.py --scale 50 --device cuda --precision fp32 \
      --parent /kaggle/input/weights/resume339.pt \
      --train /kaggle/input/corpus/wiki.train.raw \
      --valid /kaggle/input/corpus/wiki.valid.raw \
      --batch 1 --chunk 256 --steps 128 --eval-steps 64 --save-every 128 \
      --checkpoint /kaggle/working/resume341.pt --out /kaggle/working/report341.json

First acceptance: CPU reference vs CUDA FP32, active prefix/key causality,
split equivalence, normalization, full requested batch, finite backward
and post-training checks. Report actual throughput and peak allocated
CUDA memory. These checks do not yet establish GPU performance.
Then repeat at 128M, and test batch 2/4/8 only as memory allows. New
lane layout resets recurrent state but preserves inherited Adam moments.
Do not assume GPU batch scaling gives equal learning per bit: update
density changes. Native FP32 is the reference; optional bf16-linear
uses autocast solely within Linear, preserving FP32 solve and recurrent
geometry. BF16-capable CUDA required. T4 or unsupported hardware uses
FP32 initially. No FP16 or multi-GPU claim. Compare BF16 loss and speed
against FP32; the .25 logp gate is provisional, not a quality guarantee.

For actual training after acceptance, choose a larger steps count on a
new nonoverlapping byte range (e.g. 16,384 steps at batch 4 = 16.78M bits),
measure throughput before setting a larger budget. Save periodic full
portable checkpoints to working directory and persist them externally
before session ends. --resume requires exact metadata (same stream,
device, precision, steps and batch) and restores state/optimizer/RNG.
--parent starts a new stream and preserves optimizer if present. Parent
fingerprints are not checked by this trainer; use trusted artifacts.
Cross-corpus training here is raw contiguous data, no inserted noise.
GPU checkpoint portability is not bit-exact across hardware. Validation
is prequential native-only. No test set reuse. No Kaggle execution
or GPU readiness certification yet.

CPU acceptance workflow uses actual trained v3.39 checkpoints at both
sizes, batch 2 and 32 updates as a trainer smoke test, not a small-model
architectural trial. Pending at publication. v3.40 continues separately.
