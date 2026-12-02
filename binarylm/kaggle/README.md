# Kaggle setup — 1B FineWeb/DCLM tokens, 32k BPE

## Auth

The new `KGAT_` token is a Bearer token, not a legacy `kaggle.json` key. It
resolves to user **shem42** and has `resources.admin:*` scope.

In a Kaggle notebook, add it as a secret named `KAGGLE_API_TOKEN`, then:

```python
import os
os.environ["KAGGLE_USERNAME"] = "shem42"
os.environ["KAGGLE_API_TOKEN"] = os.environ["KAGGLE_API_TOKEN"]  # from Secrets
```

The dataset slug is:

```
shem42/binarylm-1b-fineweb-dclm-32k
```

## Step 1 — prepare the 1B-token dataset (Kaggle CPU notebook)

Run `prepare_1b.py` in a Kaggle notebook with Internet enabled and ~20GB disk:

```bash
python prepare_1b.py \
  --tokens 1000000000 \
  --vocab 32000 \
  --out /kaggle/working/binarylm_1b
```

It streams FineWeb-Edu and DCLM, trains a 32k byte-level BPE, and writes:

```
binarylm_1b/
  text/shard_*.txt          # ~4GB, optional once tokenized
  tokens/shard_*.npy        # uint16, 2GB for 1B tokens
  token_bytes.json          # token id -> raw bytes (hex)
  tokenizer.json            # 32k BPE
  manifest.json
  dataset-metadata.json
```

Then create the Kaggle dataset:

```bash
kaggle datasets create -p /kaggle/working/binarylm_1b
# or, if the CLI uses legacy auth:
KAGGLE_USERNAME=shem42 KAGGLE_API_TOKEN=$KAGGLE_API_TOKEN \
  kaggle datasets create -p /kaggle/working/binarylm_1b
```

If the CLI rejects the Bearer token, zip the folder and upload it from the
Kaggle UI; the dataset is ~2.1GB.

## Step 2 — train on T4

Attach `shem42/binarylm-1b-fineweb-dclm-32k` to a **T4 x2** notebook, clone the
repo, and run from `binarylm/`:

```bash
pip install -q tokenizers
python scripts/train_bitfocal_tokens.py \
  --tokens /kaggle/input/binarylm-1b-fineweb-dclm-32k/tokens/shard_*.npy \
  --token-bytes /kaggle/input/binarylm-1b-fineweb-dclm-32k/token_bytes.json \
  --bit-checkpoint /kaggle/input/binarylm-1b-fineweb-dclm-32k/state240.pt \
  --out /kaggle/working/bitfocal_1b.pt \
  --context 512 --batch 16 --steps 20000 \
  --dim 512 --layers 8 --heads 8 --ff 2048 \
  --states-per-token 4 --lr 3e-4 \
  --log-every 100 --eval-every 1000 --save-every 1000
```

Include the state-240 bit encoder in the dataset, or mount the v1.25 release.
Checkpoints go to `/kaggle/working`; Kaggle keeps them as notebook output.
Restart from a checkpoint with `--init-from /kaggle/working/bitfocal_1b.pt`.

## How long does 1B tokens take?

T4 is roughly 5–10x slower than the RTX PRO 6000 used for the 47M runs. The
observed 47M throughput there was ~14k tokens/s; a realistic T4 range is
**2k–5k tokens/s** for this model (4-state cross-attention, 512 context).

| Model | T4 1x | T4 x2 |
| --- | ---: | ---: |
| 26M, 6 layers, 4 states | 45–90 h | 25–50 h |
| ~50M (32k vocab), 8 layers, 4 states | 75–150 h | 45–90 h |

So **1B tokens does not fit one 12-hour Kaggle session**. Plan on 4–10 sessions
(T4 x2, checkpointed), and remember the 30 GPU-hours/week quota.

Do a **100M-token pilot first** (~9–18h on T4 x2, or 2–4 sessions). Measure the
actual tokens/s from the log, then extrapolate:

```
hours = 1e9 / (tokens_per_step * steps_per_second) / 3600
```

If 1B is too slow, the useful first target is 100–200M tokens at 26M params,
then scale the data and model separately.
