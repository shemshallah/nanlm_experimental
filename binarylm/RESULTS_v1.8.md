# NaNGenesis v1.8 — strict held-out correction

v1.8 corrects the v1.7 held-out control. The correction is important enough to
change the conclusion: **the gap-4 copy effect does not survive a strict
held-out motif set.**

---

## 1. What was wrong with the v1.7 control

The v1.7 “unseen motifs” curriculum used a 64-motif subset. But the retrieval
builder regenerated the 64-motif subset **per chunk**. With 597 chunks of
16M bits, the union almost certainly covered all 256 possible 8-bit patterns.
The model was therefore not tested on motifs excluded from training.

A strict control requires:

- one global motif set for the whole corpus;
- the motif set saved in the curriculum manifest;
- a probe that samples only motifs outside that set.

All three are now implemented.

## 2. Strict held-out probe

The v1.7 copy-attention checkpoint (`run_copy_novel`) was probed with 128
trials, using the global 64-motif exclusion set (`motif_seed=12345`). Only the
remaining 192 motifs were sampled.

| Gap | Full-motif advantage | **First-bit advantage** | First-bit 95% CI |
| ---: | ---: | ---: | ---: |
| 0 | +0.053 | +0.313 | [+0.018, +0.614] |
| 2 | −0.004 | +0.247 | [−0.009, +0.499] |
| **4** | +0.056 | **−0.249** | **[−0.427, −0.058]** |
| 8 | +0.006 | +0.010 | [−0.167, +0.168] |

The gap-4 first-bit advantage is **negative and significant** on the strict
held-out set. The v1.7 positive result was not robust to the held-out
control.

This does not prove the copy head is useless. It proves that the reported
gap-4 effect cannot be attributed to content-based retrieval of unseen motifs.
The only defensible v1.7 statement is that a delay-specific copy effect can
appear on the training distribution.

## 3. Clean retrain is ready, but not run

The corrected pipeline is in the repo:

- `retrieval.py` now generates one global motif set per corpus, saves it in the
  JSON manifest, and uses it for every chunk.
- `memory_retrieval.py --exclude-json` samples only motifs outside that set.
- Phase `retrieval_global64` is defined.

The clean retrain command is:

```sh
python -m binarylm.corpus.retrieval \
  --bits 1000000000 --val-bits 4194304 --workers 20 \
  --motif-bits 8 --gap-max 4 --name retrieval_global64 \
  --block-bits 128 --noise-block-share 0.1 \
  --motif-set-size 64 --motif-seed 12345

python -m binarylm.train \
  --phases retrieval_global64 \
  --data-dir artifacts/corpora --raw-dir artifacts/raw \
  --out-dir artifacts/run_copy_global64 \
  --init-from artifacts/run_v13_10b_64/final.pt \
  --copy-attention --no-phase-geometry \
  --batch-lanes 4096 --window-bits 64 \
  --scheduler-bits 1000000000 --max-bits 1000000000 \
  --warmup-bits 50000000 --phase-warmup-bits 0

python scripts/memory_retrieval.py \
  --checkpoint artifacts/run_copy_global64/final.pt \
  --motif-bits 8 --trials 256 --gaps 0,1,2,4,8 \
  --exclude-json artifacts/corpora/retrieval_global64_train.json \
  --out artifacts/run_copy_global64/memory8_strict.json \
  --md MEMORY8_STRICT.md
```

This was not executed because the Molab sandbox terminated during the run
(`sandbox terminated`, HTTP 410). The code and the strict probe were validated
locally on a small fixture.

## 4. What remains true

- The primary five-bank lineage is at **39.99B bits / 63,732 updates**,
  **0.7941** final bits/bit.
- The v1.4/v1.5 negative results stand: persistence is not retrieval; global
  gate penalties freeze the state; read gates stay open.
- The v1.7 gap-4 result is **not confirmed**; it must be retrained with the
  global motif set before any addressing claim is made.
- The next honest step is the clean `retrieval_global64` retrain, followed by
  randomized gaps and content-key attention.

## 5. Security note

The Molab pairing token appeared in shell output during this work. If it is
still active, revoke or rotate it. It was only used for this session and is
not stored in the committed source.

## 6. Deliverable

v1.8 is a correction release: corrected global-motif builder, strict probe,
the negative strict result, and the exact retrain commands. It does not claim
a confirmed addressing capability.
