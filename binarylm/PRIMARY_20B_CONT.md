# Primary lineage: second +10B continuation

The primary five-bank lineage was continued from **49.989B** to **59.989B**
bits on a fresh `cumulative_v2` draw.

## Corpus

A second cumulative draw was built with seed 1001 in `artifacts/corpora_v3`:

- 9,999,876,096 bits; noise 45%, relational 10%, abstract 5%, text 40%.
- Text is raw UTF-8 bytes translated to bits; no token IDs or labels.
- Same layer distribution as the first 10B corpus; different draw.

## Training

```bash
python -m binarylm.train \
  --phases cumulative_v2 \
  --data-dir artifacts/corpora_v3 \
  --init-from artifacts/run_v14_10b_cont/final.pt \
  --batch-lanes 4096 --window-bits 64 \
  --scheduler-bits 9999876096 --max-bits 9999876096 \
  --warmup-bits 50000000 --phase-warmup-bits 0 \
  --no-phase-geometry --seed 1234 \
  --out-dir artifacts/run_v15_10b_cont
```

No retrieval, copy, shared-address, delta or router flags.

## Result

- **59,988,508,672 bits / 140,024 updates**
- Phase `cumulative_v2`, 38,145 windows
- Final training loss **0.79419**
- Validation **0.84822 bits/bit**, accuracy **0.61550**
- Text probe: clean-context byte top-1 **0.354**, mixed **0.0625**
- Wall 857.5s, 11.9M bits/s

The second 10B block is stable: the loss remains in the 0.79 range and the
validation is essentially unchanged. Another 10B did not produce a sudden
capability jump; it maintained the primary lineage while the model continued
to see the noisy, relational and text layers.

## Low-noise generation arm

A dedicated generation arm was initialized from the 59.989B checkpoint and
trained for 1B bits on a low-noise cumulative draw (noise 10%, remaining
layers rescaled; text-heavy, seed 2002, window 128, lr 3e-4):

- **60,988,325,888 bits / 143,838 updates**
- Final training loss **0.65521**
- Validation **0.84674 bits/bit**, accuracy **0.62027**
- Text probe clean byte top-1 0.344
- Byte-level top-p generation dictionary hit 0.860 vs 0.891 for the primary

The low-noise arm improves training loss on its own distribution but does not
clearly improve generation; it trades some lexical diversity for clean-text
fit. The primary checkpoint remains the reference.
