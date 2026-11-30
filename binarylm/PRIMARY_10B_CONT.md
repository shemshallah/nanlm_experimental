# Primary lineage: +10B continuation

The primary five-bank lineage was paused at **39.989B bits / 63,732 updates**
(final loss 0.7941 bits/bit). This run gives it 10B more bits on the
`cumulative_v2` stream.

## Corpus verification

The original 10B corpus was not present in the rebuilt sandbox, so it was
reconstructed from the same public sources with the project fetcher:

```bash
python -m binarylm.corpus.fetch --raw-dir artifacts/raw --scale 0.2
python scripts/build_cumulative.py --v2 --bits 10000000000 \
    --val-bits 67108864 --workers 20 --rebuild-pools
```

The fetcher produced **21/21 sources, 271.8MB of uncompressed text**, close to
the 250M-character pool cap. The v2 builder was invoked with `--v2`; the
manifest confirms:

| Layer | Block share | Payload share |
| --- | ---: | ---: |
| noise | 45% | 0.00% |
| abstract | 5% | 4.22% |
| relational | 10% | 1.51% |
| subword | 5% | 3.13% |
| word | 5% | 3.52% |
| phrase | 5% | 3.39% |
| sentence | 10% | 6.43% |
| paragraph | 15% | 14.05% |

Corpus: **9,999,876,096 bits**, payload 36.25%, placed 45.99%, mean gap 41.4.
The layer block counts are noise 34,570; abstract 4,172; relational 7,749;
subword/word/phrase 3,576 each; sentence 7,749; paragraph 11,325.

The text layers are **binary translations of raw UTF-8 bytes**:
`encode_bits` calls `np.unpackbits` on the UTF-8 byte sequence. Words,
subwords, phrases, sentences and paragraphs are segmented at the text level,
then encoded as bits. No token IDs, labels, delimiters, or bank assignments
reach the learner.

The relational layer includes recurrence, inversion, reversal, composition,
passage, and surface pairs across gaps of 32–32,768 bits. The recurring/relational
motifs are half linguistic (words/subwords) and half abstract bit patterns.
The noise layer is pure random bits. The learner sees only the packed binary
stream.

## Training configuration

```bash
python -m binarylm.train \
  --phases cumulative_v2 \
  --init-from artifacts/run_v13_10b_64/final.pt \
  --batch-lanes 4096 --window-bits 64 \
  --scheduler-bits 9999876096 --max-bits 9999876096 \
  --warmup-bits 50000000 --phase-warmup-bits 0 \
  --no-phase-geometry --seed 1234 \
  --out-dir artifacts/run_v14_10b_cont
```

No copy, shared-address, delta, router, or retrieval flags are present. The
inherited optimizer moments are loaded (26 params, step 63,732). The phase line
reports `cumulative_v2: 10.000B bits, B=4096 T=64, 38,146 windows`.

## Correctness check

- Inherited: 39.989B bits / 63,732 updates / phase `cumulative_v2`.
- First window loss: 0.9128 (new corpus draw).
- At 1.6B bits: 0.7965.
- At 1.8B bits: 0.8004.
- At 5.4B bits: 0.7941 (the prior endpoint loss).
- At 8.8B bits: 0.7948.
- Final at 9.9997B bits: **0.79254**.
- Final validation: 0.84792 bits/bit, accuracy 0.61557.
- Text probe: clean-context byte top-1 0.333, mixed-context 0.083.
- Throughput: ~11.9M bits/s; wall 864.9s (14.4 min).

The loss returns to the prior 0.794–0.800 range, confirming the rebuilt corpus
is distributionally consistent with the original primary stream. The first
window was a cold-start artifact, not a wrong corpus.

The run completed at **49,988,763,648 bits / 101,878 updates**, phase
`cumulative_v2`, 38,145 windows. The final checkpoint is
`artifacts/run_v14_10b_cont/final.pt`. The loss returned to the prior range and
improved slightly (0.7941 → 0.79254 training; validation 0.84792). This is a
distributional continuation on a rebuilt corpus, not a bit-exact resume.
