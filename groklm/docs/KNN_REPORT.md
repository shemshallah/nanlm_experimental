# kNN-LM on the dense 29M backbone — results

Date: 2026-12-06. Dense checkpoint: `dense29_run/best.pt`, step 5000, standard
val 3.8991. Dense forward path unchanged; retrieval is an external add-on.

Evaluation: 2,048 positions from the held-out val split (`rng seed 123`, fixed
across all runs). Baseline CE on those positions = **3.8475**. Mixing:
`p = (1-lam) p_model + lam p_knn`, k neighbors, softmax weights `sim/temp`,
keys are L2-normalized last-layer hidden states, retrieval from train split.

## Datastore scaling (full scan, cosine keys)

| datastore | dim | k | temp | lam | CE | delta | kNN-only CE |
|---|--:|--:|--:|--:|--:|--:|--:|
| 1M (raw L2) | 448 | 8 | 2.0 | 0.05 | 4.1565 | +0.013 (worse) | 21.9 |
| 1M (cosine) | 448 | 64 | 0.05 | 0.05 | 4.1377 | -0.006 | 15.7 |
| 10M | 448 | 128 | 0.05 | 0.1 | 3.8095 | -0.0380 | 9.41 |
| 20M | 448 | 128 | 0.05 | 0.1 | 3.7850 | -0.0626 | 9.10 |
| 30M | 448 | 128 | 0.05 | 0.1 | 3.7778 | -0.0698 | 8.73 |
| **60M** | 448 | 128 | 0.05 | 0.1 | **3.7629** | **-0.0846** | 8.61 |

Cosine similarity is essential; raw L2 retrieves the wrong neighbors. The gain
keeps growing with datastore size (diminishing but still positive at 60M, the
practical fp16 limit on a 96GB GPU: 53.8GB of keys).

## Cheap keys and IVF

| config | CE | delta |
|---|--:|--:|
| 10M, 448d full scan | 3.8095 | -0.0380 |
| 10M, 128d proj full scan | 3.8147 | -0.0328 |
| 30M, 128d proj full scan | 3.8015 | -0.0461 |
| 30M, 64d proj full scan | 3.8040 | -0.0436 |
| 10M, 64d, IVF 4096 clusters, nprobe 16 | **3.8246** | **-0.0229** |
| 10M, 64d, IVF nprobe 32 | 3.8249 | -0.0226 |

A 64-dim random projection keeps most of the gain, and IVF search is slightly
*better* than full scan at the same dim (cluster restriction removes distant
noisy neighbors). IVF eval: 2,048 queries in ~0.8s including the Python loop.

## Reading

- Retrieval adds real, complementary signal: kNN-only CE falls from 15.7 at 1M
  to 8.6 at 60M (uniform = ln 32000 = 10.37). The dense model still dominates
  (3.85), so retrieval is a small correction, not a replacement.
- The gain is orthogonal to the conditional-capacity experiments: no router, no
  extra parameters, dense inference unchanged. It is the first positive
  dense-symbiotic result.
- Deployment cost is the datastore. IVF + 64-dim keys makes lookup cheap, but a
  60M-entry store is still 7.7GB at 64 dims fp16; the 448-dim store is 54GB.
- Distillation ceiling is small: the teacher is only 0.085 nats better, so a
  dense student can recover at most a fraction of that. It is not a substitute
  for training the dense model on more tokens.

Artifacts: `knn_lm_eval.py` (full scan), `knn_ivf.py` (IVF), logs
`knn_*.log` in `/marimo/groklm/`.
