# NaNGenesis v1.2 — update density and relational structure

This run addresses the next assessment question directly:

> The system has experienced nearly 20 billion aggregate bits, not one
> continuous 20-billion-bit sensory history. We need developmental update
> density alongside total exposure, and we need relationships that span
> progressively longer intervals.

## 1. Update-density experiment

All runs use the same `cumulative_v2` corpus, the same 1B-bit exposure, the
same 2,048-bit horizon, fresh weights, and the same LR schedule. Only the
number of parallel lanes changes. That changes the number of optimizer updates
per bit while holding total sensory exposure fixed.

| Run | Lanes | Bits/update | Updates in 1B | Wall time | Last train bits/bit | Cumulative val | Phase 1 val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `density-6144` | 6,144 | 12.58M | 80 | 75 s | 0.9981 | 0.9981 | 0.9922 |
| `density-1024` | 1,024 | 2.10M | 477 | 263 s | 0.9575 | 0.9631 | 0.9763 |
| `density-512` | 512 | 1.05M | 953 | pending | pending | pending | pending |

The 6,144-lane run is almost at chance after 1B bits: 80 updates are not
enough for a fresh 11k-parameter model to learn this environment. The
1,024-lane run, with 477 updates for the same 1B bits, reaches **0.9575** train
bits/bit and **0.9631** cumulative validation bits/bit. Six times more updates
produced a qualitatively different developmental trajectory. The 512-lane run
will test 953 updates, another 2× increase.

This is not a claim that small batches are universally better. It is a
controlled test of update density at fixed sensory exposure.

## 2. Relational environment (`cumulative_v2`)

The v1.2 mixture keeps all previous layers and increases the relationship
budget:

| Layer | Block share | Measured payload share |
| --- | ---: | ---: |
| Noise | 45% | 0% |
| Abstract binary patterns | 5% | 4.22% |
| Relational | 10% | 1.51% |
| Subwords | 5% | 3.13% |
| Wordlists | 5% | 3.52% |
| Phrases | 5% | 3.39% |
| Sentences | 10% | 6.43% |
| Paragraphs | 15% | 14.05% |

The relational layer contains six relationship types across the five gap
bands:

- recurrence of an earlier binary configuration (optionally mutated)
- bitwise inversion of the earlier configuration
- bit-reversal of the earlier configuration
- composition: A, gap, B, gap, A+B
- passage pair: two related sentences from the same held-out paragraph
- surface pair: a word and its subword decomposition

All relationships are raw bits. No labels, relationship IDs, or auxiliary
losses are supplied to the learner. The objective remains next-bit prediction.

The measured relational payload is 1.51% of total bits, up from 0.25% in v1.1.
That is the first attempt to give the deepest bank a denser reason to persist.

## 3. Findings

Pending the 1,024- and 512-lane runs. The comparison will be filled from
`DENSITY_SUMMARY.md`.

## 4. Next

1. Pick the best update-density regime and run 10B bits of `cumulative_v2`
   from the v1.1-512 checkpoint.
2. Re-run the bank analysis. The key question is whether the relational layer
   moves the deep-bank causal contribution above the ~0.001–0.003 bits/bit
   range seen in v1.0/v1.1.
3. If it does not, increase relational payload density before adding banks or
   parameters.
