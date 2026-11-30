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
| `density-512` | 512 | 1.05M | 954 | 515 s | 0.8816 | 0.8962 | 0.9506 |

The 6,144-lane run is almost at chance after 1B bits: 80 updates are not
enough for a fresh 11k-parameter model to learn this environment. The
1,024-lane run, with 477 updates, reaches **0.9575** train bits/bit and
**0.9631** cumulative validation. The 512-lane run, with 954 updates, reaches
**0.8816** train and **0.8962** cumulative validation. At fixed 1B exposure,
80 → 477 → 954 updates moves the model from near chance to clearly learning.

**Confound.** Changing lanes also changes the continuous history per lane:
6,144 lanes see 163k bits each, 1,024 see 977k, and 512 see 1.95M. The sweep
therefore mixes update density with per-lane history length. The controlled
follow-up below holds lanes, window, and horizon fixed and varies only the
optimizer frequency.

## 1b. Controlled update density at fixed lanes/history

| Run | Lanes | Window | Grad accumulation | Updates in 1B | Last train bits/bit | Cumulative val |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `density-1024` | 1,024 | 2,048 | 1 | 477 | 0.9575 | 0.9631 |
| `density-g4` | 1,024 | 2,048 | 4 | 119 | 0.9973 | 0.9972 |

Both runs see the same per-lane history (1B / 1,024 bits) and the same
truncated horizon. Only the number of optimizer steps changes. The result is
unambiguous: **477 updates reach 0.9631 cumulative validation; 119 updates
stay at 0.9972, essentially chance.** The lane-count sweep's advantage was not
only longer per-lane history; update density is doing real developmental work.

This also explains the v1.1 result: 795 updates for 10B bits is an update
density of 7.95e-8 per bit, far below the successful 1B regime (4.77e-7 per
bit). The v1.1 runs were exposure-rich but update-poor.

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

1. **Update density is a first-class variable.** At fixed 1B exposure, 80
   updates are near chance, 477 updates learn, and 954 updates learn more.
   At fixed lanes/window/history, 119 updates are near chance while 477 learn.
2. **The lane sweep is confounded with per-lane history.** Smaller lane counts
   also give each lane a longer continuous segment. The controlled g4 run
   removes that confound and still shows a large update-density effect.
3. **v1.1 was exposure-rich but update-poor.** 795 updates for 10B bits is
   ~6× sparser than the successful 1B regime.
4. **Current-byte decodability is not predictive alphabet evidence.** The
   80-update model is near chance on next-bit prediction but still has 72.7%
   current-byte decodability. The next-byte probe is the predictive measure.
4. **The relational layer is present and dense enough to measure.** 10% of
   blocks, 1.51% of total bits, all six relationship types and all five gap
   bands are represented.

## 4. 10B relational run at 4,768 updates

`run_v12_10b` used 4,096 lanes × 512-bit windows, 4,768 updates, inherited
v1.1-512 weights and AdamW moments, and the v1.2 relational corpus.

### Retention (phase-val bits/bit)

| Checkpoint | phase1 | phase2 | phase3 | phase4 | phase5 | phase6 | cumulative_v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.1-512 | 0.9311 | 0.8175 | 0.8307 | 0.8466 | 0.7462 | 0.7613 | 0.8549 |
| v1.2-10B (4,768 upd) | **0.9085** | **0.8053** | **0.8258** | **0.8429** | **0.7343** | **0.7480** | **0.8526** |

This is the first run that improves **every** phase relative to its starting
checkpoint, including phase 6. The combination of the relational layer and
6× more updates is doing what neither did alone.

### Bank geometry

| Metric | v1.1-512 | v1.2-10B (4,768) |
| --- | ---: | ---: |
| memory effective rank | 6.48 | 6.88 |
| deep_p effective rank | 2.57 | **3.97** |
| deep_r effective rank | 3.10 | **3.79** |
| deep_r half-life (bits) | 35.1 | 19.7 |
| memory causal Δ | +0.1333 | **+0.2763** |
| deep_p causal Δ | +0.0033 | **+0.0147** |
| deep_r causal Δ | +0.0012 | +0.0030 |

The deep banks are no longer just persistent; they are becoming more
dimensional and more causally relevant. `deep_p` quadrupled its causal
contribution and gained 1.4 effective dimensions. `deep_r` roughly doubled its
causal contribution. The fast memory bank still dominates, but the hierarchy
is beginning to integrate.

### Internal alphabet

Current byte 85.7%, letters+space 94.6%, next byte 26.0%, cluster NMI 0.507,
effective rank 13.59. The predictive alphabet is essentially unchanged; the
gain is in retention and deep-bank integration, not next-byte accuracy.

## 5. 10B at 19,073 updates

`run_v12_10b_hd` is running now: same 10B v1.2 corpus, same starting
checkpoint, 4,096 lanes × **128-bit** windows. That is 19,073 optimizer
updates in ~14 minutes, 24× the v1.1 update density. It will answer whether
the deep-bank integration continues with even more frequent updates, or
whether the 128-bit horizon gives back some of the gain.

## 5b. 10B at 19,073 updates — the high-density result

`run_v12_10b_hd` used 4,096 lanes × **128-bit** windows, 19,073 updates,
the same v1.2 corpus, and the same v1.1-512 starting weights. It finished in
777.6 s (13.0 min) at 12.86 Mbit/s.

### Retention

| Checkpoint | phase1 | phase2 | phase3 | phase4 | phase5 | phase6 | cumulative_v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.1-512 | 0.9311 | 0.8175 | 0.8307 | 0.8466 | 0.7462 | 0.7613 | 0.8549 |
| v1.2-10B (4,768 upd) | 0.9085 | 0.8053 | 0.8258 | 0.8429 | 0.7343 | 0.7480 | 0.8526 |
| **v1.2-10B (19,073 upd)** | **0.8973** | **0.7960** | **0.8202** | **0.8371** | **0.7224** | **0.7360** | **0.8497** |

The 19,073-update run improves every phase again, and the improvement is
larger than the 4,768-update run. The final training loss is **0.8000
bits/bit**, the first sub-0.8 result.

### Bank geometry

| Metric | v1.1-512 | v1.2-4,768 | v1.2-19,073 |
| --- | ---: | ---: | ---: |
| memory effective rank | 6.48 | 6.88 | **7.27** |
| abstract_v effective rank | 5.33 | 6.34 | **7.21** |
| deep_p effective rank | 2.57 | 3.97 | **4.47** |
| deep_r effective rank | 3.10 | 3.79 | **5.04** |
| deep_p causal Δ | +0.0033 | +0.0147 | **+0.0476** |
| deep_r causal Δ | +0.0012 | +0.0030 | **+0.0070** |
| memory causal Δ | +0.1333 | +0.2763 | **+0.5284** |
| all-banks causal Δ | +0.0642 | +0.0924 | **+0.1519** |

The hierarchy is now clearly integrating. `deep_p` gained 1.9 effective
dimensions over v1.1-512 and increased its causal contribution by **14×**.
`deep_r` gained 1.9 dimensions and increased its causal contribution by
**5.8×**. The fast memory bank still dominates, but it is no longer the only
bank that matters. This is the strongest developmental result in the series.

### Internal alphabet

| Checkpoint | Current byte | Current letter+space | Next byte | Cluster NMI | Effective rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1.1-512 | 0.8588 | 0.9396 | 0.2596 | 0.5042 | 12.32 |
| v1.2-4,768 | 0.8571 | 0.9463 | 0.2604 | 0.5073 | 13.59 |
| v1.2-19,073 | 0.8600 | 0.9467 | 0.2550 | 0.5379 | **16.63** |

The state dimensionality and cluster structure grow, but next-byte prediction
is flat. The high-density run is building a richer state, not a better
next-byte readout (yet).

## 5c. What this says about update density

At fixed 10B exposure and fixed starting weights:

| Updates | Horizon | Final train bits/bit | Phase 1 val | Phase 6 val | deep_p causal | deep_r causal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 795 | 512 | — | 0.9311 | 0.7613 | +0.0033 | +0.0012 |
| 4,768 | 512 | 0.8121 | 0.9085 | 0.7480 | +0.0147 | +0.0030 |
| **19,073** | **128** | **0.8000** | **0.8973** | **0.7360** | **+0.0476** | **+0.0070** |

The 19,073-update run is not just better on loss; it is the first run that
substantially integrates the deep banks. The answer to "why so few updates"
is that the early batch geometry made each update cover 12.58M bits. At the
same exposure, 19,073 updates cover 524k bits each and produce a qualitatively
different developmental trajectory.

## 6. Next

The 19,073-update run is the best result so far. The next point is 38,147
updates at 2,048 lanes × 128 bits (~25 minutes). If the deep-bank causal
contribution keeps rising, update density is still the limiting variable. If
it plateaus, the next lever is relational payload density or model capacity.

The 10B relational run also suggests a concrete follow-up: train to 25B or 50B
at the 19,073-update density. At 12.9 Mbit/s, 25B is ~32 minutes and 50B is
~65 minutes.
