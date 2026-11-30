# Why the update count is low — and what v1.2 does about it

The short answer:

```
optimizer updates = total bits / (lanes × window bits × gradient accumulation)
```

The v1.1 cumulative runs used **6,144 lanes × 2,048 bits = 12,582,912 bits
per update**. At 10B bits that is **795 updates**. That is a deliberate
throughput choice, not an accident: 6,144 independent lanes keep the Blackwell
busy (15–19 Mbit/s) and make a 10B run finish in 9–11 minutes.

It is also a very update-sparse developmental regime. The v1.0 sequential run
had 5,718 updates for 10B bits. The v1.1 cumulative runs had 794–795. The
system saw 19.99B aggregate bits, but it received only ~6,500 weight updates
across both episodes.

## Aggregate lifetime is not continuous history

The `lifetime_bits` counter is exposure, not a single 20B-bit context:

- v1.0: 9.992B bits, 5,718 updates, fresh weights.
- v1.1: 9.997B bits, 795 updates, inherited v1.0 weights and AdamW moments.
- Lifetime: 19.989B bits and 6,513 updates.

The v1.1 episode resets lane state at the boundary. Within each episode, state
is carried across windows, so the continuous history is the episode length,
not the lifetime counter.

## Measured update-density effect

At fixed 1B-bit exposure on the same `cumulative_v2` corpus:

| Lanes | Window | Bits/update | Updates | Train bits/bit | Cumulative val |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6,144 | 2,048 | 12.58M | 80 | 0.9981 | 0.9981 |
| 1,024 | 2,048 | 2.10M | 477 | 0.9575 | 0.9631 |
| 512 | 2,048 | 1.05M | 954 | 0.8816 | 0.8962 |

But changing lanes also changes the continuous history per lane. The
controlled test holds lanes, window, and horizon fixed:

| Lanes | Window | Grad accumulation | Bits/update | Updates | Cumulative val |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 2,048 | 1 | 2.10M | 477 | **0.9631** |
| 1,024 | 2,048 | 4 | 8.39M | 119 | **0.9972** |

Same data, same per-lane history, same horizon. Only the optimizer frequency
changes. The 119-update run is essentially at chance. Update density is doing
real developmental work.

## Why not just use 512 lanes for everything?

Because the GPU is underutilized and the wall-clock cost rises sharply:

| Lanes | Window | Measured Mbit/s | 1B bits | 10B bits |
| ---: | ---: | ---: | ---: | ---: |
| 6,144 | 2,048 | 15.4 | 1.1 min | 10.8 min |
| 1,024 | 2,048 | 3.7 | 4.5 min | 45 min |
| 512 | 2,048 | 1.9 | 8.6 min | 86 min |
| 4,096 | 512 | ~13.6 | 1.2 min | 12.3 min |
| 2,048 | 512 | ~8–9 | 1.9 min | 19–21 min |

The useful compromise is to shorten the window while keeping lanes high. A
4,096-lane × 512-bit window is 2.10M bits/update, or **4,768 updates for
10B bits**, at ~13.6 Mbit/s. That is the same update density as the successful
1B `density-1024` run (477 updates per 1B bits), but with a 512-bit horizon
and a 12-minute wall time.

If you want substantially more updates without changing the 10B exposure,
shorten the window further:

| Lanes | Window | Bits/update | Updates / 10B | Measured Mbit/s | 10B time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 512 | 2.10M | 4,768 | 13.6 | 12 min |
| 4,096 | 128 | 524k | **19,073** | 11.9 | 14 min |
| 2,048 | 128 | 262k | **38,147** | 6.6 | 25 min |
| 1,024 | 128 | 131k | **76,293** | 3.3 | 50 min |

The 4,096 × 128 configuration is the best high-density compromise: 24× the
v1.1 update count, still ~14 minutes. The 2,048 and 1,024 configurations are
available but pay a steep wall-clock cost because the GPU is underutilized.

## What v1.2 runs now

`run_v12_10b`:

- 10B bits of the relational `cumulative_v2` corpus
- 4,096 lanes × 512-bit window
- 4,768 optimizer updates (6× the v1.1 density)
- initialised from the v1.1-512 checkpoint, with its AdamW moments
- expected ~12 minutes on the Blackwell

`run_v12_1b_hd` and the planned 10B high-density run:

- 4,096 lanes × 128-bit window
- 1B run: **1,908 updates in 111 s** (9.0 Mbit/s under contention)
- 10B run: **19,073 updates**, ~14 minutes
- same v1.2 relational corpus and inherited checkpoint

The 1B high-density run reached 0.8188 train bits/bit and 0.8549 cumulative
validation. It improved phase 1 (0.9311 → 0.9181), phase 2 (0.8175 → 0.8108),
phase 5 (0.7462 → 0.7416), and phase 6 (0.7613 → 0.7554) relative to the
v1.1-512 starting point. The deep-bank causal contribution stayed at
+0.0012 bits/bit, so update density alone did not integrate the deep bank in
1B bits.

The diagnostics will report whether the 10B high-density run finally moves the
deep-bank contribution above the 0.001–0.003 bits/bit range seen in
v1.0/v1.1.
