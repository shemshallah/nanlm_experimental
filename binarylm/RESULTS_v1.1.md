# v1.1 — cumulative retention and horizon ablation

This is the first test of the assessment's central recommendation: keep every
environmental layer present, give the deep banks long-range dependencies, and
continue development from the v1.0 checkpoint rather than starting over.

## Runs

| Run | Environment | Horizon | Bits/update | Updates | Inherited |
| --- | --- | ---: | ---: | ---: | --- |
| `v1.0` | six sequential phases | 128–512 | 1.0–12.6M | 5,718 | fresh |
| `v1.1-2048` | one cumulative stream | 2,048 | 12.58M | 794 | v1.0 final |
| `v1.1-512` | one cumulative stream | 512 | 12.58M (4×512 accumulation) | 795 | v1.0 final |

Both v1.1 runs use the same 10B cumulative file, the same 6,144 lanes, the
same optimizer cadence (one update per 12.58M bits), and the same inherited
AdamW moments. The only intended difference is the gradient horizon.

**Lifetime is aggregate exposure, not a continuous history.** The 19.99B
lifetime bits are the v1.0 10B episode plus the v1.1 10B episode. The v1.1 run
resets lane state at the episode boundary; it does not carry a 20B continuous
sensory context. Within each episode, state is carried across windows, so the
continuous history is the episode length, not the lifetime counter.

## Retention matrix

Each checkpoint is scored on every held-out phase validation stream. Lower is
better.

| Checkpoint | phase1 | phase2 | phase3 | phase4 | phase5 | phase6 | cumulative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.0 final | 0.9991 | 0.8644 | 0.8559 | 0.8842 | 0.7581 | 0.7567 | — |
| v1.1-2048 | 0.9656 | 0.8331 | 0.8337 | 0.8491 | 0.7496 | 0.7642 | 0.8610 |
| v1.1-512 | 0.9311 | 0.8175 | 0.8307 | 0.8466 | 0.7462 | 0.7613 | 0.8549 |

The cumulative runs improve every earlier phase relative to the sequential
final. The 512-bit run is the stronger of the two: phase 1 0.999 → 0.931,
phase 2 0.864 → 0.817, phase 3 0.856 → 0.831, phase 4 0.884 → 0.847, phase 5
0.758 → 0.746, phase 6 0.757 → 0.761. The 2,048-bit run also retains more than
the sequential final, but the 512-bit run dominates it on every phase. This is
the retention effect the cumulative environment was designed to produce, and
it also says the shorter gradient horizon is the better developmental regime
at this update density.

## Internal alphabet

| Checkpoint | Current byte (256) | Current letter+space | Next byte (256) | Cluster NMI | Effective rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1.0 final | 0.8542 | 0.9342 | 0.2575 | 0.5047 | 12.42 |
| v1.1-2048 | 0.8554 | 0.9342 | 0.2592 | 0.4958 | 12.28 |
| v1.1-512 | 0.8588 | 0.9396 | 0.2596 | 0.5042 | 12.32 |

The internal byte code is preserved and slightly sharpened (current byte
85.9%, letters+space 94.0%, cluster NMI 0.504). The cumulative environment did
not enlarge the linearly decodable alphabet in 10B bits, but it did not erode
it either.

**Caveat.** Current-byte decodability is partly input retention. A 1B-bit,
80-update model that is near chance on next-bit prediction still has 72.7%
current-byte decodability. The predictive alphabet evidence is the **next-byte**
probe (25.9% vs 0.39% chance) and the byte top-1/top-5 probes, not the
current-byte readout alone.

## Bank analysis

| Checkpoint | memory rank | abstract_u rank | abstract_v rank | deep_p rank | deep_r rank | deep_r half-life | deep_r causal Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.0 final | 6.12 | 5.58 | 5.60 | 2.64 | 3.09 | 41.7 | +0.0018 |
| v1.1-2048 | 6.44 | 6.12 | 5.11 | 2.58 | 3.08 | 35.8 | +0.0016 |
| v1.1-512 | 6.48 | 6.43 | 5.33 | 2.57 | 3.10 | 35.1 | +0.0012 |

The fast memory bank still dominates the readout (+0.133 bits/bit after
v1.1-512). The deep banks remain persistent but weakly causally integrated.
The cumulative environment did not, in 10B bits, convert deep persistence into
deep causal contribution. That is a negative result and should be reported as
such.

### Horizon result

The 512-bit horizon with 4× gradient accumulation is **better than the
2,048-bit horizon at the same optimizer cadence** on this environment:

| Metric | 2,048 | 512 |
| --- | ---: | ---: |
| Cumulative phase-val | 0.8610 | **0.8549** |
| Phase 1 retention | 0.9656 | **0.9311** |
| Clean byte top-1 | 29.2% | **31.3%** |
| Clean space AUC | 0.879 | **0.961** |
| Wall time | 650 s | **589 s** |

This does not prove short horizons are universally better. It says that, for
this 11k-parameter bank model at 12.58M bits/update, four independently
truncated 512-bit gradients are a better developmental signal than one
2,048-bit gradient. It is a concrete update-density result, not a scaling law.

## Update density

The v1.1 runs are still extremely update-sparse: 795 optimizer updates for 10B
bits (12.58M bits/update), versus 5,718 updates in the v1.0 sequential run. The next experiment holds total exposure fixed and changes the number of
parallel lanes (6,144 vs 1,024 vs 512), which changes updates per bit without
changing the corpus. That is the direct test of developmental update density.

## Scheduler and optimizer verification

- **LR schedule.** `_lr` uses `scheduler_bits` or the sum of phase budgets;
  `--max-bits` only stops a run. The v1.1-2048 run's LR at 7.06B bits was
  0.00037 on a 10B cosine, not the minimum.
- **AdamW moments.** The v1.1-2048 checkpoint at 6.05B bits has optimizer step
  6,199 = 5,718 inherited + 481 new. The v1.1-512 run prints
  `optimizer moments loaded: 26 params, step=5718` at startup.
- **Lifetime counters.** v1.1-2048 final: 19,983,237,120 lifetime bits and
  6,512 lifetime updates. v1.1-512 will add its own lifetime counters.
- **State carry.** `Trainer.run` carries `state` and `prev` across windows;
  `tests/test_state_carry.py` verifies that two windows equal one concatenated
  run.
- **Layer presence.** The cumulative builder assigns exact shuffled block
  counts across all eight layers; noise is 50% of blocks throughout.
- **Import warning.** `binarylm/__init__.py` no longer imports `.train`
  eagerly.

## Development calculator (measured)

| Exposure | v1.1-2048 time |
| --- | ---: |
| 10B | 10.8 min (2048) / 9.8 min (512) |
| 50B | 54 min / 49 min |
| 100B | 1.8 h / 1.6 h |
| 500B | 9.0 h / 8.2 h |
| 1T | 18.0 h / 16.4 h |

## Next experiments

1. **Update-density sweep.** 6,144 vs 1,024 vs 512 lanes at matched 2B-bit
   exposure, same corpus, same horizon. This is the direct test of the
   assessment's update-density question.
2. **Relational v1.2.** Add inversion, reversal, composition, passage-pair and
   surface-pair relationships across the five gap bands. The current recurring
   layer is only 0.25% of total bits; v1.2 spends 10% of blocks on relationships
   and increases the payload density of the related configurations.
3. **25B differentiation run** from the best v1.1 checkpoint. Does the deep
   bank causal contribution move after another 15B bits?
4. **Replay ablation.** Mix 5–10% of the sequential phase streams into the
   cumulative stream and measure whether phase-6 retention improves without
   losing the phase 1–4 gains.
