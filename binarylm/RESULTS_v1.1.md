# v1.1 — cumulative retention and horizon ablation

This is the first test of the assessment's central recommendation: keep every
environmental layer present, give the deep banks long-range dependencies, and
continue development from the v1.0 checkpoint rather than starting over.

## Runs

| Run | Environment | Horizon | Bits/update | Updates | Inherited |
| --- | --- | ---: | ---: | ---: | --- |
| `v1.0` | six sequential phases | 128–512 | 1.0–12.6M | 5,718 | fresh |
| `v1.1-2048` | one cumulative stream | 2,048 | 12.58M | 794 | v1.0 final |
| `v1.1-512` | one cumulative stream | 512 | 12.58M (4×512 accumulation) | 794 | v1.0 final |

Both v1.1 runs use the same 10B cumulative file, the same 6,144 lanes, the
same optimizer cadence (one update per 12.58M bits), and the same inherited
AdamW moments. The only intended difference is the gradient horizon.

## Retention matrix

Each checkpoint is scored on every held-out phase validation stream. Lower is
better. The v1.1-512 column will be filled when that run completes.

| Checkpoint | phase1 | phase2 | phase3 | phase4 | phase5 | phase6 | cumulative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.0 final | 0.9991 | 0.8644 | 0.8559 | 0.8842 | 0.7581 | 0.7567 | — |
| v1.1-2048 | 0.9656 | 0.8331 | 0.8337 | 0.8491 | 0.7496 | 0.7642 | 0.8610 |
| v1.1-512 | pending | pending | pending | pending | pending | pending | pending |

The cumulative run improves every earlier phase relative to the sequential
final (phase 1 0.999 → 0.966; phase 2 0.864 → 0.833; phase 3 0.856 → 0.834;
phase 4 0.884 → 0.849; phase 5 0.758 → 0.750), at a small cost on phase 6
(0.757 → 0.764). That is the retention effect the cumulative environment was
designed to produce.

## Internal alphabet

| Checkpoint | Current byte (256) | Current letter+space | Next byte (256) | Cluster NMI | Effective rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1.0 final | 0.8542 | 0.9342 | 0.2575 | 0.5047 | 12.42 |
| v1.1-2048 | 0.8554 | 0.9342 | 0.2592 | 0.4958 | 12.28 |
| v1.1-512 | pending | pending | pending | pending | pending |

The internal byte code is preserved rather than improved. The cumulative
environment did not enlarge the linearly decodable alphabet in 10B bits.

## Bank analysis

| Checkpoint | memory rank | abstract_u rank | abstract_v rank | deep_p rank | deep_r rank | deep_r half-life | deep_r causal Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1.0 final | 6.12 | 5.58 | 5.60 | 2.64 | 3.09 | 41.7 | +0.0018 |
| v1.1-2048 | 6.44 | 6.12 | 5.11 | 2.58 | 3.08 | 35.8 | +0.0016 |
| v1.1-512 | pending | pending | pending | pending | pending | pending | pending |

The fast memory bank still dominates the readout (+0.131 bits/bit after
v1.1-2048). The deep banks remain persistent but weakly causally integrated.
The cumulative environment did not, in 10B bits, convert deep persistence into
deep causal contribution. That is a negative result and should be reported as
such.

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
| 10B | 10.8 min |
| 50B | 54 min |
| 100B | 1.8 h |
| 500B | 9.0 h |
| 1T | 18.0 h |

## Next experiments

1. **25B differentiation run** from the v1.1-2048 checkpoint. Does the deep
   bank causal contribution move after another 15B bits?
2. **Longer recurrence pressure.** Increase the recurring layer's payload
   density while keeping the 50% noise scenes. The current recurring layer is
   only 0.25% of total bits; it may be too sparse to train the deepest bank.
3. **Replay ablation.** Mix 5–10% of the sequential phase streams into the
   cumulative stream and measure whether phase-6 retention improves without
   losing the phase 1–4 gains.
4. **Horizon sweep at fixed cadence.** 512, 1,024, 2,048, 4,096; the 512-vs-2048
   pair is only the first point.
