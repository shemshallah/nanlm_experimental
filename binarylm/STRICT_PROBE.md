# Strict held-out probe — correction to v1.7

> **The v1.7 gap-4 result does not survive this probe.** On motifs excluded by
> the global 64-motif training set, the gap-4 first-bit advantage is **−0.249**
> with a 95% CI of [−0.427, −0.058]. The v1.7 held-out control was contaminated
> because the motif subset was regenerated per chunk; across 597 chunks the
> model likely saw all 256 8-bit patterns. See `RESULTS_v1.8.md`.

# Long-gap memory retrieval

Checkpoint: `/data/data/com.termux/files/usr/tmp/opencode/v17check/artifacts/run_copy_novel/final.pt`  
Motif: 8 random bits; 128 paired trials per gap.

| Gap | Same full | Diff full | Full adv. | First-bit adv. | 95% CI (full) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.0652 | 1.1179 | +0.0528 | +0.3128 | [-0.0311, +0.1425] |
| 2 | 1.0111 | 1.0070 | -0.0041 | +0.2468 | [-0.0850, +0.0719] |
| 4 | 0.8582 | 0.9144 | +0.0562 | -0.2492 | [-0.0047, +0.1206] |
| 8 | 0.8242 | 0.8307 | +0.0064 | +0.0100 | [-0.0433, +0.0584] |
