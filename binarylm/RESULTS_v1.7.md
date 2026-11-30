> **Correction (v1.8):** the novel-motif control was contaminated. The motif
> subset was regenerated per chunk, so the 64-training-motif exclusion was not
> global. A strict probe with a global 64-motif set gives a **negative** gap-4
> first-bit advantage (−0.249, CI [−0.427, −0.058]). The v1.7 gap-4 result is
> not confirmed. See `RESULTS_v1.8.md` and `STRICT_PROBE.md`.

# NaNGenesis v1.7 — a narrow, gap-specific copy effect

v1.7 implements the smallest selective-read mechanism from the v2 plan: a
content/positional **copy-attention head** over the recent raw-bit buffer,
trained only by next-bit prediction. It produces the first positive first-bit
retrieval result in the series — but only at the delay it was trained on.

This is progress, and it is also a clear warning: a copy head can memorize a
delay without learning content-addressable memory.

---

## 1. Mechanism

Added to the model:

```
query   q_t = W_q z_t
keys    k_n = bit_n · k + p_n
scores  s_{t,n} = q_t · k_n
copy    c_t = Σ_n softmax(s_{t,n}) · bit_n
logit   z_t + scale · gate(z_t) · c_t
```

- Buffer: the last 64 raw input bits.
- `p_n` is a learned relative-position key.
- `gate(z_t)` can suppress copying.
- Parameters added: **1,874** (13,091 total).
- Start: 38,146-update checkpoint; fresh optimizer for the new parameters.
- Training: easy 8-bit retrieval curriculum, gaps 0–4, 16.87% payload,
  1B bits, 3,814 updates.
- Objective: next-bit prediction only.

## 2. All-motif result (256 trials)

| Gap | Full-motif advantage | **First-bit advantage** | First-bit 95% CI |
| ---: | ---: | ---: | ---: |
| 0 | −0.009 | +0.079 | [−0.121, +0.269] |
| 1 | +0.022 | −0.020 | [−0.213, +0.178] |
| 2 | +0.075 | +0.174 | [−0.003, +0.366] |
| 4 | **+0.050** | **+0.187** | **[+0.034, +0.344]** |
| 8 | −0.017 | +0.011 | [−0.114, +0.134] |
| 16 | −0.002 | +0.026 | [−0.062, +0.118] |
| 32 | −0.016 | +0.024 | [−0.033, +0.079] |

The gap-4 first-bit advantage is significant. This is the first positive
first-bit retrieval result in the series.

## 3. Novel-motif control

To test memorization, a second curriculum trained on only **64 of the 256**
8-bit motifs. The probe still used 256 random motifs, so most were unseen.

| Gap | Full-motif advantage | First-bit advantage | First-bit 95% CI |
| ---: | ---: | ---: | ---: |
| 2 | **+0.078** | +0.136 | [−0.039, +0.318] |
| 4 | **+0.053** | **+0.193** | **[+0.046, +0.341]** |
| 8 | −0.016 | +0.049 | [−0.067, +0.164] |
| 16 | +0.010 | +0.078 | [−0.002, +0.165] |

The gap-4 effect survives on unseen motifs. The copy head is not merely
memorizing the 64 training patterns; it copies an unseen 8-bit motif's first
bit after a 4-bit gap.

## 4. Unseen-gap control

The training gaps were 0–4. We probed gaps 3, 5, 6, 7, 10, and 12:

| Gap | First-bit advantage | 95% CI |
| ---: | ---: | ---: |
| 3 | −0.034 | [−0.201, +0.127] |
| 5 | **−0.122** | [−0.267, +0.038] |
| 6 | −0.041 | [−0.179, +0.103] |
| 7 | −0.054 | [−0.185, +0.083] |
| 10 | +0.039 | [−0.058, +0.144] |
| 12 | +0.041 | [−0.052, +0.133] |

There is no positive effect at the unseen delays; gap 5 is negative. The head
learned a **delay-specific positional copy**, not a gap-invariant memory.

## 5. Interpretation

This is the first evidence that a small selective-read mechanism can copy an
unseen 8-bit motif across a short gap. But the mechanism is not yet
content-addressable:

- it works at the trained delay (4 bits);
- it fails at adjacent delays (3, 5, 6, 7);
- it fails at longer gaps (8+).

The learned relative-position key `p_n` is the likely culprit. It lets the
head learn “attend to position 4,” not “find the earlier occurrence of this
motif.” A gap-invariant mechanism needs keys built from the motif content or a
query that encodes the motif, not a fixed buffer offset.

## 6. What to do next

1. Replace the positional key with a **content key** (local bit pattern or a
   learned motif embedding) and train with randomized gaps.
2. Require the first-bit advantage at gaps 0–16 with unseen motifs; only then
   extend to 64, 512, 4,096, and 32,768.
3. Keep the copy head on a separate arm until it generalizes; the primary
   five-bank lineage remains at **39.99B bits / 63,732 updates**.
4. Do not add the layered 16/8/4 bank stack yet. The copy result shows that a
   selective read path can be added cheaply; the next question is whether it
   can be made gap-invariant.

## 7. Deliverable

v1.7 includes the copy-attention checkpoints, all-motif and novel-motif
probes, unseen-gap controls, and the updated v2 plan. The result is a narrow
positive: selective copy exists, but only at the trained delay.
