# NaNGenesis v1.6 — retrieval fails even on the easy curriculum

v1.6 is the decisive exposure test. If 3,814 updates on an easy 8-bit,
short-gap curriculum cannot establish retrieval, more bits of the same
curriculum will not fix the architecture.

It cannot. This is an architectural result, not an exposure result.

---

## 1. The 10B retrieval run was stopped at 2B

The 10B retrieval curriculum (8/16-bit motifs, gaps 0–64, 10.55% payload)
started from the 38,146-update checkpoint. By 2B bits:

- training loss was flat at **0.9996 bits/bit**;
- retrieval validation was **1.00096 bits/bit**;
- clean-byte probes had collapsed (space AUC 0.07).

There was no learning trend. Continuing to 10B would have spent another
~12 minutes reproducing chance. The run was stopped.

## 2. The easy curriculum also fails

A much easier corpus was built:

| Property | Value |
| --- | ---: |
| Motif length | 8 bits only |
| Gaps | 0–4 bits |
| Repetitions | 2–4 |
| Payload | **16.87%** of bits |
| Episodes | 7,030,486 |
| Training | 1B bits, 4,096 lanes × 64 bits, **3,814 updates** |
| Start | 38,146-update checkpoint |

This is an extremely forgiving copy task. The result:

| Gap | Full-motif advantage | **First-bit advantage** | First-bit 95% CI |
| ---: | ---: | ---: | ---: |
| 0 | −0.028 | **−0.125** | [−0.193, −0.057] |
| 1 | −0.007 | +0.019 | [−0.051, +0.088] |
| 2 | −0.043 | **−0.083** | [−0.166, −0.001] |
| 4 | −0.002 | +0.023 | [−0.028, +0.075] |
| 8 | −0.005 | +0.035 | [−0.026, +0.104] |
| 16 | +0.017 | −0.008 | [−0.081, +0.065] |

At gap 0 and gap 2 the first-bit advantage is significantly **negative**. The
model does not copy an 8-bit motif across a 2-bit gap after 3,814 updates on
16.87% payload. The easy curriculum did not establish retrieval.

## 3. What this rules out

| Hypothesis | Result |
| --- | --- |
| More exposure would fix retrieval | 2B of the 10B curriculum was flat; easy 1B also failed |
| The curriculum was too sparse | 16.87% payload, 7M episodes, still failed |
| The gaps were too long | Gaps 0–4, still failed |
| The motif was too long | 8 bits, still failed |
| A read gate would expose the memory | Read gates stayed 0.84–0.88 open; no effect |
| A global persistence penalty would create memory | Half-lives 131–1,490 bits, rank collapsed, no retrieval |

The current linear leaky-integrator banks cannot learn selective copy from
next-bit prediction alone, even when the copy is the dominant structure.

## 4. What this means for the architecture

The missing operation is not “retain longer.” It is **selective
write/preserve/read**:

```
write:     w_t = σ(f_θ(h_t, m_{t-1}))
preserve:  m_t = m_{t-1} + w_t ⊙ (v_t − m_{t-1})
read:      r_t = σ(g_φ(h_t, m_t)) ⊙ m_t
```

The gate must distinguish noise from motif content and learn when to expose
the stored configuration. The v1.5 read gates did not become selective; a
global L1 penalty froze the state. Neither is the mechanism.

The next arm should be **metastable or content-gated**, with an explicit
retrieval curriculum and the first-bit metric. More banks (16 fast, 8 mid, 4
long) should be tested only after the selective gate works, because the v1.5
lattice shows that additional banks without selectivity become redundant.

## 5. Primary lineage

The primary five-bank lineage remains at **39.99B bits / 63,732 updates**,
**0.7941** final bits/bit. No new primary run was started in v1.6; the
retrieval result changes the next architectural step, not the primary
checkpoint.

The 100B-bit continuation at 38k updates/10B is still available (~2.4 hours)
once the memory arm has a mechanism worth testing.

## 6. Deliverable

v1.6 includes the stopped 10B retrieval run, the easy-curriculum checkpoint,
first-bit/full-motif tables, and the updated v2 plan. The conclusion is
negative and useful: the bottleneck is selective preservation, not exposure,
curriculum density, motif length, gap length, read gating, or passive
persistence.
