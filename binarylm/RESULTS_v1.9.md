# NaNGenesis v1.9 — clean held-out copy effect across six seeds

> **Correction (v1.10).** All six runs used the same model initialization seed
> (`--seed 1234`). What varied was the motif set and the corpus/noise stream,
> not the copy-head initialization. The correct description is "six
> corpus/motif draws with one fixed initialization." See
> [`ANALYSIS_v1.9.md`](ANALYSIS_v1.9.md) for seed-level intervals, sign tests,
> leave-one-out analysis, and the gap-8 labeling clarification.

v1.9 reruns the copy-attention arm with a **global 64-motif set** and probes
only the **192 held-out 8-bit motifs**. This is the strict test that v1.7
lacked and v1.8 demanded.

The result is real but corpus/motif-sensitive:

- the **full-motif gap-4 effect** is positive and significant in all six seeds;
- the **first-bit gap-4 effect** is significant in four of six seeds;
- one seed shows broad first-bit retrieval across gaps 3–16;
- shuffled-prefix controls confirm the model uses the matching motif content.

---

## 1. Setup

| Property | Value |
| --- | --- |
| Corpus | `retrieval_global64`, global 64 of 256 8-bit motifs |
| Motif seed | one per seed (see `SEED_MOTIF_SETS.json`) |
| Gaps | 0–4 training |
| Payload | 16.87% |
| Training | 1B bits, 4,096 lanes × 64 bits, 3,814 updates |
| Start | 38,146-update checkpoint |
| Model | copy-attention head, 13,091 parameters |
| Probe | 192 held-out motifs, 1,024 trials per gap |

## 2. Multi-seed gap-4 and gap-8 results

First-bit advantage (bits/bit) with 95% CI:

| Seed | Motif seed | Gap 4 | Gap 8 |
| --- | ---: | ---: | ---: |
| 1 | 12345 | **+0.1035** [0.0587, 0.1452] | +0.0116 [−0.0256, 0.0505] |
| 2 | 54321 | **+0.4637** [0.3816, 0.5353] | **+0.0757** [0.0057, 0.1449] |
| 3 | 99999 | **+0.0814** [0.0575, 0.1057] | **+0.0669** [0.0497, 0.0837] |
| 4 | 77777 | +0.0249 [−0.0101, 0.0621] | −0.0254 [−0.0565, 0.0042] |
| 5 | 11111 | **+0.1613** [0.0493, 0.2667] | +0.0729 [−0.0087, 0.1487] |
| 6 | 22222 | +0.0077 [−0.0220, 0.0344] | −0.0024 [−0.0274, 0.0216] |

Full-motif advantage at gap 4 is positive and significant in **all six seeds**:

| Seed | Full-motif gap 4 |
| --- | ---: |
| 1 | +0.1630 [0.1496, 0.1758] |
| 2 | +0.4890 [0.4658, 0.5105] |
| 3 | +0.0633 [0.0569, 0.0696] |
| 4 | +0.0309 [0.0202, 0.0420] |
| 5 | +0.1057 [0.0743, 0.1368] |
| 6 | +0.0615 [0.0538, 0.0700] |

The full-motif effect is robust. The first-bit effect is the harder test and is
corpus/motif-dependent.

## 3. Seed 3 generalizes across gaps

Seed 3 was probed at unseen gaps with 1,024 held-out trials:

| Gap | First-bit advantage | 95% CI |
| ---: | ---: | ---: |
| 3 | +0.1063 | [0.0812, 0.1301] |
| 5 | +0.0712 | [0.0497, 0.0929] |
| 6 | +0.0742 | [0.0577, 0.0923] |
| 7 | +0.0607 | [0.0392, 0.0800] |
| 8 | +0.0669 | [0.0497, 0.0837] |
| 10 | +0.0520 | [0.0351, 0.0669] |
| 12 | +0.0428 | [0.0281, 0.0571] |
| 16 | +0.0377 | [0.0223, 0.0540] |

This is the first clean evidence of **short-gap generalization** in the
series: the head retrieves an 8-bit motif across gaps it was not trained on,
with the effect decaying as the gap grows.

## 4. Shuffled-prefix control

The probe now includes a third condition: the same target motif, preceded by a
**shuffled prefix motif** (same bits, different order). If the model uses the
matching prefix content, the correct prefix should beat the shuffled one.

| Seed | Gap | Correct vs shuffled, first bit | 95% CI |
| --- | ---: | ---: | ---: |
| 3 | 4 | **+0.1142** | [0.0868, 0.1415] |
| 3 | 8 | **+0.0250** | [0.0071, 0.0439] |
| 5 | 4 | **+0.0602** | [0.0318, 0.0942] |
| 5 | 8 | **+0.0561** | [0.0278, 0.0853] |

The correct prefix beats the shuffled prefix. The effect is content-dependent,
not a generic delay-line bias.

## 5. What is established

| Claim | Status |
| --- | --- |
| Global held-out motif control | fixed and used |
| Gap-4 full-motif effect | positive in 6/6 seeds |
| Gap-4 first-bit effect | positive in 4/6 seeds |
| Gap-8 first-bit effect | positive in 2/6 seeds |
| Broad 3–16 gap retrieval | seed 3 only |
| Content dependence (shuffled control) | confirmed in seeds 3 and 5 |
| Seed robustness | **not yet** |

The result is a real short-gap copy capability, but it is corpus/motif-sensitive.
Initialization sensitivity has not yet been measured: all six runs shared one
initialization. It is not yet a universal memory mechanism.

## 6. What to do next

1. Reduce seed variance: longer training, multiple restarts, or averaging the
   copy head across seeds.
2. Replace the learned relative-position key with a content key; seed 3 already
   generalizes, which suggests a content path is emerging.
3. Test 16-bit and 32-bit motifs on the strong seeds.
4. Increase the buffer from 64 to 128/256 bits only after the 8-bit case is
   stable across seeds.
5. Integrate the bank states into the copy query:
   `q_t = Σ W_k m_t^(k) + W_h h_t`.
6. Continue the primary five-bank lineage at 39.99B bits; the copy head remains
   a separate arm.

## 7. Deliverable

v1.9 includes all six seed checkpoints, strict held-out probe JSON/MD, the
seed-3 unseen-gap table, shuffled-prefix controls, seed motif manifests, and
the corrected global-motif builder.
