# NaNGenesis v1.5 — first-bit retrieval, read gates, and the persistence trap

v1.5 corrects the update-count report, separates first-bit retrieval from
full-motif continuation, and tests the smallest version of the assessment's
write/preserve/read proposal.

The result is consistent with v1.4: the system can build a rich local
computational hierarchy, but it still cannot selectively preserve information
across noise.

---

## 1. Update-count correction

The retrieval fine-tune was **not** 1,908 updates. It was 3,814:

```
1,000,000,000 bits / (4,096 lanes × 64 bits) = 3,814.7 updates
```

The reports confirm `updates=3814`, `grad_accum=1`. The 1,908 figure belongs to
`run_v12_1b_hd`, which used 4,096 lanes × **128** bits:

```
1,000,000,000 / (4,096 × 128) = 1,907.3 updates
```

There was no hidden gradient accumulation. The two arms simply used different
window sizes.

---

## 2. The 38,146-update bank lattice

Baseline: **0.3540 bits/bit**. Single-bank ablation:

| Ablated bank | Δ vs baseline |
| --- | ---: |
| memory | **+0.7891** |
| abstract_u | **+0.3145** |
| deep_p | **+0.0899** |
| abstract_v | +0.0624 |
| deep_r | +0.0219 |

Shapley values:

| Bank | Shapley Δ |
| --- | ---: |
| memory | +0.3976 |
| abstract_u | **−0.1636** |
| abstract_v | −0.0070 |
| deep_p | −0.0041 |
| deep_r | −0.0138 |

Pairwise interaction highlights:

| Pair | Interaction Δ |
| --- | ---: |
| memory + abstract_u | **−0.7905** (redundancy) |
| memory + deep_p | **+0.0982** (super-additive) |
| abstract_u + deep_p | −0.1360 |
| memory + deep_r | −0.1048 |
| abstract_u + deep_r | +0.1058 |

The individual-necessity and coalition-redundancy results are both true. The
banks are co-adapted; they are not five independent registers.

---

## 3. Retrieval: first bit vs complete motif

Oracle calibration: perfect memory gives a full-motif advantage of **1.0**
bits/bit and a first-bit advantage of **1.0**; a marginal predictor gives
**0.0**. The model is nowhere near the oracle.

### Baseline, 38,146-update checkpoint, 8-bit motifs

| Gap | Full-motif advantage | First-bit advantage | First-bit 95% CI |
| ---: | ---: | ---: | ---: |
| 0 | **+0.185** | **+0.202** | [+0.055, +0.383] |
| 1 | −0.005 | −0.092 | [−0.238, +0.043] |
| 2 | −0.017 | **−0.156** | [−0.334, −0.004] |
| 4 | +0.002 | +0.041 | [−0.079, +0.172] |
| 8 | +0.012 | −0.068 | [−0.174, +0.034] |
| 16 | −0.007 | +0.001 | [−0.160, +0.178] |
| 32 | −0.000 | +0.018 | [−0.073, +0.107] |
| 64 | +0.012 | +0.002 | [−0.089, +0.075] |

The gap-0 advantage is local continuation. At gap 2 the first-bit advantage is
significantly **negative**. There is no retrieval after one bit of noise.

### Baseline, 16-bit motifs

| Gap | Full advantage | First-bit advantage |
| ---: | ---: | ---: |
| 0 | +0.040 | +0.023 |
| 1 | +0.008 | +0.055 |
| 2 | +0.003 | −0.030 |
| 4 | −0.008 | **−0.167** |
| 8 | −0.007 | +0.053 |
| 16+ | ≈0 | inconsistent |

Again, no significant first-bit retrieval.

### After the retrieval curriculum and read-gate arm

The curriculum creates small full-motif effects at gaps 1–4:

| Arm | 8-bit gap-1 full | 8-bit gap-1 first | 16-bit gap-4 full | 16-bit gap-4 first |
| --- | ---: | ---: | ---: | ---: |
| Curriculum | +0.035 | +0.059 | +0.016 | +0.030 |
| Read gates | +0.023 | +0.059 | +0.018 | +0.030 |

The full-motif effects are positive, but the first-bit confidence intervals
cross zero in every case. The late bits of the motif can be predicted from the
early bits once the continuation has started; the first bit is the real memory
test, and it is not reliably recovered.

---

## 4. Read gates did not become selective

The independent read-gate arm adds 1,360 parameters (12,577 total). After 1B
bits of retrieval curriculum, the gates stayed mostly open:

| Bank | Mean read gate |
| --- | ---: |
| memory | 0.875 |
| abstract_u | 0.871 |
| abstract_v | 0.870 |
| deep_p | 0.842 (min 0.34) |
| deep_r | 0.875 |

A separate read gate is not enough. The gate must learn *when* to open for
content, and the current training signal does not teach that.

---

## 5. The persistence trap

The gate-L1 arm gives the cleanest negative result:

| Arm | Mean gate | Half-life | Effective rank | 8-bit gap-1 first-bit |
| --- | ---: | ---: | ---: | ---: |
| No penalty | 0.103–0.206 | 3–6 bits | 3.4–4.7 | +0.059 (CI crosses 0) |
| Gate L1 | 0.0005–0.0049 | 131–1,490 bits | 1.1–2.6 | −0.026 |

Global persistence is achievable, but it freezes the state and collapses
representational diversity. It does not create selective memory.

---

## 6. Interpretation

Four properties are now experimentally separated:

| Property | Status |
| --- | --- |
| Mathematical dimensionality | develops with training |
| Functional bank integration | demonstrated |
| Persistent internal configurations | achievable |
| Selective information preservation | **unsolved** |

The model can maintain a mathematical state without maintaining useful
information. The next mechanism must decide **when to write, what to write, and
when to read**, not merely how slowly to leak.

## 7. Next arms

The assessment's proposed arms remain the right next step:

| Arm | Mechanism |
| --- | --- |
| Control | existing five-bank dynamics |
| A | independent read and write gates (tested; insufficient alone) |
| B | content-dependent selective retention |
| C | metastable recurrent configurations |
| D | complementary fast and persistent dynamics |

A layered bank proposal — 16 fast, 8 mid, 4 long-term — is a separate
architectural arm. It should be tested against the 11,217-parameter baseline at
matched exposure before it is folded into the primary lineage.

The primary five-bank lineage is at **39.99B bits / 63,732 updates** and can
continue toward 100B bits at 38k–76k updates per 10B while the memory arms are
investigated separately.

## 8. Deliverable

The v1.5 zip contains the corrected retrieval reports, first-bit/full-motif
tables, oracle calibration, read-gate checkpoint, persistence-arm checkpoint,
38k bank lattice, Shapley and interaction matrices, and all previous arms.
