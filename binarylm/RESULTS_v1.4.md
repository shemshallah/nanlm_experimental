# NaNGenesis v1.4 — memory curriculum and persistence arm

v1.4 resolves the v1.3 reporting ambiguity, runs the full 32-bank lattice on the
38,146-update checkpoint, and tests the two obvious routes to long-gap memory:

1. a retrieval curriculum starting with 8-bit and 16-bit motifs at short gaps;
2. a persistence arm that penalizes write-gate activity, allowing the banks to
   hold state for hundreds of bits.

The short answer: **both routes produce a measurable but non-robust effect, and
neither produces reliable long-gap retrieval.** Forcing persistence collapses
dimensionality without creating memory. Selective, content-dependent
preservation is the missing mechanism.

---

## 1. The 19k / 38k discrepancy resolved

The v1.3 text mixed two different checkpoints:

| Checkpoint | Single-bank deep_r ablation Δ | Source |
| --- | ---: | --- |
| 19,073 updates | +0.0070 (bank analysis), +0.0072 (32-lattice) | `run_v12_10b_hd` |
| 38,146 updates | +0.0226 (bank analysis), +0.0219 (32-lattice) | `run_v13_10b_64` |

The full 32-bank lattice has now been run on **both** checkpoints. The v1.3
full-lattice table was the 19k checkpoint; the 38k table is
`BANK_ABLATION_32_v13.md`.

### 38k single-bank ablation (baseline 0.3540 bits/bit)

| Ablated bank | Δ vs baseline |
| --- | ---: |
| memory | **+0.7891** |
| abstract_u | **+0.3145** |
| deep_p | **+0.0899** |
| abstract_v | +0.0624 |
| deep_r | +0.0219 |

### Shapley values and pairwise interactions

| Bank | Shapley Δ |
| --- | ---: |
| memory | +0.3976 |
| abstract_u | −0.1636 |
| abstract_v | −0.0070 |
| deep_p | −0.0041 |
| deep_r | −0.0138 |

The negative Shapley values are important. Single-bank ablation makes each bank
look necessary, but in arbitrary coalitions `abstract_u` and the deep banks are
partly redundant with `memory`; the readout can compensate. This is consistent
with cancellation, not proof of a compositional memory circuit.

Pairwise interaction highlights:

| Pair | Interaction Δ |
| --- | ---: |
| memory + abstract_u | **−0.7905** (strong redundancy) |
| abstract_u + deep_p | −0.1360 |
| memory + deep_p | **+0.0982** (super-additive) |
| memory + deep_r | −0.1048 |
| abstract_u + deep_r | +0.1058 |

The memory–deep_p super-additivity is real, but the memory–abstract_u
redundancy is larger and opposite. The lattice is not a set of independent
registers.

---

## 2. Retrieval curriculum

Synthetic stream: 8-bit and 16-bit motifs, 2–4 repetitions, gaps 0–64,
50% pure-noise blocks in the first version and 25% in the dense version.
1B bits, 4,096 lanes × 64-bit windows, 1,908 updates, starting from the
38,146-update checkpoint.

### Baseline before curriculum

| Motif | Gap 0 advantage | Gap 1+ advantage |
| --- | ---: | ---: |
| 8-bit | **+0.1852** [0.139, 0.236] | ~0 at gaps 1–64 |
| 16-bit | +0.0400 [0.0001, 0.078] | ~0 at gaps 1–64 |

The model can continue an immediately adjacent motif, but it cannot carry even
8 bits across one bit of noise. This is the precise failure point: the
advantage is local continuation, not memory.

### After 1B-bit retrieval curriculum

| Motif | Gap 0 | Gap 1 | Gap 2 | Gap 4 | Gap 8 | Gap 16+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8-bit | +0.0166 | **+0.0345** | **+0.0224** | +0.0116 | −0.0043 | ~0 |
| 16-bit | +0.0097 | +0.0009 | **+0.0114** | **+0.0163** | +0.0060 | ~0 |

The curriculum creates a small positive advantage at gaps 1–4 (some 95% CIs
exclude zero), but destroys the immediate gap-0 copy advantage. It does not
establish reliable retrieval at 8 bits or 16 bits. The effect is real but
fragile.

---

## 3. Persistence arm

We added a write-gate L1 penalty (`--gate-l1 0.2`) on the same retrieval
curriculum. The update is still

```
s_t = (1 - a_t) s_{t-1} + a_t v_t
```

but the penalty pushes `a_t` toward zero, allowing the state to persist.

| Arm | Mean gate range | Half-life range | Effective rank range |
| --- | ---: | ---: | ---: |
| Retrieval, no penalty | 0.103–0.206 | 3.0–6.4 bits | 3.4–4.7 |
| Retrieval + gate L1 | **0.0005–0.0049** | **131–1,490 bits** | **1.1–2.6** |

Persistence works: the banks can now hold state for hundreds to ~1,500 bits.
But dimensionality collapses, and retrieval does not improve:

| Motif | Gap 1 | Gap 4 | Gap 8 |
| --- | ---: | ---: | ---: |
| 8-bit, gate L1 | −0.0257 | −0.0228 | −0.0197 |
| 16-bit, gate L1 | −0.0018 | −0.0075 | +0.0035 |

Forcing the gates closed makes the state persistent but nearly frozen. The
model does not learn what to preserve or how to read it back.

This is the central v1.4 result: **persistence is necessary but not
sufficient.** The missing capability is selective, content-dependent
preservation, not a longer passive decay constant.

---

## 4. What this means

- Update density is still the strongest developmental variable: 19k → 38k
  updates improves every phase and deep-bank causality.
- The full bank lattice shows real but redundant interactions; the hierarchy is
  not five independent registers.
- A short-gap retrieval curriculum can create a small 1–4-bit effect, but not
  robust 8/16-bit retrieval.
- A global gate-sparsity penalty creates long half-lives but collapses
  dimensionality and does not create retrieval.
- The next mechanism must decide **when to write, what to write, and when to
  read** — not merely how slowly to leak.

## 5. Recommended next experiment

A content-dependent write gate is the smallest next step that tests this
without adding a bank:

```
a_t = sigmoid(gate(x_t) + bias_t)
s_t = (1 - a_t) s_{t-1} + a_t v_t
```

with the gate trained on a retrieval curriculum and an explicit copy/read
path. The gate must be able to stay near zero for noise and open for motif
content. A global L1 penalty cannot make that distinction. This is an
architectural change, so it belongs on a separate arm, not the primary
100B-bit lineage.

The primary five-bank lineage should continue toward 100B bits at 38k–76k
updates per 10B, with the honest description that its deep-bank contribution
is local predictive integration, not memory, until a retrieval mechanism is
demonstrated.
