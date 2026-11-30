# NaNGenesis v1.3 — bank ablation and long-gap retrieval

v1.3 takes the v1.2 19,073-update checkpoint as the primary continuation
candidate and asks two questions the aggregate loss cannot answer:

1. Do all five banks actually contribute, and how do they interact?
2. Does the model retrieve a specific bit configuration across a long noise
   gap, or is its improved deep-bank contribution only local predictive
   dependence?

It also benchmarks the next update-density configuration: 4,096 lanes × 64-bit
windows, 38,146 updates per 10B bits.

## 1. All 32 bank ablations

Checkpoint: `run_v12_10b_hd/final.pt` (19,073 updates). Baseline: **0.3713
bits/bit** on 8.4M held-out bits.

### Single-bank readout ablation

| Ablated bank | bits/bit | Δ vs baseline |
| --- | ---: | ---: |
| memory | 0.8964 | **+0.5251** |
| abstract_u | 0.5608 | **+0.1895** |
| deep_p | 0.4189 | **+0.0476** |
| abstract_v | 0.3854 | +0.0141 |
| deep_r | 0.3785 | +0.0072 |

### Marginal contribution with all other banks ablated

| Bank | Marginal Δ |
| --- | ---: |
| abstract_u | +0.3914 |
| deep_p | +0.0498 |
| abstract_v | +0.0326 |
| memory | +0.0233 |
| deep_r | +0.0180 |

Every bank has a positive marginal contribution. The largest interaction is
**memory + deep_p**: ablating both together costs +0.6644 bits/bit, far more
than either alone. That super-additivity is evidence of a functional circuit,
not five independent readout channels.

Full table: `BANK_ABLATION_32.md`.

## 2. Long-gap memory retrieval

Probe: plant a 64-bit random motif, fill the gap with random bits, then ask
the model to predict the same motif again. Control: identical prefix and gap,
different motif. Advantage = control loss − repeat loss.

| Gap (bits) | Same motif bits/bit | Different motif | Advantage | 95% CI |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.7151 | 0.7210 | +0.0059 | [−0.0005, +0.0130] |
| 32 | 0.7208 | 0.7164 | −0.0045 | [−0.0119, +0.0028] |
| 128 | 0.7040 | 0.7012 | −0.0028 | [−0.0075, +0.0012] |
| 512 | 0.6931 | 0.6936 | +0.0005 | [−0.0009, +0.0018] |
| 2,048 | 0.6934 | 0.6926 | −0.0008 | [−0.0018, +0.0002] |
| 8,192 | 0.6938 | 0.6930 | −0.0008 | [−0.0018, +0.0002] |
| 16,384 | 0.6934 | 0.6936 | +0.0002 | [−0.0006, +0.0009] |
| 32,768 | 0.6951 | 0.6935 | −0.0016 | [−0.0036, −0.0003] |

**There is no retrieval advantage at any tested gap.** The model does not carry
an arbitrary 64-bit motif across 32 bits of noise, let alone 32,768. The
improved deep-bank causal contribution is local predictive dependence, not
long-distance retrieval. This is a negative result and should not be rounded
up into a memory claim.

The bank half-lives in the 19,073-update checkpoint are 4.5–9.6 bits. A 32k
gap is thousands of half-lives. The architecture has no explicit mechanism to
hold a 64-bit pattern for that duration; the recurring layer only gives it
1.51% of total bits to learn from.

Full table: `MEMORY_RETRIEVAL.md`.

## 3. 64-bit update-density run

`run_v13_10b_64` continues from the 19,073-update checkpoint for 10B bits at
4,096 lanes × 64-bit windows: **38,146 updates**, ~11.9 Mbit/s, ~14 minutes.
This is the assessment's suggested next point. Results will be filled in when
the run completes.

Result:

| Updates / 10B | Horizon | Final loss | Phase 1 val | Phase 6 val | Deep_p causal | Deep_r causal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 19,073 | 128 | 0.8000 | 0.8973 | 0.7360 | +0.0476 | +0.0070 |
| **38,146** | **64** | **0.7941** | **0.8908** | **0.7285** | **+0.0893** | **+0.0226** |

The 64-bit configuration improves every phase again and nearly doubles the
deep-bank causal contribution. It finishes in 859.7 s (11.63 Mbit/s), 14.3
minutes for 10B bits. The 64-bit horizon does not damage the hierarchy at this
update density; it helps.

Bank geometry at 38,146 updates:

| Bank | Effective rank | Half-life (bits) | Causal Δ |
| --- | ---: | ---: | ---: |
| memory | 8.10 | 4.38 | +0.7924 |
| abstract_u | 7.10 | 4.79 | +0.3127 |
| abstract_v | 7.87 | 4.30 | +0.0625 |
| deep_p | 6.14 | 4.67 | +0.0893 |
| deep_r | 5.32 | 5.89 | +0.0226 |

The deep banks are now fast, high-dimensional, and causally significant. The
tradeoff is explicit: shorter horizons produce shorter half-lives, but at this
update density the system uses the extra updates to build a more distributed
state rather than a longer-leaking one.

The passport is 39.99B lifetime bits and 63,732 lifetime updates. The next
configuration (2,048 lanes × 64 bits, 76,293 updates per 10B) is the next point
on the update-density curve; at 6.2 Mbit/s it would take ~27 minutes.

## 3b. Relational density sweep

We built five matched 1B-bit corpora with the relational layer varied while
keeping 50% pure-noise blocks. The measured relational payload is:

| Variant | Relational block share | Relational bits / total | Total payload |
| --- | ---: | ---: | ---: |
| Control (`cumulative_v2`) | 10% | 1.51% | 36.25% |
| A (`cum_a`) | 20% | **3.02%** | 26.22% |
| B (`cum_b`) | 40% | **5.91%** | 13.83% |
| C (`cum_c`) | 45% | **6.63%** | 10.87% |
| B shuffled (`cum_b_shuf`) | 40% | **5.87%** | 13.78% |

The 3% and 6% targets are matched. The proposed 12% target is not reachable
with 50% pure-noise blocks and the current relational payload density; 6.63%
is the maximum under that constraint. A denser relational unit (longer motifs,
shorter gaps) would be required for 12%.

All five variants start from the same 19,073-update checkpoint, use 4,096
lanes × 128-bit windows, 1B bits, and 1,908 updates. The shuffled control
preserves relationship type, length, gap, and marginal payload statistics but
replaces the related second item with an unrelated item of the same type.

Results will be added after the sweep completes.

## 4. What this changes

The v1.2 result is real: update density and relational structure improve
retention and make the deep banks causally relevant. But the retrieval probe
shows that causal relevance is not the same as memory. The next architectural
question is no longer "do the deep banks matter?" — they do. It is "what
mechanism would let them hold a configuration across 32,768 bits?" That is a
different problem, and it may not be solved by more updates alone.

## 5. Next experiments

- Finish the 64-bit run and compare 19,073 vs 38,146 updates.
- Relational density sweep: 3%, 6%, 12% relational bits plus a shuffled 6%
  control that preserves local statistics but destroys the long-distance
  relationship.
- A retrieval curriculum: plant the motif, then progressively extend the gap
  during training, with a loss that rewards the repeat. This is the only way
  to tell whether the architecture can learn retrieval at all.
- Do not add banks or parameters until the retrieval question is answered.
