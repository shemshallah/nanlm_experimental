# Byte attention over the binary state

## Motivation

The binary model exposes a 128-dimensional collective state at every bit: a
48-unit GRU hidden plus five 16-unit bank outputs. A byte head that saw only the
**final** state reached 2.216 nats/byte and 0.386 byte accuracy — worse than
simply multiplying the model's eight independent next-bit probabilities
(1.978 nats/byte, 0.482 accuracy).

That comparison isolates the bottleneck. It is not only the size of the state;
it is that one 128-dimensional vector has to compress all preceding bytes. The
fix is to let the byte readout attend over the **sequence of states**, not just
the last one.

## Architecture

At each byte boundary (every 8 bits) we record the 128-d state. A small causal
transformer reads that sequence:

- 2 layers, d = 64, 4 heads, learned positions;
- causal mask, so byte *k* only sees states up to byte *k*;
- history 64–512 bytes, **129k–158k parameters**;
- the binary base (**11,217 parameters**) is frozen unless noted.

Training is next-byte cross-entropy on clean text. The frozen arms use 200M
bits (one arm uses 500M) for 3 epochs. The joint arm adds the byte loss to the
bit objective:

```
loss = bit_BCE + 0.1 * byte_CE
```

with base learning rate 1e-4 for 250M bits × 2 epochs. All generation uses
byte-level top-p with 4-byte no-repeat blocking; no greedy decoding.

## Readout accuracy

Full 4M-bit held-out text, one prediction per byte:

| Readout | History | Byte CE | Byte top-1 | Base bit BPB |
| --- | ---: | ---: | ---: | ---: |
| Bit-product, g512 | 64 B | 1.9775 | 0.4819 | 0.2514 |
| Bit-product, v16 | 64 B | 1.9797 | 0.4815 | 0.2517 |
| Single-state head | 1 state | 2.216 | 0.386 | — |
| Attention, g512, 200M | 128 B | 1.6500 | 0.5286 | 0.2514 |
| Attention, g512, 500M | 128 B | 1.6739 | 0.5205 | 0.2514 |
| Attention, v16 | 128 B | 1.6228 | 0.5335 | 0.2517 |
| Attention, g512 | 256 B | 1.6123 | 0.5372 | 0.2445\* |
| Attention, g512 | 512 B | 1.5804 | 0.5449 | 0.2410\* |
| Joint attention, g512 | 64 B | **1.5337** | **0.5574** | 0.2508 |

\* BPB measured at the longer evaluation window (2048 or 4096 bits), so it is
lower for reasons unrelated to the head.

Attention over state history beats the independent-bit composition decoder by
about **5 points** of byte top-1 and **0.33–0.40 nats/byte**. Longer history
keeps helping, with diminishing returns: 0.5286 → 0.5372 → 0.5449 for 128 → 256
→ 512 bytes. The joint arm is best overall and needs only 64 bytes of history.

The extra 70B primary bits help the readout slightly (0.5286 → 0.5335 at the
same history), but far less than adding state history. This is consistent with
the primary lineage's plateau: the 70B model is a better bit predictor, not a
qualitatively different state.

## Local composition

Word n-gram hit rate against a 500k-token reference corpus, matched prompts and
temperature 0.3:

| Decoder | 2-gram | 3-gram | 4-gram |
| --- | ---: | ---: | ---: |
| Bit-product, genmix512 | 0.747 | 0.161 | 0.042 |
| Bit-product, genmix256 | 0.683 | 0.317 | 0.042 |
| Bit-product, v16 | 0.496 | 0.224 | 0.000 |
| Single-state head | 0.167 | 0.042 | 0.000 |
| Attention 128 B, g512 | 0.743 | 0.199 | 0.048 |
| Attention 128 B, v16 | 0.668 | 0.225 | 0.033 |
| Attention 256 B | 0.435 | 0.238 | 0.048 |
| Attention 512 B | 0.627 | 0.190 | 0.000 |
| Joint attention, 64 B | **0.753** | **0.397** | 0.030 |

The joint arm has the best local composition: its 3-gram hit rate is 0.397,
well above the bit decoders (0.16–0.32) and the frozen attention arms
(0.08–0.24). But every arm sits at 0.00–0.05 on 4-grams. The gain is phrase-
and clause-level, not long-range planning.

Representative samples at temperature 0.3:

- Joint, `The ` → `state for the continues of this producti`
- Joint, `In the beginning, ` → `and I was to her and, I said too my face`
- Joint, `Memory is ` → `a more to be interactions of the back of`
- Attention 512 B, `The ` → `state for the string of this constructio`
- Attention 512 B, `The theory of ` → `the pool theory that this become through`
- Primary 70B attention, `The theory of ` → `the proposed theory of this because in t`
- Single-state head, `Memory is ` → `angredereleding Honderintenconding`

## The joint-training tradeoff

Joint training is not a free improvement to the binary model. It moves
information around:

- byte readout improves to **0.5574** (best) with only 64 bytes of history;
- clean-text bit BPB at window 1024 is unchanged: **0.2508** vs 0.2514;
- the base's own bit-product byte accuracy *falls*: 0.4534 vs 0.4819. The
  independent bit marginals become slightly worse even though the state becomes
  more byte-readable. The attention head can extract the difference; the
  product decoder cannot.
- on the single drift passage, free-running bit accuracy rises 0.595 → 0.655,
  while teacher-forced BPB rises 0.106 → 0.129. The passage is a small,
  corpus-dependent sample; the controlled 4M-bit validation BPB is flat.

So the joint arm is a **generation-oriented text arm**, not a continuation of
the primary mixed-corpus lineage. It should be kept separate from the primary
five-bank line.

## What this says about 11k parameters

The base still has 11,217 weights; the attention heads add 129k–158k. Adding
parameters alone did not create language: the 25k single-state head is the
worst readout in the table. What helped was:

1. giving the readout access to the **state sequence** rather than one vector;
2. training the state (joint arm) to expose byte-level information;
3. longer state history, with diminishing returns.

Even then, the gains are local. Three-gram composition improves materially;
four-gram composition does not. The model remains a small stateful statistical
program with a large runtime state and a large structured stream. Its apparent
capability beyond 11k weights comes from state, context, compute and data — not
from hidden parameter capacity, and not from the readout head.

## Files

- `binarylm/byteattn.py` — causal state-sequence head.
- `scripts/train_byteattn.py` — frozen and joint training.
- `scripts/eval_byteattn.py` — full-validation byte CE/accuracy and bit BPB.
- `scripts/byte_baseline.py` — independent-bit product baseline.
- `scripts/generate_byteattn.py` — top-p generation, no greedy decoding.
- `scripts/ngram_coherence.py` — word n-gram composition metric.
