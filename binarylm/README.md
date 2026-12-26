# NaNGenesis — current native development (v3.41)

> **Canonical-free unified SSCF (current):** one single-weight bit-first model
> fed by bytes through one corpus->bits ingestion path, trained from noise
> through a mirroring warmup and then on normal corpus bits, lives in
> [`bitfirst_unified.py`](bitfirst_unified.py) with trainer
> [`scripts/train_bitfirst_unified.py`](../scripts/train_bitfirst_unified.py),
> evaluator [`scripts/eval_bitfirst_unified.py`](../scripts/eval_bitfirst_unified.py),
> and documentation [`SSCF_EXTERNAL_BYTE.md`](SSCF_EXTERNAL_BYTE.md).  It has no
> canonical branch, no transformer, no external pretrained weights, and fresh
> self-contained transformer-free NoTokenLM/ByTeLM feeders that feed the bit
> core only through a core-conditioned orthogonal residual with distributed
> sparse context memory, expanded 40-channel causal retrieval/count-local
> online context mixing, and causal bit-time temporal retrieval fusion;
> everything is one `sscf-bitfirst-unified-v5` 237.4M-parameter weight set
> (dead fusion hash memory pruned; ultra long-context temporal memory branch
> active). Current promoted true train-calib result:
> **1.318030 bits/byte** (honest gap +0.318030 to sub-1.0; the old ~0.94/0.91
> external-hybrid panel numbers relied on prohibited/lost ~520M pretrained
> external weights, canonical residue, and cached panel warm features).
> See `SSCF_EXTERNAL_BYTE.md` for full evidence and A6000-only scaling notes.

The promoted research entry point is [NaNGenesis v3.41](research/v3.22/README_v341.md): native raw-bit prediction at 50M and 128M, with resonant associative memory, signed prediction, aligned feedback, categorical residuals and learned episodic retrieval. CPU continuation and exact restart are verified; GPU acceptance is pending. See the linked guide for the Kaggle trainer and evidence. The historical v1.x GPU work below is a separate earlier lineage, not the current architecture.

---

# BinaryLM GPU — NaNGenesis v1.0

A GPU edition of the NaNGenesis binary language-model experiment. The learner
sees **only a binary stream**: no tokenizer, no word boundaries, no source
labels, no offsets. Five linear memory banks and a small GRU learn next-bit
prediction from a deliberately noisy, phase-shifted corpus.

This repository is the starting point for the **10B-bit saturation run** on a
single NVIDIA RTX PRO 6000 Blackwell (97 GB). The CPU v0.27 lineage stopped at
1.0B bits; this edition keeps the same model scale (11,217 parameters, 128
state dimensions) and replaces the sequential CPU scan with a parallel GPU
scan.

---

## What changed from v0.27

| Area | v0.27 (CPU) | v1.0 (GPU) |
| --- | --- | --- |
| Backend | C++/OpenBLAS native recurrences, 1 thread | PyTorch CUDA, 188 SMs |
| Memory banks | Python loop over time | Blockwise parallel linear scan, exact reverse-time backward |
| GRU | PyTorch CPU | PyTorch CUDA native GRU (cuDNN disabled on this Blackwell container) |
| Corpus | one layered environment, repeated excerpts | six phase corpora + streaming fetcher + BPE/subword/sentence/paragraph pools |
| Budget | 1.0B bits | 10.0B bits across six phases |
| State | 32 lanes × 128 dims | 6k–16k lanes × 128 dims, carried and detached between windows |

The model equations are unchanged:

```
z_t      = GRU(x_t)
m_t      = scan(tanh(W0 z_t),     .001  + .249  * sigmoid(G0 z_t), m_{t-1})
u_t      = scan(tanh(W1 m_t),     .0001 + .2499 * sigmoid(G1 m_t), u_{t-1})
v_t      = scan(tanh(W2 u_t),     .0001 + .2499 * sigmoid(G2 u_t), v_{t-1})
p_t      = scan(tanh(W3 v_t),     .0001 + .2499 * sigmoid(G3 v_t), p_{t-1})
r_t      = scan(tanh(W4 p_t),     .0001 + .2499 * sigmoid(G4 p_t), r_{t-1})
logits_t = readout([z_t, m_t, u_t, v_t, p_t, r_t])
```

The five banks use geometric timescales initialized around 1/32, 1/128,
1/512, and 1/2048. The model has **no explicit tokenizer**; bytes and words
are patterns in the bit stream.

---

## Measured 10B run

The first GPU run completed on a single RTX PRO 6000 Blackwell:

| Metric | Value |
| --- | ---: |
| Bits | 9,992,404,992 |
| Wall time | 524.5 s (8.7 min) |
| Throughput | 19.05 Mbit/s |
| Optimizer updates | 5,718 |
| Parameters | 11,217 |
| Phase-2 clean byte top-1 / top-5 | 17.7% / 42.7% |
| Phase-3 clean byte top-1 / top-5 | 25.0% / 55.2% |
| Phase-2/3/4 space AUC | 0.993 / 0.992 / 0.945 |
| Phase-6 phase-val bits/bit | 0.7567 |
| Current byte linear decodability | 85.4% (256-way), 93.4% (letters+space) |
| Current-byte cluster NMI / purity | 0.505 / 0.503 (64 clusters) |

The final 128-dimensional state contains a linearly decodable byte code:
85.4% over all 256 bytes and 93.4% over 26 letters plus space. A 64-cluster
k-means fit has NMI 0.505 with the current byte. Phases 2–4 plateau at
0.81–0.83 bits/bit, and the cross-phase matrix shows
forgetting of earlier phases (phase 1 ends at 0.999 bits/bit). Full tables,
the loss/probe plots, and the cross-phase matrix are in
[`RESULTS.md`](RESULTS.md) and [`docs/results/`](docs/results/).

![loss](docs/results/loss.png)

![probes](docs/results/probes.png)

---

## v1.1 — cumulative developmental environment

The 10B assessment recommended replacing the sequential phase schedule with a
persistent layered sensorium. v1.1 implements that as a single cumulative
stream: 50% pure-noise scenes, and 50% structured scenes distributed across
abstract patterns, recurring compositions, subwords, wordlists, phrases,
sentences, and paragraphs. The recurring layer plants a motif, a random gap
from one of five bands (32–128 up to 8,192–32,768 bits), and the motif again.

The v1.0 checkpoint bank analysis found a differentiating but not yet causally
integrated hierarchy: `deep_r` has the longest half-life (41.7 bits) but the
fast memory bank dominates the readout (+0.146 bits/bit). See
[`DEVELOPMENT_PLAN_v1.1.md`](DEVELOPMENT_PLAN_v1.1.md) and
[`BANK_ANALYSIS_v10.md`](BANK_ANALYSIS_v10.md).

v1.1 adds:

- `binarylm/corpus/cumulative.py` and `scripts/build_cumulative.py`
- `scripts/bank_analysis.py` (rank, entropy, persistence, CKA, causal ablation)
- `scripts/alphabet_probe.py` (linear/cluster byte-code probes)
- `--init-from` for new runs from inherited weights (model **and** AdamW moments)
- `--scheduler-bits` so a smoke-test stop does not collapse the LR schedule
- explicit `lifetime_bits` / `lifetime_updates` counters
- a matched 512-vs-2,048-bit horizon ablation on the same cumulative stream
  (both at 12.58M bits per optimizer update)

---

## v1.2 — update density and relational structure

The v1.1 cumulative runs exposed two things: cumulative enrichment restores
earlier-phase retention, and the 512-bit horizon with 4× gradient accumulation
beats the 2,048-bit horizon at the same 12.58M bits/update. They also showed
that 795 optimizer updates for 10B bits is a very sparse developmental regime.

v1.2 therefore tests **update density at fixed exposure**: 1B bits on the same
`cumulative_v2` corpus at 6,144, 1,024, and 512 lanes. The 6,144-lane run gets
80 updates; the 512-lane run gets 954. A controlled run at fixed 1,024 lanes
and fixed history gets 119 updates with 4× accumulation versus 477 with 1×,
and the 119-update model stays at chance. Update density is causal.

The core arithmetic is:

```
updates = total bits / (lanes × window bits × gradient accumulation)
```

The v1.1 runs used 6,144 × 2,048 = 12.58M bits/update, so 10B bits produced
only ~795 updates. v1.2 adds 4,768-update and **19,073-update** 10B runs by
shortening the window to 512 and 128 bits. The 19,073-update run takes about
14 minutes. See [`UPDATE_DENSITY.md`](UPDATE_DENSITY.md).

The corpus also adds a relational layer with six relationship types across the
five gap bands:

- recurrence, inversion, and reversal of an earlier bit configuration
- composition `A + B` across two gaps
- related sentence pairs from the same paragraph
- word ↔ subword surface pairs

The relational layer is 10% of blocks and 1.51% of total bits (up from 0.25%
in v1.1). All relationships are raw bits; the objective is still next-bit
prediction. See [`RESULTS_v1.2.md`](RESULTS_v1.2.md) and
[`UPDATE_DENSITY.md`](UPDATE_DENSITY.md) for why 795 updates for 10B bits was
too sparse and what the higher-density follow-up does.

---

## Measured v1.2 run

| Metric | Value |
| --- | ---: |
| Bits | 9,999,220,736 |
| Optimizer updates | 4,768 |
| Wall time | 824.5 s (13.7 min) |
| Update density | 4.77e-7 per bit (6× v1.1) |
| Phase 1–6 val, v1.1-512 → v1.2 | 0.931→0.909, 0.818→0.805, 0.831→0.826, 0.847→0.843, 0.746→0.734, 0.761→0.748 |
| Deep_p effective rank | 2.57 → **3.97** |
| Deep_p causal Δ | +0.0033 → **+0.0147** |
| Deep_r causal Δ | +0.0012 → +0.0030 |
| Clean byte top-5 | 62.5% |

This is the first run that improves every phase relative to its starting
checkpoint. The relational layer plus 6× more optimizer updates begins to
integrate the deep banks: `deep_p` gains 1.4 effective dimensions and
quadruples its causal readout contribution. See
[`RESULTS_v1.2.md`](RESULTS_v1.2.md).

### High-density v1.2 run

| Metric | Value |
| --- | ---: |
| Bits | 9,999,745,024 |
| Optimizer updates | **19,073** |
| Wall time | 777.6 s (13.0 min) |
| Throughput | 12.86 Mbit/s |
| Final train loss | **0.8000 bits/bit** |
| Phase 1–6 val | **0.897 / 0.796 / 0.820 / 0.837 / 0.722 / 0.736** |
| Deep_p effective rank | 2.57 → **4.47** |
| Deep_p causal Δ | +0.0033 → **+0.0476** (14×) |
| Deep_r effective rank | 3.10 → **5.04** |
| Deep_r causal Δ | +0.0012 → **+0.0070** (5.8×) |
| All-banks causal Δ | +0.064 → **+0.152** |

This is the strongest result in the series. The 19,073-update run improves
every phase again, reaches sub-0.8 bits/bit, and substantially integrates the
deep banks. The update-density answer is now empirical: at fixed 10B exposure,
795 → 4,768 → 19,073 updates produces 0.931 → 0.909 → 0.897 phase-1 val and
0.0012 → 0.0030 → 0.0070 deep_r causal contribution.

---

## v1.3 — 64-bit density, bank ablation, retrieval

The 64-bit configuration is the best update-density result so far:

| Metric | 19,073 updates | 38,146 updates |
| --- | ---: | ---: |
| Window | 128 bits | **64 bits** |
| Final train loss | 0.8000 | **0.7941** |
| Phase 1 val | 0.8973 | **0.8908** |
| Phase 6 val | 0.7360 | **0.7285** |
| Deep_p causal Δ | +0.0476 | **+0.0893** |
| Deep_r causal Δ | +0.0070 | **+0.0226** |
| Lifetime | 30.0B / 25.6k upd | **40.0B / 63.7k upd** |

### Bank ablation

All five banks contribute. Single-bank readout ablation at the 19k checkpoint:
memory +0.525, abstract_u +0.190, deep_p +0.048, abstract_v +0.014, deep_r
+0.007 bits/bit. Ablating memory and deep_p together costs +0.664, a
super-additive interaction. See `BANK_ABLATION_32.md`.

### Retrieval is still absent

A 64-bit random motif is not retrieved across 32 bits of noise, let alone
32,768. The retrieval advantage is ~0 at every gap. The deep-bank causal
contribution is local predictive dependence, not long-distance memory. See
`MEMORY_RETRIEVAL.md`.

### Relational density: null result

At 1B bits and 1,908 updates, increasing relational bits from 1.51% to 6.63%
does not beat a shuffled control that preserves type, length, gap, and payload
statistics but destroys the relationship. The shuffled 6% corpus matches the
real 6% corpus almost exactly. The v1.2 gain is therefore attributable to
update density and general exposure, not the relational structure. See
[`RESULTS_v1.3.md`](RESULTS_v1.3.md).

---

## v1.4 — the memory attempts

The 38,146-update checkpoint was the base for two memory experiments.

### Retrieval curriculum

A synthetic stream of 8-bit and 16-bit motifs with short gaps, 1B bits,
1,908 updates. Before the curriculum, the model could continue an immediately
adjacent motif (8-bit gap-0 advantage +0.185) but had **zero** advantage after
one bit of noise. After the curriculum, a small short-gap effect appears:
8-bit gap-1 +0.035, gap-2 +0.022; 16-bit gap-2 +0.011, gap-4 +0.016. It is
not reliable retrieval, and it costs the immediate gap-0 copy prior.

### Persistence arm

A write-gate L1 penalty pushed mean gates from 0.10–0.21 to **0.0005–0.0049**,
raising half-lives from 3–6 bits to **131–1,490 bits**. But effective rank
collapsed from 3.4–4.7 to **1.1–2.6**, and retrieval did not improve. Forcing
the state to persist makes it nearly frozen rather than selectively useful.

**Conclusion: persistence is necessary but not sufficient.** The missing
mechanism is content-dependent write/read control, not a longer passive decay
constant. The deep-bank contribution should still be described as local
predictive integration until a retrieval mechanism is demonstrated.

See [`RESULTS_v1.4.md`](RESULTS_v1.4.md).

---

## v1.5 — first-bit retrieval and read gates

The retrieval fine-tune was **3,814 updates**, not 1,908:
`1B / (4,096 × 64) = 3,814.7`. The 1,908 figure belongs to the 128-bit
`run_v12_1b_hd` (`1B / (4,096 × 128) = 1,907.3`). No hidden gradient
accumulation.

The first-bit metric separates memory from local continuation. At the
38,146-update checkpoint, an 8-bit motif has a gap-0 first-bit advantage of
**+0.202**, but at gap 1 it is **−0.092** and at gap 2 **−0.156**. The
retrieval curriculum and the independent read-gate arm produce small
full-motif effects at gaps 1–4, but no first-bit advantage with a confidence
interval excluding zero.

A separate read gate (12,577 parameters) stayed 0.84–0.88 open and did not
become selective. The gate-L1 persistence arm raised half-lives to 131–1,490
bits but collapsed effective rank to 1.1–2.6 and did not improve retrieval.

**The next mechanism must decide when to write, what to write, and when to
read — not merely how slowly to leak.** See [`RESULTS_v1.5.md`](RESULTS_v1.5.md).

---

## v1.6 — retrieval fails on the easy curriculum

A 10B retrieval curriculum (8/16-bit motifs, gaps 0–64) started from the 38k
checkpoint but stayed flat at ~0.9996 bits/bit through 2B bits; it was stopped
rather than run to another chance result.

The easy curriculum was built to remove every excuse: **8-bit motifs only,
0–4-bit gaps, 16.87% payload, 7M episodes, 3,814 updates**. It still fails:

| Gap | First-bit advantage | 95% CI |
| ---: | ---: | ---: |
| 0 | **−0.125** | [−0.193, −0.057] |
| 2 | **−0.083** | [−0.166, −0.001] |
| 4 | +0.023 | crosses zero |
| 8 | +0.035 | crosses zero |

The bottleneck is not exposure, curriculum density, motif length, gap length,
read gating, or passive persistence. The linear leaky-integrator banks do not
learn selective copy from next-bit prediction alone.

The next arm is a content-dependent write/preserve/read or metastable
mechanism. More banks (16 fast, 8 mid, 4 long) should wait until the selective
gate works; otherwise they add redundant modes. See
[`RESULTS_v1.6.md`](RESULTS_v1.6.md).

---

## v1.7 — a narrow copy effect (corrected in v1.8)

> **Correction:** the v1.7 held-out control was contaminated by per-chunk
> motif regeneration. A strict global 64-motif exclusion gives a **negative**
> gap-4 first-bit advantage (−0.249, CI [−0.427, −0.058]). The v1.7 gap-4
> result is not confirmed. See [`RESULTS_v1.8.md`](RESULTS_v1.8.md).

A small copy-attention head (1,874 parameters, 13,091 total) over the last 64
raw bits was trained on the easy 8-bit / 0–4-gap curriculum. It produces the
first positive first-bit retrieval result:

| Probe | Gap 4 first-bit advantage | 95% CI |
| --- | ---: | ---: |
| All 256 motifs | **+0.187** | [+0.034, +0.344] |
| Unseen motifs (trained on 64) | **+0.193** | [+0.046, +0.341] |

It survives on unseen motifs, so it is not pure memorization. But it does not
generalize to unseen delays: gap 3 −0.034, gap 5 **−0.122**, gap 6 −0.041,
gap 7 −0.054, gap 8+ ≈0. The head learned a **delay-specific positional
copy**, not a gap-invariant memory.

The next step is a content key instead of a fixed relative-position key, and
randomized gaps. See [`RESULTS_v1.7.md`](RESULTS_v1.7.md).

---

## v1.8 — strict held-out correction

The v1.7 “unseen motif” test was not strict: the 64-motif subset was
regenerated per chunk, so across 597 chunks the model likely saw all 256
8-bit patterns. A global motif set is now built once per corpus, saved in the
manifest, and used for every chunk. The probe can exclude it exactly.

On the strict held-out set, the v1.7 gap-4 first-bit advantage is **−0.249**
(95% CI [−0.427, −0.058]), not +0.193. The v1.7 copy effect is not confirmed.

The clean `retrieval_global64` retrain is implemented but was not run because
the Molab sandbox terminated (`sandbox terminated`, HTTP 410). The exact
commands are in [`RESULTS_v1.8.md`](RESULTS_v1.8.md). Until that retrain
passes, the only defensible statement is that a delay-specific copy effect can
appear on the training distribution; generalized addressing is unproven.

---

## v1.10 — contextual keys: content-addressed induction, not universal onset

The isolated-bit copy key was replaced with a key built from the GRU state
before the observed bit:

```
k_n = W_k z_{n-1},   v_n = x_n,   q_t = W_q z_t
score(t,n) = q_t · k_n / sqrt(d) + b_{t-n}
```

Three variants were trained on the global-64 corpus and probed only on the
192 held-out 8-bit motifs: a post-state key, a pre-state key, and a hybrid with
a vector relative-position term.

At gap 4 the pre and hybrid heads put **35–58% of copy attention on the exact
source position**, against 1.6% uniform. The attention is content-specific: the
same target position with a different continuation receives only 5–13%. A
16-bit absolute shift leaves source mass essentially unchanged (0.395 → 0.387
and 0.445 → 0.393).

The first bit is a different problem. At the onset the query has not seen any
of the repeated motif, so there is no prefix to match. The first-bit effect is
positive in 2/3 corpus draws and 2/4 initializations, and its run-level CI
includes zero. Gap 8 shows no source attention and no robust advantage; it is
not retrieval.

The **no-copy baseline** is essential: the five-bank recurrent model alone
reaches +0.134 full / +0.150 induction at gap 4 (matched fresh optimizer:
+0.123 / +0.137). The copy head roughly doubles this to +0.231 / +0.255.
Short-gap repetition is already present in the recurrent field; the contextual
head makes it more consistent and directly measurable.

An exploratory uniform-gap 0–8 run flattens the effect across the trained range
and keeps source attention at gap 8, but it collapses at gap 9: source mass
falls to 0.014 and induction to zero. Content keys do not automatically
extrapolate beyond the trained timing.

See [`RESULTS_v1.10.md`](RESULTS_v1.10.md) and
[`ANALYSIS_v1.9.md`](ANALYSIS_v1.9.md).

---

## v1.9 — clean held-out copy effect across six seeds

> **Correction (v1.10).** All six runs shared the initialization seed
> `1234`; only the motif set and corpus/noise stream varied. Seed-level
> intervals and leave-one-out checks are in
> [`ANALYSIS_v1.9.md`](ANALYSIS_v1.9.md).

The global 64-motif retrain was run six times with different motif sets and
corpus/noise streams, probing only the held-out 192 8-bit motifs.

Gap-4 first-bit advantage:

| Seed | Gap 4 | 95% CI |
| --- | ---: | ---: |
| 1 | **+0.104** | [0.059, 0.145] |
| 2 | **+0.464** | [0.382, 0.535] |
| 3 | **+0.081** | [0.058, 0.106] |
| 4 | +0.025 | [−0.010, 0.062] |
| 5 | **+0.161** | [0.049, 0.267] |
| 6 | +0.008 | [−0.022, 0.034] |

The **full-motif gap-4 effect is positive in all six runs**. The first-bit
effect is significant in four of six. Seed 3 also generalizes across gaps
3–16, with first-bit advantages from +0.106 down to +0.038. Shuffled-prefix
controls (seeds 3 and 5) confirm the model uses the matching motif content:
correct prefix beats shuffled prefix at gap 4 and gap 8.

This is a real short-gap copy capability, but it is corpus/motif-sensitive.
See [`RESULTS_v1.9.md`](RESULTS_v1.9.md),
[`ANALYSIS_v1.9.md`](ANALYSIS_v1.9.md), and `SEED_MOTIF_SETS.json`.

---

## Phase curriculum (10.0B bits)

The phase budgets sum to exactly 10,000,000,000 bits. Each phase keeps the
previous phase's skills in the stream but shifts the focus and raises the
amount of local uncertainty.

| Phase | Bits | B / T | Payload target | What is in the stream | Noise design |
| --- | ---: | --- | ---: | --- | --- |
| 1 `phase1_letters` | 0.5B | 6144 / 128 | ~47% | single letters, letter+ASCII space, short letter runs, structured 8-bit bytes (00, FF, 55, AA, 0F, F0, …), bit-reversal/Gray partners | geometric gaps around 24 bits, rare gaps up to 1,024 bits; 5% pure-noise blocks |
| 2 `phase2_bytes` | 1.0B | 6144 / 128 | ~47% | whole words as bytes, word prefixes, letters+space, structured bytes | gaps around 24 bits, rare up to 2,048 bits |
| 3 `phase3_subwords` | 1.5B | 6144 / 256 | ~40% | BPE/morpheme components separated by noise, then the full word, then a space; standalone subwords; short phrases | inner gaps ~8 bits, outer gaps ~32 bits, long gaps up to 4,096 bits |
| 4 `phase4_interleaved` | 2.0B | 6144 / 256 | ~42% | components `a`, `b`, `c` with noise between them; then `abc`; then a partial `ab`; then the next word's components and full word | inner gaps ~10 bits, outer gaps ~32 bits, 4% long gaps up to 4,096 bits |
| 5 `phase5_sentences` | 2.5B | 6144 / 512 | ~42% | real sentences, subword-decomposed sentences with noise between words, synthetic word-list sentences, word chains, then a delayed contiguous copy of the sentence | inner gaps ~24 bits, outer gaps ~80 bits, 8% long gaps up to 12,288 bits |
| 6 `phase6_paragraphs` | 2.5B | 6144 / 512 | ~44% | natural paragraphs, sentence-by-sentence paragraphs with noise, then the full paragraph and a random sentence from it | inner gaps ~48 bits, outer gaps ~384 bits, 12% long gaps up to 32,768 bits |

### Noise as a variable, not a constant

- Every gap length is drawn from a geometric distribution with a phase-specific
  mean, then clipped and occasionally replaced by a long gap.
- 3–12% of blocks are pure noise; 3% are almost pure payload. The local
  signal-to-noise ratio therefore varies from block to block.
- Payload units are placed at random offsets, with no markers or delimiters
  visible to the model.
- The builder reports the measured payload fraction, unit counts, pure-noise
  blocks, and mean gap in `artifacts/corpora/*.json`.
- The phase boundary is a real shift in focus: the model keeps its weights and
  optimizer moments, but the environment changes from letters to bytes, then
  subwords, then interleaved components, then sentences, then paragraphs.

The point is to bootstrap from **absence and presence**: the model must learn
when structure is present, when it is absent, and how long to hold a binding
across unpredictable noise.

---

## Corpus sources

`binarylm/corpus/sources.py` streams public HuggingFace datasets. The default
mix is deliberately broad:

- books: PG-19, Project Gutenberg, BookCorpusOpen
- encyclopedic prose: Wikipedia in English, French, German, Spanish, Italian,
  Portuguese, Dutch, Polish, Russian, Japanese, Chinese; WikiText-103
- web/news: FineWeb sample, OpenWebText, CC-News
- science: OpenAlex/arXiv abstracts
- poetry: Gutenberg poetry corpus
- code: CodeParrot Clean

The fetcher caps each source independently, normalizes text, removes common
Gutenberg boilerplate, deduplicates by a content hash, and assigns a
deterministic 90/5/5 train/val/test split by document ID.

---

## GPU implementation

### Parallel scan

Only the GRU is genuinely sequential. The five banks are first-order linear
recurrences:

```
s_t = (1 - a_t) s_{t-1} + a_t w_t
```

`binarylm/scan.py` computes each bank with a blockwise parallel scan
(block = 32) using `cumprod`/`cumsum`, then carries the block boundary state
sequentially. The backward pass is an exact reverse-time scan:

```
g_t = dS_t + (1 - a_{t+1}) g_{t+1}
dw_t = a_t g_t
da_t = g_t (w_t - s_{t-1})
```

The block formulation avoids float32 underflow: with `a_t <= 0.25`,
`0.75**32 ~= 1e-4`, comfortably inside float32.

### Why cuDNN is disabled

The Molab Blackwell container ships PyTorch 2.11.0+cu130 and cuDNN 9.19.
`nn.GRU` on this combination raises `CUDNN_STATUS_EXECUTION_FAILED` for the
sizes used here. The trainer sets `torch.backends.cudnn.enabled = False` and
uses PyTorch's native GRU path, which is deterministic and benchmarked below.
This is an environment workaround, not a model change.

### Geometry

The default run uses 6,144 parallel lanes. Early phases use 128-bit windows
(local byte structure, many updates), phase 3–4 use 256-bit windows, and
phases 5–6 use 512-bit windows for longer-range binding. The scan and GRU are
computed over the whole window; state is carried and detached at the window
boundary (truncated BPTT), matching the v0.27 convention. The per-phase
geometry is in `configs/phases.json`; pass `--no-phase-geometry` to force one
global geometry.

`scripts/benchmark.py --sweep` measures the actual GPU. The trainer logs
bits/s, GPU memory, gradient norm, and ETA every 25M bits.

---

## Quick start on Molab

```sh
# 1. clone
git clone https://github.com/shemshallah/nanlm_experimental.git
cd nanlm_experimental/binarylm

# 2. fetch a diverse corpus (~1 GB uncompressed)
python -m binarylm.corpus.fetch --raw-dir artifacts/raw

# 3. build pools + all phase corpora
python scripts/build_corpora.py --workers 20

# 4. benchmark the GPU
python scripts/benchmark.py --sweep --iters 10

# 5. train the full 10B-bit schedule (per-phase B/T from configs/phases.json)
python -m binarylm.train \
  --data-dir artifacts/corpora \
  --raw-dir artifacts/raw \
  --out-dir artifacts/run

# 6. write RESULTS.md and package the release
python scripts/make_report.py
python scripts/package_release.py
```

For a smoke test:

```sh
python scripts/build_corpora.py --workers 2 --scale 0.002 --val-bits 1048576
python -m binarylm.train --max-bits 20000000 --batch-lanes 256 --window-bits 128
```

---

## Outputs

```
artifacts/
  raw/                     # streamed source JSONL.GZ + manifest.json
  corpora/
    pools.pkl              # words, BPE subwords, sentences, paragraphs
    phase*_train.bin       # packed phase streams (model sees only these)
    phase*_val.bin
    phase*_train.json      # measured payload/noise statistics
  run/
    latest.pt              # model + optimizer + lane state
    phase*.pt              # phase endpoints
    final.pt
    report.json            # rows, evals, throughput, saturation curves
    val_text.bin           # held-out clean text for probes
```

`report.json` contains:

- per-log-window loss in bits/bit, learning rate, gradient norm, bits/s, GPU GB
- clean-context and mixed-context byte top-1/top-5, mean rank, ASCII-space AUC
- phase validation bits/bit and accuracy
- phase boundaries and total wall time

The evaluation probes intentionally ask the model to predict **bytes**, even
though it was trained on bits. They are diagnostics, not the training target.

---

## Tests

```sh
python -m pytest tests/            # if pytest is available
# or run the individual test functions
python -m unittest discover -s tests
```

The scan tests compare the blockwise implementation to a naive loop and to
autograd, including `gradcheck`. The model test compares the parallel forward
to a literal per-step reference.

---

## Status and claims

- This is a research workbench, not a production model.
- Fresh weights, single seed, public corpus, no tokenizer.
- The 10B-bit run is complete: 9,992,404,992 bits in 524.5 s at 19.05 Mbit/s.
- Phases 2–4 plateau around 0.81–0.83 bits/bit; later phases score lower
  partly because their contiguous payload is longer. The cross-phase matrix
  is the saturation/forgetting evidence, not a general scaling law.
- Earlier-phase skill degrades in the final checkpoint because this run has no
  replay buffer. A replay/mixture ablation is the next experiment.
- The `space_auc`/`byte_top1` probes measure whether the model learned
  byte-level structure from the bit stream. They are not a downstream
  benchmark.
- Throughput and saturation numbers will be filled in from the actual Molab
  run (`RESULTS.md`).

## License

BSD 3-Clause. See `LICENSE`.
