# Dense-symbiotic radical ideas — parallel waves

Premise from the experiments: at 100M total / 30M active and 0.1–0.6B tokens,
every conditional-capacity variant (pure MoE, shared MoE, DenseMoLE, hash MoE,
PKM-lite) lost to a plain dense 29M at matched steps. Dense is the foundation.
The only add-ons worth pursuing are ones that **leave the dense forward path
intact** and either improve it in training or can be distilled back into it.

Symbiosis criteria:
1. Dense remains the sole (or primary) inference path.
2. The add-on does not compete with the dense gradient for basic learning.
3. The add-on leverages dense features; dense learns from the add-on's signal.
4. If the add-on is memory/retrieval, it must be distillable into dense.

## Track A — Training-signal symbiosis

**Wave 1 (radical):** latent multi-horizon prediction. Instead of 4 full-vocab
heads (tried, failed, 4× slower), predict the model's own future hidden states
at t+2…t+8 with a d→d head.

**Refine 1:** 4 horizons, stop-gradient EMA targets, cosine/InfoNCE loss,
weight 0.1. No extra inference cost; the head is discarded after training.

**Wave 2:** add a small latent **plan head** that predicts a sequence of future
latents (8–16 steps); the dense model is trained to be consistent with its own
plan (self-distillation), still dense at inference.

**Refine 2:** plan targets from EMA; consistency loss at multiple timescales;
plan head only during training.

**Wave 3:** a full **latent world model**: predict future latents at 1/4/16/64
token horizons plus masked-span reconstruction, all as auxiliary losses. Dense
inference, richer training signal.

## Track B — Retrieval/memory symbiosis

**Wave 1 (radical):** kNN-LM. Build a datastore of (dense hidden → next token)
from the 10B corpus; interpolate `p = (1-λ)p_model + λ p_knn`. No training, no
architecture change.

**Refine 1:** 1M–10M entries, k=16, λ grid on val. This is the cheapest possible
dense-symbiotic capacity: the model stays dense and the datastore is external.

**Wave 2:** add a **copy head** for exact spans from retrieved contexts, then
**distill the copy/kNN distribution back into the dense model** (KL on the
next-token distribution). At inference, drop the datastore.

**Refine 2:** only distill when retrieval similarity is high; mix with the
model's own distribution; evaluate dense-only after distillation.

**Wave 3:** **datastore teacher → dense student**. A 10B-token kNN teacher
produces soft targets; a dense student learns them. The dense model becomes a
compressed retrieval model with no inference datastore.

## Track C — Growth/recurrence symbiosis

**Wave 1 (radical):** Universal Transformer. One shared block applied
recurrently (e.g., 6 layers × 2–4 passes) with adaptive halting. More effective
depth per parameter, dense compute, no routing.

**Refine 1:** compare 6 shared layers × 2 passes vs 6 distinct layers at equal
active compute; halting head trained with a budget.

**Wave 2:** **progressive dense growth**: 29M → 60M → 100M by net2net width
expansion and layer duplication when val plateaus. Dense at every stage.

**Refine 2:** net2net init, LR reset, EMA, grow at 30%/60% of the token budget.

**Wave 3:** **self-assembling dense network**: neuron birth/prune based on
gradient and usage; the dense architecture grows/shrinks online. No experts.

## Track D — Data/self-training symbiosis

**Wave 1 (radical):** verifier-filtered self-training. Generate with the dense
model, score with the 87%-accurate gold-vs-sample verifier, keep the top
fraction, retrain dense on the filtered mix.

**Refine 1:** mix original + filtered, dedup, cap the synthetic fraction;
monitor mode collapse with distinct-n and val CE.

**Wave 2:** **curriculum by verifier confidence and loss**: train on
high-confidence synthetic + high-loss real data; dense.

**Refine 2:** bandit/weights over data buckets; no reward hacking; hold out a
clean val set.

**Wave 3:** **self-improvement flywheel**: generate → verify → filter → retrain
→ repeat, with diversity constraints and an EMA teacher. Dense throughout.

## Track E — Parameter/weight symbiosis

**Wave 1 (radical):** model soup / task arithmetic. Train dense specialists
(code, math, books, dialogue), then average or task-arithmetic merge their
weights. No routing at pretraining.

**Refine 1:** Fisher/EMA-weighted merging, layer-wise; evaluate merged vs each
specialist.

**Wave 2:** **grow by merging**: merge a 29M specialist into a 60M dense model
via net2net, continue training.

**Refine 2:** keep the merged model dense; use low-rank deltas only if they can
be merged back.

**Wave 3:** **weight-space mixture at inference**: a small router over low-rank
weight deltas, but each delta is merged into the dense weights when selected;
the forward path is always dense.

## Track F — Optimization/decoding symbiosis

**Wave 1 (radical):** muP parameterization + EMA/SWA + unk-ban + greedy
repetition controls. All free, dense-native.

**Refine 1:** test each at 15 min; only keep changes with a clear val win.

**Wave 2:** sharpness-aware minimization / Sophia / Adafactor; calibrated
decoding; verifier-guided beam at eval only.

**Refine 2:** measure wall-clock cost; keep decoding changes inference-only.

**Wave 3:** **test-time adaptation**: a few fast-weight/gradient steps on the
prompt context, then generate with the adapted dense model.

## Track G — Head/tokenizer symbiosis

**Wave 1 (radical):** factorized/product-key output head and a larger word
vocab (64k) or char fallback. The trunk stays dense; the head gets cheaper and
more expressive.

**Refine 1:** compare head cost and val at equal active compute; char fallback
for `<unk>` only.

**Wave 2:** **adaptive softmax + kNN distillation** of the head; dense trunk.

**Refine 2:** keep the dense head path; factorized head only if it wins.

**Wave 3:** **character-level copy head** for OOV/names, trained as an auxiliary
and distilled back into the word-level dense model.

## Convergence shortlist

| idea | dense path | cost | expected | first test |
|---|---|---|---|---|
| **kNN-LM interpolation (B1)** | unchanged | low | high | 1M-entry datastore, λ grid |
| **latent multi-horizon (A1)** | unchanged | low | medium | 15-min run vs dense |
| **memory→dense distillation (B3)** | unchanged | medium | high | kNN teacher, dense student, 15 min |
| **progressive growth (C2)** | dense | medium | medium | 29M→60M net2net, 5k+5k |
| **verifier self-training (D1)** | dense | medium | medium | 1M samples, filter, retrain 15 min |
| **Universal recurrent depth (C1)** | dense | low | medium | 6×2 shared vs 6 distinct |

## First three experiments (in order)

1. **kNN-LM** — no training. Build a 1M-entry datastore from train shards using
   the dense checkpoint; sweep λ and k on val. If perplexity drops, keep it as
   an inference add-on and then distill it.
2. **Latent multi-horizon** — add a d→d head with 4 horizons, stop-gradient EMA
   targets, weight 0.1; 15-min matched run vs dense. Cheap, dense inference.
3. **Memory→dense distillation** — use the kNN teacher's soft targets on 1M
   tokens; train the dense model with KL; evaluate dense-only. This is the
   symbiotic version of the capacity experiments that failed.

Rule: every candidate must first **track dense at matched steps**, then
**improve dense-only inference**. If it needs a conditional forward path at
inference, it is not symbiotic and should be dropped.

## Status (2026-12-06)

**B1 kNN-LM: done, first positive result.** Dense 29M (step 5000, val 3.8991)
with cosine retrieval from train, fixed 2,048-position val set (baseline
3.8475):

| datastore | CE | delta |
|---|--:|--:|
| 10M | 3.8095 | -0.0380 |
| 20M | 3.7850 | -0.0626 |
| 30M | 3.7778 | -0.0698 |
| 60M | **3.7629** | **-0.0846** |

Details and IVF/projection results in `KNN_REPORT.md`. The dense forward path
is unchanged; this is an inference-time external memory, not a new backbone.
kNN-only CE falls to 8.6 at 60M (uniform = 10.37), so retrieval is informative
but still far behind the model.

**B3 memory-to-dense distillation: deferred.** The teacher is only 0.085 nats
ahead, so a dense student can recover at most a fraction of that; it cannot
replace training on more tokens. The 10B-token dense run is the higher-value
consumer of GPU hours.

**Next: dense 29M on the 9.3B-token corpus.** Full pass = 285,000 steps at
batch 32 x ctx 1024 (9.34B tokens), ~14.5h at 5.5 steps/s. Resumable trainer
with `--total-steps`, saved data RNG, and hourly Kaggle snapshots to
`shem42/groklm-dense10b`.

## 100M re-tests (2026-12-06)

Switched the foundation to dense 110M (d=768, 12 layers, ffn=3072, 110.2M
params). Each run: 15 min, batch 32 x ctx 1024 (~86M tokens), same cosine.

| run | steps | final val | EMA | matched-step result |
|---|--:|--:|--:|---|
| dense 110M | 2,620 | **4.0121** | **4.2174** | baseline |
| latent MTP (4 horizons, w=0.1) | 2,568 | 4.0242 | 4.2364 | -0.011 early, +0.006 late |
| recur 6x2 (68M params) | 2,769 | 4.0482 | 4.2285 | +0.030 at 750, +0.056 at 2500 |

**A1 latent multi-horizon:** no. A small early edge (0.011 at step 500) turns
into a consistent ~0.006 deficit by step 1,500. The auxiliary self-prediction
acts as a mild regularizer, not useful capacity.

**C1 universal recurrent depth:** no. At matched block-applications (12) the
6-shared-block x 2-pass model has 68M params and loses by 0.03-0.056 across
the run. Depth sharing does not pay at 100M.

**F free inference trick, `<unk>` masking:** yes. On the dense 110M EMA:
in-vocab CE 4.2951 -> 4.2661 (-0.0290) when `<unk>` logits are masked. The
model puts 3.4% mass on `<unk>` and picks it 13.3% of the time (4.3% of
targets are `<unk>`). Always mask `<unk>` at decoding.

**G factorized head:** no. d->256->V, 118.8M params. At step 1,500 val 4.4560
vs dense 4.2431 (+0.21); final 2,751 steps val 4.1785 / EMA 4.4299 vs dense
4.0121 / 4.2174. The untied low-rank head loses far more quality than the
~13% compute saving is worth.

## Pivot: byte-level BPE and longer context (2026-12-06)

The word-level vocab was the remaining structural limit: 4.3% of targets were
`<unk>`, and the model wasted 3.4% of its mass there. A 32,768 byte-level BPE
was trained on 0.8GB of FineWeb-Edu (23.5s, no `<unk>` possible), and the
corpus is being retokenized with `<s>`/`</s>` document markers.

- Shard 0: 705M words -> **756,042,820 BPE tokens** (1.07 tokens/word), 207s.
- Corpus total expected ~10.0B tokens, uint16, packed stream.
- Context moves 1024 -> 2048 (benchmarking 2048/4096 throughput now).
- Dense 110M remains the backbone; every structural variant we tried lost at
  matched compute, so the new budget goes to tokens and context instead.

The 100M is the better foundation: at 2,500 steps it reaches 4.0244, already
ahead of the 15-minute 29M result (3.9887 at 4,750 steps) on 45% fewer tokens.
