# Neural CA reasoning core: findings

A 1D neural cellular automaton (shared kernel-3 conv + position-wise MLP, iterated
over positions, no positional embeddings) trained on digit-level algorithm traces.
Parameter counts ~31k per task. All targets verified against Python arithmetic
before launch; all runs reproduce with seeds 0 (train) / 1000*n (eval).

## Results (exact-match, train -> test lengths)

| task | train | test | result |
|---|---|---|---|
| add/sub | <= 6 digits | 1-24 digits | **1.00 at every length** (a few 0.98), 8 iterations |
| mul1 (a x digit) local input | <= 6 | 1-12 | 1.00 to 7, 0.96@8, 0.82@9, 0.28@10, 0.10@11, 0.04@12 |
| mul1, multiplier broadcast | <= 6 | 1-12 | **1.00 to 10**, 0.98@11, 0.96@12 |
| compare (equal length, running decision) | <= 6 | 1-12 | 1.00 to 7, 0.98@8, 0.90@9, 0.86@10, 0.64@11, 0.60@12 |
| compare, randomized training iterations | <= 6 | 1-12 | **1.00 to 11**, 0.98@12 (n+2); **1.00 to 12** (n+8) |
| sort (2-digit values, compare-exchange) | m <= 5 | m = 3-8 | 1.00/0.96/0.96 at 3-5, 0.62/0.42/0.20 at 6-8 (2m passes) |
| full mul (grade-school product) | 1-3 digits | 1-4 digits | exact=value 0.40/0.52/0.56/0.32; per-digit 0.79/0.83/0.88/0.74 |

| sort, clock | m <= 5 | m = 3-8 | 1.00/1.00/0.90 at 3-5, 0.62/0.36/0.16 at 6-8 (2m) |
| sort, clock + global registers | m <= 5 | m = 3-8 | 1.00 through 5, 0.94/0.60/0.12 at 6-8 (2m) |
| mul, clock | 1-3 digits | 1-4 digits | exact 0.96/0.76/0.54/0.30 |
| mul, clock + global registers | 1-3 digits | 1-4 digits | exact 0.30/0.88/0.86/0.26 |
| sort, pointer/register machine (27,605 params) | m <= 5 | m = 3-8 | **1.00 at every m** |
| mul, continuous register machine (46.5k) | 1-3 digits | 1-5 digits | 1.00/0.66/0.16/0.00/0.04 |
| mul, digit register machine (68.6k) | 1-3 digits | 1-5 digits | 1.00/0.96/0.78/0.52/0.30 |
| mul, digit register machine, trained <= 4 | 1-4 digits | 1-5 digits | 1.00/1.00/0.88/0.74/0.34 |
| mul, digit register machine, straight-through digits | 1-3 digits | 1-5 digits | 1.00/0.98/0.76/0.50/0.32 |
| mul, factored product register + clipped ST (87.7k) | 1-3 digits | 1-5 digits | **1.00/1.00/1.00/0.92/0.84** |
| edit-distance DP, 2D CA (32.3k) | strings <= 6 | L = 2-12 | ans/table 1.00 at L2/4/6, 0.62/0.34 at L8, 0.46/0.34 at L10, 0.46/0.36 at L12 |
| edit-distance DP, 2D CA, trained <= 10 | strings <= 10 | L = 2-12 | ans/table 1.00 at L2-8, 0.98/0.98 at L10, 0.96/0.84 at L12 |

## Interpretation

- **Scan/prefix class generalizes perfectly.** Carry and borrow chains compose:
  8 local steps solve 24-digit addition, far beyond one-position-per-step
  propagation, so the learned rule behaves like a parallel-prefix compose.
- **Iteration count is part of the learned circuit, not a convergence knob.**
  For add/sub, more test-time iterations hurt. For sorting, more passes help
  marginally (2m > fixed 10) because sorted arrays are a fixed point.
- **Routing is a separate bottleneck from computation.** Broadcasting the
  single multiplier (a pure information-routing change) took mul1 from 0.28
  to 1.00 at length 10.
- **Iteration-count robustness is trainable.** Randomizing iterations during
  training removed the compare scan's out-of-distribution depth failure
  (0.64 -> 1.00 at length 11).
- **Two classes resist pure local iteration:** permutation (sort) and bilinear
  all-pairs (multiplication). Both need either a pass clock (to alternate
  compare-exchange parities) or global mixing (to route pairs).
- **A pointer/register recurrence solves the permutation class completely.**
  27,605 params, selection-sort control with a learned comparator, min
  register and used mask: 1.00 exact at every m = 3-8 after training on m <= 5.
  The same budget as the CA, but the computation is a loop over elements
  instead of a fixed-depth array pass. Length generalization follows from the
  loop, not from the weights.

- **Discrete registers beat continuous ones for exact arithmetic.** A 3-slot
  digit register (carry = the register's own digits) lifted 5-digit
  multiplication from 0.04 to 0.30 after training on <= 3 digits, and to
  0.96/0.78 at 2/3 digits. Continuous accumulators drift; a wrong carry then
  poisons every later column.

## Symbiotic hybrid: semantic parser + exact module

Word problems with distractor numbers; a ~0.5M-param looped parser points at operands
and classifies the operation; a 31k-param CA (pretrained, frozen) computes exactly.
Train operand length <= 3, evaluate 1-8 (answer accuracy):

| interface | len 1-3 | len 4 | len 5-8 |
|---|---|---|---|
| raw position pointer | 1.00 | 0.12 | 0.00 |
| anchored span ('has' / verb -> adjacent digits) | **1.00** | **1.00** | **1.00** |
| anchored span, 12-digit window | 1.00 at len 1-9 | 0.96 at 10 | 1.00 at 11, 0.94 at 12 |
| anchored span, composed (two CA calls) | 1.00 at len 1-3 | 0.98 at 4-7 | 0.96-1.00 at 8-12 |
| LM-only, no module | 0.20/0.04/0.00 | 0.00 | 0.00 |

Sample at length 12 (trained at <= 3): question with 12-digit operands ->
`pred 306596479516 || gold 306596479516`; the LM-only arm predicts `191`.

The interface representation, not parser capacity or module accuracy, decides length
generalization: the raw pointer must shift with operand length, the anchored span does not.

## Symbiotic 110M: groklm base + adapter + exact module

Base `groklm-dense-bpe110m` (110.18M, frozen, RoPE) + reasoning adapter (0.577M
trainable: 768->224 projection, one attention block, three anchored pointer
queries) + exact CA (31k, pretrained 100% at 6 digits, frozen). Total 110.76M.
Train operand length <= 3, evaluate 1-12:

| arm | answer accuracy | pointer accuracy |
|---|---|---|
| hybrid (module) | 1.00 at len 1-7; 0.94/0.98/1.00/0.98/0.96 at 8-12 | 1.00 at every length |
| LM-only (same adapter, direct head) | 0.18/0.14/0.20 then 0.00-0.02 | 1.00 |

The anchored interface generalizes perfectly on real 110M representations (RoPE,
no absolute positions), and the exact module converts that into near-perfect
12-digit answers with 0.58M trainable parameters.

## Self-play curriculum (exact verifier as labeler)

Compare CA (30.5k params), train lengths 1-12, static control 15k steps vs self-play
6 rounds x 2.5k steps.  The model's own per-length accuracy defines the frontier
(5-95% band); verified examples at frontier lengths are added each round.

| arm | L10 | L11 | L12 |
|---|---|---|---|
| static control | 0.72 | 0.58 | 0.52 |
| self-play | 1.00 | 0.98 | 1.00 |

(Self-play trajectory: round 0 frontier [8,9,10,11,12]; round 1 frontier [12];
round 2+ frontier empty, accuracy 1.00 at all lengths 1-12.)

## Cohesive substrate: frozen groklm 110M + 0.58M adapter + exact CA

Multi-step word problems: `has A ... <verb> B ...` with unique single-token verbs
per event slot (4 add / 4 sub), depth 1-4, operand lengths 1-12.  Adapter predicts
anchor pointers, add/sub op per event, and chain depth; exact CA composes the chain.
Trainable 0.579M + 31k CA = 110.76M total.  Static arm trains depth<=2, len<=3 for
6000 steps; self-play arm runs 5 frontier rounds x 1200 steps (same 6000 budget),
expanding train cells from the model's own accuracy grid; LM-only arm uses a direct
digit head (no module).

| arm | depth 1-2 avg | depth 3-4 avg | all 32 grid cells |
|---|---|---|---|
| static | 0.994 | 0.009 | 0.502 |
| self-play | 0.994 | 0.978 | 0.986 |
| LM-only | 0.069 | 0.016 | 0.042 |

Round-0 frontier added (3,2), (2,12), (3,1), (4,1); after 1200 more steps depth 3
and 4 jumped to ~1.00 across lengths (`depth 4 L12 0.85-1.00`), frontier shrank to
[(3,12),(4,8),(4,12)] and then emptied.  SAMPLE depth 4 length 12:
`... pred 110149966356 gold 110149966356`.

## Learned monoid scan layer (Thread 1)

A prefix-product scan (Hillis-Steele, log depth) over learned 4x4 monoid tables
(one 260-parameter table per task) trains on 3 monoids at lengths 1-8, restarts
on local optima, and evaluates to length 24:

| monoid | L1 | L4 | L8 | L12 | L16 | L24 |
|---|--:|--:|--:|--:|--:|--:|
| xor | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| min | 1.00 | 0.86 | 0.92 | 0.92 | 0.95 | 0.97 |
| max | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Transfer to a 4th unseen monoid (add4): reinitialise only its 260-param table
and adapt on lengths <= 8. Attempts 0-2 fell into local optima (0.4-0.6); attempt 3
reached **1.00 at every length 1-24 after 200 adaptation steps** (loss 0.02,
0.003 at step 800). The associative scan core is exact by construction; the only
learned object per task is the monoid table.

## N-best search with exact verifier (Thread 5)

Subset-sum proposal policy (small transformer trained on m<=8 items), exact sum
verifier, sample N masks from the policy and accept any verified candidate:

| m | greedy | N=1 | N=4 | N=16 | N=64 | N=256 |
|---|--:|--:|--:|--:|--:|--:|
| 4 | 0.253 | 0.207 | 0.600 | 0.873 | 0.993 | 1.000 |
| 6 | 0.027 | 0.087 | 0.280 | 0.747 | 0.993 | 1.000 |
| 8 | 0.013 | 0.073 | 0.213 | 0.633 | 0.947 | 0.993 |
| 10 | 0.013 | 0.060 | 0.153 | 0.573 | 0.953 | 1.000 |
| 12 | 0.000 | 0.013 | 0.113 | 0.340 | 0.820 | 0.973 |
| 14 | 0.000 | 0.020 | 0.060 | 0.180 | 0.560 | 0.820 |

Accuracy is a clean function of inference compute N at fixed parameters.

## Situation model + register file + self-play (Threads 2/4/7/8)

Multi-entity transfer word problems (6 entity registers, up to 4 events,
operands 1-12 digits, unique event verbs, initial/query entity + 3 pointers per
event = 15 pointer queries). Frozen 110M groklm base + 0.580M adapter + 31k exact
CA register updates (sender -= amount, receiver += amount); queried register is
the answer. Total 110.80M. Static (depth<=2 len<=3, 5000 steps) vs self-play
(4 frontier rounds x 1250 steps = same budget) on depth 1-4 x length 1-12 grid:

| arm | shallow avg | depth 3-4 avg | all 32 cells |
|---|--:|--:|--:|
| static | 0.991 | 0.325 | 0.658 |
| self-play | 0.991 | **0.984** | **0.987** |

Self-play frontier: round 0 added 8 cells including three depth-3 cells; round 1
depth-3 became 0.95-1.00 and frontier moved to 8 depth-4 cells; round 2 frontier
shrank to [(4,12)]; round 3 frontier empty, depth-4 L12 0.90-1.00. Exact samples
at depth 4, length 12: pred 351874270567 == gold, pred 100138177620 == gold.

## BPB records

See `BPB.md`: base EMA step 28,212 = **1.0379 bpb** (nats/tok 3.2673,
4.5416 bytes/token); OpenOrca SFT best = 2.1006 bpb on FineWeb validation.

## Non-transformer branch (hybrid conv/linear-attention LM)

Unified single-file hybrid: gated linear recurrence (GLR) + causal conv GLU + RoPE
attention, pattern RCARCA, SwiGLU MLPs, QK-norm. BPE corpus, ctx 384/512, held-out
bpb on identical windows.

| experiment | result |
|---|---|
| 12.3M tokens, 12.78M params | hybrid **1.8505** vs transformer 1.8954 |
| 36.9M tokens | hybrid **1.5926** vs transformer 1.6446 (gap -0.045..-0.053 at every 500-step checkpoint) |
| attribution 600 steps (R/C/A only/mix) | R 1.9595, C 1.9961, A 2.0743, mix 1.9748 |
| pattern search | RCARCA **1.8505** < RACARC 1.8619 < ARCRAC 1.8942 |
| sliding window 64/128/256 | 1.9710 / 1.9727 / 1.9741 (full attention 1.9748) |
| GLA matrix-state memory | 1.8666 (no better than GLR) |
| delta-rule memory (chunked WY, verified) | 1.8442 |
| GLR + SwiGLU/QK-norm | **1.8327** (best 12M screen) |
| Muon optimizer, 800 steps, 13M hybrid | AdamW 1.9203; Muon aux 3e-3 1.6214; Muon aux 3e-2 **1.5664** |
| Muon under matched recipe | transformer 1.6626 vs hybrid **1.5664** |

The edge over the transformer is small but stable across checkpoints; the largest
single architectural win was the SwiGLU/QK-norm block, not the memory type. A 134M
d=896/15-layer run at groklm scale is in progress.

## Architecture directions from this

1. Non-autonomous CA: per-iteration clock signal (~3k params) for phased
   algorithms (odd-even sort, long multiplication).
2. Minimal global registers: one attention step per iteration (~16k params)
   for routing-heavy tasks.
3. State-first interface: emit machine actions, render text deterministically.
4. Register machine with pointer + tape for length-general reasoning.

## Reproduce

Kernels `shem42/groklm-ca` (v2-v5) and `shem42/groklm-lenpos`; code dataset
`shem42/groklm-bpe-code`; source `reasoning/suite.py` and `kaggle_ca/test.py`.
