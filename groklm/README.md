# groklm — dense language-model experiments

Part of `nanlm_experimental`. groklm is the dense language-model path: a decoder-only
transformer trained on packed FineWeb-Edu, with a 32k **byte-level BPE** vocabulary
(no `<unk>`), 4096-token context, and **no routing, MoE, or conditional capacity**.
The dense block is the foundation; every architectural add-on tested so far (MoE,
shared MoE, hash routing, low-rank residuals, product-key memory, latent MTP,
recurrent depth, factorized head) lost at matched compute.

## Current checkpoint

| item | value |
|---|---|
| model | dense 110M (d=768, 12 layers, ffn=3072, tied 32k head) |
| data | FineWeb-Edu sample/10BT, 9.3B words → 10,004,287,127 BPE tokens |
| context | 4096 |
| training | 2 × 6h Kaggle T4 sessions (fp16), resumable |
| step | **28,212** |
| val / EMA | **3.2665 / 3.2571** |
| target | 33,500 steps (2.2B tokens) |
| checkpoint | `shem42/groklm-dense-bpe110m` on Kaggle |
| code/tokenizer | `shem42/groklm-bpe-code` on Kaggle; this directory |

The model is a **base LM**, not instruction-tuned. It writes fluent, formatted text
and has real concept geometry, but facts and reasoning are unreliable at this size.

## Concept system

By default the controller parses instruction cues ("be more positive",
"explain simply", "be more abstract", ...) and applies the matching direction
automatically; flags are only for experiments. The directions are built lazily per
concept and can be cached.

`concept_system.py` builds linear concept directions from antonym word pairs, measures
their effect on next-token logits, and steers generation by adding
`beta * mean_hidden_norm * direction` to the final hidden state.

```bash
python concept_system.py --selftest --checkpoint /path/to/ema_step28212.pt \
    --tokenizer tokenizer.json
python concept_system.py --prompt "Be more positive: The movie was"      # auto directive
python concept_system.py --prompt "Be more abstract: The idea is"        # auto directive
python concept_system.py --prompt "Explain simply: The concept is"       # auto directive
python concept_system.py --prompt "The movie was" --concept valence --beta 0.6  # experiment
python concept_system.py --list
```

The self-test checks the valence/abstraction dose slopes, the cross-axis specificity
against random directions, and prints steered samples. On the step-28,212 checkpoint:

| axis | slope (logits / beta) | random-direction max |
|---|--:|--:|
| valence | **+5.19** | 1.16 |
| abstraction | **+2.35** | 1.07 |

Valence steering moves valence logits with an abstraction effect inside noise;
abstraction steering does the converse. Full tables, LOO separability, frequency/length
residualization, and caveats: [`docs/CONCEPT_PROBE.md`](docs/CONCEPT_PROBE.md).

Available dimensions: size, valence, temperature, speed, time, abstraction, animacy,
difficulty, brightness, arousal.

## Reasoning / tool loop

`reasoning/loop.py` is a general tool loop: a deterministic router sends arithmetic to
a safe AST calculator, `python:` questions to a sandboxed subprocess, and other
questions to a BM25 retriever. The tool observation is the ground truth; the LM
explains it. `reasoning/bench.py` compares direct generation against the loop on 12
questions (arithmetic, Python, retrieval). The model-driven mode (`run_model`) also
parses `<calc>`, `<py>`, `<search>` tags when the LM can emit them.

Baseline at step 28,212: **direct 0/12, tool 12/12, explain 1/12**. The tools are
reliable; the 110M cannot integrate the observation. `reasoning/synth.py` generates
synthetic tool-integration + chain-of-thought data and `reasoning/sft.py` fine-tunes
the checkpoint on it, re-measuring the same bench (`tool` and `cot` exact match).

## Dense reasoning corpus

`reasoning/dense.py` generates 60k pure-reasoning examples (11 categories:
multi-step arithmetic with decomposition traces, 1-/2-step word problems,
linear algebra, sequences, gcd/lcm/remainder, percent/rate/average, ordering
and boolean logic, permutations/combinations/probability, code evaluation).
Every trace is computed by the generator and was verified (72,058 equations,
0 mismatches). The held-out test set is balanced across categories.

## Reasoning sidecar (experiment)

`reasoning/sidecar.py` adds three extra transformer blocks (~21M params) on top of
the 110M base, zero-initialized so the model is unchanged at start. Phase
`sidecar` freezes the base and trains only the extra blocks on chain-of-thought
word problems. Phase `joint` unfreezes everything at low LR so the base learns
to use the sidecar. Phase `distill` transfers the joint teacher back into a plain
110M student (CE + KL). Each phase evaluates held-out CoT exact-match; the
plain CoT-SFT baseline is 35/100.

## Latent reasoning sidecar

 dedicates the same 3 extra blocks (~21M) plus a small
projection to *latent* reasoning: k continuous thought tokens (the last hidden
state fed back as the next token embedding) are computed before the answer,
Coconut-style. The base stays frozen and the model is unchanged when latents
are unused.  then unfreezes everything to incorporate it.

## Symbiotic sidecar v2

 allocates ~45M extra parameters tied together:
shared recurrent blocks (applied  times), state/place/digit
embeddings, and a verifier head (d -> 256 -> 1). The base trunk is frozen in
the  phase;  unfreezes everything;  transfers the
joint teacher back into a plain 110M student (CE + KL). Total 154.8M < 200M.

## Layout

```
concept_system.py     concept directions, dose response, steering, self-test
lm_model.py           dense decoder (RoPE, tied embeddings, BPE vocab)
train_lm.py           sharded-uint16 trainer, grad accumulation, fp16/bf16, EMA
prep_data.py          word-level preprocessing (legacy path)
build_bpe.py          byte-level BPE tokenizer + corpus builder
concept/              probe / steer / dose / specificity experiment scripts
reasoning/            general tool loop (calc / python / retrieval) + benchmark
sidecar.py (in reasoning/)  ~21M reasoning sidecar: train-on-reasoning-only,
                      then joint incorporation, then distillation back to 110M
docs/                 CONCEPT_PROBE.md, RADICAL_IDEAS.md, DENSE_SYMBIOSIS.md, KNN_REPORT.md
results/              probe and specificity JSON results
```

## Reproducing the concept probe

The probes run on a CPU or GPU kernel with two inputs: the code/tokenizer dataset and
the checkpoint dataset. `concept/probe.py` does the leave-one-word-out separability
test; `concept/dose.py` and `concept/cross.py` do the dose response and specificity
tests; `concept/steer.py` generates qualitative steered samples. They are standalone
scripts that locate `lm_model.py` and the highest `*ema_step*.pt` under
`/kaggle/input`.
