# Giving the 110M model reasoning without (real) parameter growth

Constraint: the base checkpoint stays 110M; add-ons must be training-time,
inference-time, data-side, or < ~5% parameters. Measured facts first:

- Direct answers: **0/12** on the arithmetic/Python/retrieval bench.
- Tool observations: **12/12** (calc AST, sandboxed Python, BM25 retrieval).
- The LM explaining a correct tool result: **1/12**.
- Concept axes (valence, abstraction) are causally specific but change style, not inference.

So the reasoning gap is *using an observation*, not *computing* it.

## A. Test-time compute (no parameters)

1. **Chain-of-thought SFT** - teach the format `step; step; answer`. At 110M expect
   procedural CoT (copying, one operation per step), not multi-step planning.
2. **Self-consistency** - sample k=8-16 at temperature, majority-vote the final
   answer. Only helps if per-sample accuracy is above chance; measure the gap
   between pass@1 and pass@k first.
3. **Best-of-n with a verifier** - generate n candidates, rerank. Needs a verifier
   better than the generator; a small PRM trained on process labels is the
   realistic version.
4. **Self-critique / refine** - generate, critique against the tool observation,
   regenerate. At 110M the critique is weak, but with a tool check it can still
   fix format errors.
5. **Decomposition prompting** - ask for sub-questions, answer each with a tool,
   combine. The orchestrator role fits a small model better than the solver role.
6. **Tree search (ToT/MCTS)** - only with a value function; without one it is
   expensive noise at this scale.

## B. Tools and external memory (no parameters) - already built

7. **Program-aided LM (PAL)** - emit code, run it, read the result. Done: Python
   tool 3/3.
8. **ReAct loop** - alternate thought/action/observation. The `run_model` path
   exists; the LM cannot reliably emit tags yet, so route deterministically.
9. **Retrieval of worked examples** - store solved (question, solution) pairs,
   retrieve the nearest, copy the solution pattern. Cheap and strong for
   procedural tasks.
10. **Unit-test execution** - generate code, run tests, iterate on failures. The
    environment gives the feedback the model lacks.
11. **SQL / structured query tools** - exact operations over data.

## C. Data and distillation (same weights)

12. **Synthetic CoT** - template-generated reasoning traces (in progress).
13. **Process supervision** - label each step, not just the final answer; train on
    per-step correctness.
14. **STaR / rejection sampling** - sample, keep only correct traces, retrain. A
    bootstrapping loop that works without a teacher.
15. **Teacher distillation** - if a bigger model is available (API or 0.5-1B), distill
    its traces into the 110M. The most reliable route to compressed reasoning.
16. **Curriculum** - single operation, then two, then multi-step; mix ratios by
    measured loss.
17. **Format curriculum** - answer-only, then one step, then full CoT.

## D. Small parameter additions (< 5%)

18. **Pause tokens** - insert k learned "thinking" tokens before the answer; the
    model gets extra serial compute at ~0.3M extra embedding rows.
19. **Latent / continuous thoughts (Coconut-style)** - reason in hidden space
    instead of verbalizing; a few special tokens, no new blocks.
20. **Depth recurrence on the last layers** - loop 2-3 layers 2x at inference; we
    measured 6x2 losing at matched compute, but *only at inference* on a trained
    dense net it is a different, cheaper experiment.
21. **A small verifier / PRM head** - 1-5M params on top of the frozen trunk; scores
    candidate steps. Enables best-of-n and search without touching generation.
22. **Adapters for reasoning style** - LoRA on attention/MLP to switch between
    "solve" and "verify" modes; mergeable back into the base.
23. **Fast weights / test-time adaptation** - a few gradient steps on the prompt
    context before answering.

## E. Objectives (same parameters)

24. **Auxiliary step-prediction loss** - predict the next reasoning step's hidden
    state (we tested a latent MTP variant; it lost at matched compute, but a
    step-level target is different from a token-level one).
25. **Entropy regularization** - keep exploration during CoT training so
    self-consistency has diverse samples.
26. **Contrastive correct/incorrect traces** - prefer correct reasoning over
    plausible-looking wrong reasoning (DPO on reasoning pairs).

## F. Environment and RL (same parameters, more compute)

27. **Verifiable-reward RL (GRPO/PPO)** - reward exact answers from the calculator
    or Python. Needs many rollouts; at 110M and 1 GPU this is the most
    compute-hungry option, but it is the one that actually optimizes reasoning
    rather than imitating it.
28. **Interactive environments** - code execution, games, math with feedback.

## G. Systems-level

29. **Ensemble across checkpoints / seeds** - vote over several 110M models.
30. **Self-distillation across the ensemble** - merge the ensemble back into one model.
31. **Speculative reasoning** - a small draft model proposes steps, the base verifies.

## Ranking for this setup

| rank | idea | expected gain | cost | first test |
|---|---|---|---|---|
| 1 | Tool-first orchestration + phrasing (B7-B10) | high (exact) | done | already 12/12 tools |
| 2 | CoT SFT on synthetic traces (C12, A1) | medium-limited | low | running |
| 3 | Retrieval of worked examples (B9) | medium | low | 500 exemplars, same bench |
| 4 | Self-consistency (A2) | low-medium | low | k=16 on CoT test |
| 5 | Verifier head / PRM (D21, A3) | medium | low-medium | 5M head, rerank 8 |
| 6 | Pause tokens (D18) | medium | low | 8 pause tokens |
| 7 | Teacher distillation (C15) | high | medium | needs a teacher |
| 8 | STaR loop (C14) | medium | medium | 2 rounds |
| 9 | Verifiable-reward RL (F27) | high ceiling | high | needs multi-hour GPU |
| 10 | Latent thoughts (D19) | unknown | low-medium | after CoT |

Rule: every candidate must be measured on the same bench (12 tool questions,
300 held-out CoT word problems) with pass@1, pass@k, and tool-integration accuracy.

## Update: short tests at 110M (arith suite, ~10 min each)

| test | budget | result |
|---|---|---:|
| digit SFT (aligned traces) | 3,000 ex x 2 epochs | 0/100 |
| pause tokens k=8 | 1,000 ex x 1 epoch | 0/100 |
| latent sidecar k=8 (21M) | 500 ex x 1 epoch | 0/100 |
| teacher distillation (Qwen3B, CE) | 17 rounds, 5h45m | 4/200 (baseline 5/200) |
| verbal sidecar -> joint -> distill | 6,000+1,500+1,500 | 9 -> 12 -> 12 /200 |

Arithmetic stays at 0 across all mechanisms at short budgets, while logic
reaches ~50%. The missing ingredient appears to be serial depth (see below),
not width: a fixed-depth transformer cannot run algorithms whose step count
grows with problem size unless it gets to iterate.
