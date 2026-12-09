# Concept geometry in a 110M language model

Checkpoint: groklm dense 110M BPE, step **28,212** (EMA), val **3.2665 / EMA 3.2571**.
Hidden width d=768, 12 layers, 32k byte-level BPE, context 4096. No training was done
for these experiments; all measurements are post-hoc.

## Method

- **Lexicon:** 10 antonym dimensions, 6 words per pole (see `concept_system.py`).
- **Contexts:** `"The word {w}"`, `"This is {w}"`, `"Consider {w}"`. The hidden state is
  the last-layer output at the final token, averaged across the three templates.
- **Direction:** `d = mean(positive) - mean(negative)`, normalized.
- **Held-out test:** leave-one-word-out. Fit the direction on 11 words, classify the
  held-out word by the sign of its projection; accuracy over 12 words. Chance = 0.5.
- **Shuffle null:** the same LOO with permuted pole labels, averaged over 100 shuffles.
- **Residualization:** project the frequency-control and length-control directions out
  of every hidden state, then refit and re-test.
- **Template transfer:** fit the direction on one template, evaluate the same words in
  the other two templates.
- **Dose response:** add `beta * mean_hidden_norm * d` to the final hidden state and
  measure the next-token logit difference between positive/negative (or
  abstract/concrete) evaluation vocabularies over 10 prompts.
- **Specificity:** compare the valence and abstraction directions against each other
  and against 10 random unit directions.

## Linear separability

| dimension | raw LOO | residualized | template transfer | shuffle |
|---|--:|--:|--:|--:|
| animacy | 1.000 | 1.000 | 1.000 | 0.436 |
| valence | 0.917 | 0.917 | 0.931 | 0.413 |
| size | 0.833 | 0.833 | 0.917 | 0.427 |
| temperature | 0.833 | 0.833 | 0.972 | 0.434 |
| time | 0.833 | 0.833 | 0.875 | 0.411 |
| brightness | 0.833 | 0.833 | 0.986 | 0.397 |
| abstraction | 0.750 | 0.750 | 1.000 | 0.428 |
| arousal | 0.667 | 0.750 | 0.972 | 0.380 |
| speed | 0.667 | 0.667 | 0.778 | 0.484 |
| difficulty | 0.667 | 0.667 | 0.889 | 0.432 |
| frequency control | 1.000 | 0.000 | 0.917 | 0.411 |
| length control | 0.750 | 0.000 | 0.944 | 0.409 |

Frequency and length directions are strong (1.000 / 0.750) but removing them leaves
every semantic dimension at its original accuracy; the controls collapse to 0.000.
The axes are not frequency or word-length artifacts.

## Dose response

Valence, mean over 10 prompts (logit(pos) − logit(neg)):

| beta | −1.00 | −0.50 | 0.00 | +0.50 | +1.00 |
|---|--:|--:|--:|--:|--:|
| logit diff | −3.58 | −0.99 | +1.61 | +4.20 | +6.79 |
| probability mass diff | −6.1% | −0.6% | +0.3% | +0.6% | +1.3% |

Abstraction (logit(abstract) − logit(concrete)):

| beta | −1.00 | 0.00 | +1.00 |
|---|--:|--:|--:|
| logit diff | −1.76 | +0.59 | +2.93 |
| probability mass diff | −0.04% | +0.03% | +0.58% |

Fitted slopes: **valence 5.19**, **abstraction 2.35** logits per unit beta.

## Causal specificity (beta = 0.5)

| direction | slope on valence | slope on abstraction |
|---|--:|--:|
| valence | **+5.19** | −0.44 |
| abstraction | −0.51 | **+2.35** |
| 10 random directions | −1.55 … +1.16 | −1.05 … +1.07 |

The valence direction is 4.5× the strongest random direction on valence, and its
abstraction effect is inside the random noise. The abstraction direction is 2.2× the
strongest random direction on abstraction, with a valence effect inside noise.

## Qualitative examples (step 28,212)

Valence, beta ±0.75:

- "The experience was" + → "a great opportunity to learn about the role of women…"
- "The experience was" − → "very much like the experience of a child who had been born
  into slavery…"
- "The movie was" + → "…The Great Gatsby…"

Abstraction, beta ±0.75:

- "The idea is" + → "to create a model of the world that will be able to predict future
  events…"
- "The concept is" + → "to create a model of the world… the model assumes…"
- "The concept is" − → "that the body can be made up of many different cells…"

## Caveats

- 6 words per pole, 12 words per dimension: LOO has high variance. The shuffle null
  (0.38–0.48) is the empirical reference, not 0.5.
- The dose response is linear partly because the output head is linear; the evidence is
  the **slope magnitude and specificity**, not the linearity.
- Template transfer reuses the same words; the held-out-word LOO is the harder test.
- One checkpoint (28,212), one tokenizer, English adjectives/nouns from FineWeb-Edu.
- The model is a base LM; these axes are correlational-causal directions in its
  next-token distribution, not a claim of human-like concepts.
