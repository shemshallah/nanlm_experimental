# Bit-focal token LM

## Idea

Keep the raw bit stream as the primary input, but move the language model to
tokens:

- the existing bank/GRU binary model consumes every byte’s 8 bits and exposes a
  320-dimensional state at each byte boundary;
- a 16k byte-level BPE tokenizer supplies the token sequence;
- every token contributes **4 bit states**, sampled evenly across its byte span;
- a causal token Transformer cross-attends to that `4 x T` state sequence at
  every layer, so raw bits affect every token layer, not just the output;
- per-layer gates and bit-state dropout let early layers use noisier raw state
  while later layers rely more on token context;
- the bit encoder can be frozen or fine-tuned with a separate low learning rate.

This keeps the bit intake focal while removing the 8-bits-per-token sequence
length and the single-state readout bottleneck.

## Configuration

| Part | Value |
| --- | --- |
| Tokenizer | ByteLevel BPE, 16,000 tokens, byte fallback |
| Token model | 6 layers, d=384, 6 heads, FFN 1536 |
| Context | 512 tokens |
| Bit states per token | 4 |
| Bit encoder | state-240 bank/GRU, 320-dim state, 185k params |
| Token model params | 25.8M |
| Total params | 26.0M |

The bit encoder is the 110B state-240 checkpoint. The token model is trained on
27.8M characters / 6.7M tokens of FineWeb text.

## Training

1. Frozen bit encoder, 600 steps.
2. Continued frozen, 3,000 steps at LR 1.5e-4.
3. Bit-encoder fine-tune, 150 steps at token LR 3e-5 / bit LR 5e-5.

The bit encoder fine-tune changed token BPB from 8.709 to 8.711 — no gain. The
token model, not the bit state, is the bottleneck at this data scale.

## Results

Held-out text (last 2% of the corpus):

| Metric | Value |
| --- | ---: |
| Token BPB | **8.71 bits/token** |
| Approx. byte BPB | **~2.12 bits/byte** |
| Token accuracy | **13.1%** |
| Params | 26.0M |
| Training speed | 3.7 steps/s frozen; 0.3 steps/s with bit fine-tune |

### Scaling to 47M params / 70M tokens

| Part | Value |
| --- | --- |
| Token model | 8 layers, d=512, 8 heads, FFN 2048 |
| Params | 47.6M |
| Data | 232.7M chars / 70.4M tokens, all 21 sources |
| Steps | 6,000 (frozen bit encoder) |
| Held-out token BPB | **8.81** |
| Token accuracy | **13.5%** |

The token BPB is essentially unchanged from the 26M FineWeb model (8.71),
but this run is on a 10x more diverse and harder corpus. Sample:

> The
>
> Nos is after the negative other discbackless work from the wooden design is
> general objects. The construction of guuomal (Pels) can be often used to the
> very black couined-time andable and and the lattled a userology (na de All

More varied structure and punctuation, still invented words and no global
coherence. 70M tokens is still ~10-30x too little for a general LM.

For comparison, the 15M byte-level bit-focal model reached 2.456 bits/byte.
The BPE model is better per byte and much more text-like, at 26M params.

Sample at T=0.9, top-p 0.9:

> The  The Presseter for the year in the "ECwithrel" and many of the potential
> is some ways with a case, a top of the city is created, it were the group,
> with

It produces real words, clauses and punctuation, but still invents tokens and
lacks global coherence. This is expected at 6.7M training tokens.

## What this establishes

- Token-level bit-focal attention works: a 26M model can produce phrase-level
  English while still consuming raw bits through the bank/GRU core.
- Four states per token are enough to carry byte information into every layer.
- Fine-tuning the bit encoder for 150 steps does not help; the token model and
  data are the limiting factors.
- The architecture is 5x smaller than SmolLM2-135M. It is not yet competitive
  with it on general text; it needs far more tokens and a larger token model.

## Next

1. Train on the full 271MB raw corpus, then 1B+ tokens; the current 6.7M tokens
   is the main limitation.
2. Scale the token model to 50–100M params (d=512–640, 8–12 layers).
3. Distill SmolLM2-360M into the bit-focal student for instruction/style.
4. Add a token-only baseline at the same size to isolate the bit-state gain.
5. Keep the bit encoder frozen unless the token loss plateaus; then fine-tune at
   low LR.

## Files

- `binarylm/bitfocal.py` — bit encoder, causal state cross-attention, gates.
- `scripts/train_bitfocal_bpe.py` — BPE training, 4 states/token, resume/save.
- `scripts/generate_bitfocal_bpe.py` — token generation.
- `artifacts/bitfocal_bpe_frozen2.pt` — 26M checkpoint (3,000 steps).
- `artifacts/bpe16k.json` — tokenizer.
- `artifacts/bitfocal_bpe_sample.json` — sample output.
