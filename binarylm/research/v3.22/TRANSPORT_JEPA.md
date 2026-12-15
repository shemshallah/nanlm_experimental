# Transport-JEPA shared associative sidecar

This implementation extends the existing v3.79 multi-horizon byte index. It
does not create a second independently sampled occurrence index.

## Shared record semantics

For each historical occurrence at byte boundary `p`, the existing suffix
index discovers the occurrence from raw bytes. The sidecar associates that same
position with:

- the native latent signature at boundary `p`;
- future latent states at byte offsets `p + {1,2,4,8}`;
- transition vectors `k[p+h] - k[p]`.

The query uses exact suffix discovery at 8/12/16 bytes, deduplicates positions
across nested tiers, then scores the surviving occurrences by latent cosine
similarity and bounded recency. It retrieves transitions and future states
jointly from one occurrence set.

## Causality contract

A candidate at `p` is usable only if:

`p + max(future_offsets) < before`

The strict inequality means the complete stored latent trajectory is in the
past of the query boundary. The index also uses the v3.79 exact suffix matcher,
which applies the position cutoff after isolating the complete suffix interval.

For validation/test queries against a training-only memory, set `before` to
the training corpus length: every stored record belongs to the training set.
For online training queries, `before` must be the current training byte
boundary, not the end of the corpus.

## Bank adapter

`TransportJEPAAdapter` consumes retrieved transition tensors at a native bank
pre-hook. Its scalar gain is exactly zero at initialization, so the model is
bit-identical to its parent before training. The native AR loss is the only
required training objective for this adapter. The adapter's gain and projection
receive gradients through the ordinary bank computation; no forecast head or
EMA target network exists.

The adapter is intentionally separate from the transport index. The index is
immutable/read-only; the adapter is trainable. Retrieval confidence scales the
bounded update, and an ablation sets confidence to zero.

## Native integration seam

`install_bank_transition_hooks` attaches the adapter to selected existing
`core.banks` pre-hooks. It captures the raw group tensor using the same core
input-hook contract as `DelayedField`, and delegates causal occurrence lookup
to an explicit evidence-provider callback. The provider must return one
transition trajectory and confidence per bank input position. This makes the
injection point real and testable without silently assuming corpus offsets or
stream state. The remaining production task is a stateful provider that maps
byte histories and stream coordinates to `TransportJEPAIndex.retrieve` calls.
Do not inject into the outer probability router: that would repeat the failed
auxiliary/output-level approach.

## Required experiment

Use identical parent checkpoint, corpus hashes, offsets, seed, and exposure for:

1. native control;
2. repaired transport only;
3. transport-JEPA with adapter disabled;
4. transport-JEPA with adapter enabled;
5. shuffled latent occurrence controls;
6. transition sign/position corruption controls.

Report native held-out BPB, clean/noise panels, generation validity, retrieval
support/ESS, adapter gain/update RMS, and native-bank gradient norms. Promote
only on a reproducible native AR improvement.
