# Transport-JEPA shared associative sidecar

Transport-JEPA reuses the existing `transport365.Transport` 8-byte occurrence
index. It does not build a second sparse 16-byte index or independently sample
a second corpus.

## Shared occurrence semantics

The transport index stores every 8-byte key and its original corpus position.
For a query, the sidecar:

1. Looks up the exact 8-byte suffix in the existing sorted occurrence table.
2. Verifies the preceding 1..8 bytes directly against the original raw corpus.
3. Reports exact nested 8/12/16-byte coverage from that complete 8-byte bucket.
4. Attaches native latent state and future transition values to those same
   occurrence positions.

For each occurrence at byte boundary `p`, the latent table contains
`k[p]`, `k[p+1]`, `k[p+2]`, `k[p+4]`, and `k[p+8]`. The JEPA values are
`k[p+h] - k[p]`. Within each 4096-byte temporal neighborhood, only one occurrence contributes:
the occurrence with the deepest verified suffix. Raw match counts remain
available separately from independent support and weighted effective sample
size. This prevents overlapping/repeated passages from masquerading as many
independent observations.

## Causality contract

A candidate is usable only if:

`p + max(future_offsets) < before`

The candidate's entire stored latent trajectory must precede the query boundary.
For online training, `before` is the current corpus byte coordinate. For
validation/test against a training-only memory, `before` is the training
corpus length: all indexed occurrences are training-only. The caller must not
use validation/test latents to build the memory.

## Why this also repairs transport coverage

A separate stride-sampled 16-byte index can report zero 12/16-byte coverage
even when the complete 8-byte bucket contains such matches. The new verifier
discovers from the full transport365 8-byte index and checks longer suffixes
against raw bytes. Its 8/12/16 counts therefore describe actual verified
occurrences, not the coverage of a second sparse index.

The sidecar exposes those verified counts to the caller and includes
`byte_evidence`, which partitions the full 8-byte bucket into mutually
exclusive shells: 8..11-byte matches, 12..15-byte matches, and 16-byte
matches. Each independent temporal neighborhood updates the posterior once, and each
occurrence belongs to exactly one suffix shell. This avoids both the
nested-evidence bug (12-byte subsets counted again after their 8-byte parent)
and false support inflation from overlapping repeated windows. The returned three posteriors show the
progressive contribution of each disjoint shell. The native transport repair
uses the same 4096-byte independence gap and chooses the deepest suffix match
within each neighborhood. Its transport-only prior is uniform; it deliberately
does not consult corpus-global unigram/bigram tables, which would leak future
training counts into an earlier query. The native AR law supplies the learned
prior during fusion.

## Native bank adapter

`TransportJEPAAdapter` consumes retrieved transition tensors at a native bank
pre-hook. Its scalar gain is exactly zero at initialization, so the model is
bit-identical to its parent before training. `install_bank_transition_hooks`
attaches it to selected existing `core.banks` pre-hooks, captures the raw
group tensor through the same core input-hook contract as `DelayedField`, and
delegates causal retrieval to an explicit evidence-provider callback.

The provider returns one transition trajectory and confidence per bank input
position. It must preserve the stream coordinate and causal cutoff. This is a
real native-bank injection seam, not an outer probability router. The adapter
uses a frozen low-rank signature codec (e.g. 16 dimensions) to keep the
per-byte memory bounded, then projects retrieved transitions back to the
native bank width. Build and query memory with the exact same
`adapter.signature_weight`. Keep the signature table memory-mapped and use
int8/float16 storage with recorded dequantization scales; never expand the
entire corpus into float32 RAM. The adapter is trained with native AR loss;
there is no EMA target network or separate forecast head.

## Required four-arm experiment

Use the exact same consol366c parent checkpoint, corpus hashes, stream
offsets, seed, backend, and optimizer exposure for these four arms:

1. **Original transport** — legacy Transport.read law, retained as a
   historical reference. It uses full-corpus transport statistics during
   training and is therefore noncausal; report it, but never treat it as a
   promotion-eligible result.
2. **Repaired transport** — exact-verified disjoint 8/12/16-byte evidence,
   past-only cutoff, no JEPA memory or bank adapter.
3. **Repaired + JEPA, adapter disabled** — build and validate the same frozen
   JEPA memory and index, but do not install the bank hook or train adapter
   parameters. This is the zero-effect control for the JEPA branch.
4. **Full repaired Transport-JEPA** — repaired transport fusion plus the
   trainable bounded JEPA transition adapter at the native bank.

The third arm should match repaired transport bit-for-bit; any difference is
a bug in the disabled-path wiring. The full arm must first pass the native
bank gradient and finite-gradient gates, then demonstrate lower native
held-out BPB than repaired transport to justify the JEPA contribution.

Report native held-out BPB, clean/noise panels, generation validity, verified
8/12/16-byte counts, retrieval ESS, adapter gain/update RMS, and native-bank
gradient norms. Keep shuffled-occurrence and transition-corruption tests as
separate anti-shortcut diagnostics, not as substitutes for the four primary
arms. Promote only on reproducible causal native AR improvement.

## Memory construction

`build_transport_jepa_memory.py` runs the frozen 50M/128M parent over the
training-only raw corpus and captures the selected native bank's bit-level
inputs. The adapter's frozen signature codec maps the 1052-wide bank state to
a normalized compact signature (default 16 dimensions). It stores the final
bit-level bank input at each byte boundary, not a mean over the byte: this is
the state available before the next byte and prevents within-byte lookahead.
The script first interleaves the native phase lanes back into chronological bit order, then selects the final bit-level bank input of each raw byte. This matches the live provider's byte-boundary signature exactly; it does not average the eight within-byte states. The script writes an int8 memory-mapped `[raw_bytes+1, signature_dim]` table
plus a metadata file and the exact codec weights. The int8 dequantization
scale is `1/127`.

Example (paths are supplied by the runtime):

```bash
python -u binarylm/research/v3.22/build_transport_jepa_memory.py \
  --scale 50 --device cuda --backend reference \
  --raw /path/to/wiki.train.raw \
  --checkpoint /path/to/native_parent.pt \
  --out /path/to/transport_jepa_latents.i8.npy \
  --chunk-bytes 32 --bank-index 1 --signature-dim 16
```

The native core is bit-stepped, while transport is byte-addressed.
The builder groups the eight bit positions for each raw byte and stores the
final bit's bank input as the next byte's boundary signature. It fails closed
unless the selected bank produces exactly eight states per raw byte. The corpus hash, checkpoint hash, bank index, codec seed,
dimensions, and quantization scale are recorded. Build from the same parent
checkpoint used for all matched arms; never build memory from validation/test
data or from a model updated on the evaluation stream.

## Running the repaired transport ablation

The original `Transport.read` remains the control. The repaired alternative
uses the same already-built index and changes only the retrieval law:

```python
from transport365 import Transport, DisjointTransportView, Integrated, Fusion

index = Transport(train_raw, cache_dir=transport_cache, cache_key=train_sha256)
repaired = DisjointTransportView(index)
model = Integrated(existing_base, repaired, Fusion())
```

This emits three progressive posteriors from mutually exclusive evidence
shells. In training, pass the absolute byte origin for each stream to
`read_disjoint(..., before=stream_offsets)`. Its checkpointed byte clock
advances that origin across chunks, and candidate continuations are admitted
only when their next byte is strictly before the current query boundary.
A new training stream seeds its rolling byte history from the preceding 64
training bytes; the byte clock is then checkpointed across chunks. Validation
starts with an empty context and can retrieve only from the frozen training
index. Corpus-global unigram/bigram priors are excluded from this path; otherwise
their full-corpus counts would leak future training bytes even if individual
occurrences were cutoff correctly.
Validation defaults to the frozen training-corpus boundary. A future-corpus
mutation test verifies that later indexed occurrences cannot change an
earlier query. Compare it against the original `Transport` on identical
clean/noise panels before allowing the sidecar to consume the repaired law.

## Stateful evidence provider

`TransportJEPAEvidenceProvider` implements the hook callback while keeping
stream coordinates explicit. Before each training forward, call
`begin_training_chunk(stream_offsets)`; it seeds the initial 16-byte context
from the training corpus and advances the strict cutoff per byte. For
validation/test, call `begin_external(batch_size)` once before the stream;
all retrieved occurrences then come only from the frozen training memory.

```python
provider = TransportJEPAEvidenceProvider(memory, adapter)
handles = install_bank_transition_hooks(
    model.core, adapter, provider, bank_indices=(1,)
)
optimizer = torch.optim.AdamW(
    list(model.parameters()) + list(adapter.parameters()), lr=learning_rate
)
# before each training block:
provider.begin_training_chunk(current_stream_offsets)
logp, state, extra, latent, _ = model(bits, state)
```

The adapter is an external module, so its parameters must be included in the
optimizer explicitly and its `state_dict` must be saved alongside the native
checkpoint. The provider's rolling raw-byte history, live byte-boundary
signature and next stream offsets are checkpointed too; a resumed run must not
reseed them from the frozen parent. The frozen signature codec is stored in
the adapter state and also emitted separately by the memory builder for
auditability.

The provider reconstructs each byte from the native core's eight binary input
positions, pools the corresponding eight bank-input states, and expands the
retrieved transition back across those eight positions. It includes the
current input byte in the context and uses its post-byte boundary as the
query coordinate. Training offsets are byte offsets, not bit offsets. It preserves its 16-byte history
across contiguous chunks and reseeds only when a stream offset jumps. The
operator test verifies chunk parity, nonzero historical retrieval, and
future-byte prefix invariance.

## Native trainer integration

The native trainer now accepts the frozen memory as an optional sidecar. The
memory must be built from the exact same parent checkpoint and training corpus
used by the run. Example after the memory builder completes:

```bash
python -u binarylm/research/v3.22/train342_native.py \
  --scale 50 --device cuda --precision fp32 --backend reference \
  --parent /path/to/native_parent.pt \
  --train /path/to/wiki.train.raw --valid /path/to/wiki.valid.raw \
  --steps 4096 --batch 2 --chunk 256 --start-byte 0 \
  --seed 38101 --eval-steps 64 \
  --transport-repair \
  --transport-jepa-memory /path/to/transport_jepa_latents.i8.npy \
  --transport-jepa-source-checkpoint /path/to/native_parent.pt \
  --transport-jepa-cache /path/to/transport365_cache \
  --transport-jepa-bank-index 1 \
  --checkpoint /path/to/transport_jepa_native.pt \
  --out /path/to/transport_jepa_native.json
```

The trainer checks corpus and parent hashes, includes adapter parameters in
AdamW and gradient clipping, saves adapter state with every checkpoint, and
restores it on resume. Its bank hooks are installed only after the existing
CPU/device parity probes, so the reference check remains an unmodified native
baseline. Training offsets are converted from the stream's byte offsets;
validation uses only the frozen training memory and its own causal byte stream.

Run the four required matched arms:
1. Original transport: add --transport-original.
2. Repaired transport: add --transport-repair.
3. Repaired plus JEPA with adapter disabled: add --transport-repair,
   --transport-jepa-memory, its source-checkpoint argument, and
   --transport-jepa-disable-adapter.
4. Full repaired Transport-JEPA: add --transport-repair and
   --transport-jepa-memory with its source-checkpoint argument.

The original transport arm intentionally preserves the legacy full-index law
and is noncausal during training; it is a historical diagnostic, not a
promotion candidate. The disabled JEPA arm loads and validates the same memory
but installs no bank hook and adds no adapter optimizer parameters. It should
therefore be bit-identical to repaired transport. In the full arm, the
disjoint-shell byte posterior fuses into native AR logits while the JEPA
transition adapter modifies the selected native bank input. Both use one
shared transport index. All arms must use identical parent, data, offsets,
seed, batch, chunk and optimizer exposure. No promotion is justified by
auxiliary loss or adapter activity alone; native held-out BPB, clean/noise
robustness and generation remain the acceptance gates.

## One-command four-arm runner

`run_transport_jepa_arms.sh` builds the frozen-parent memory once, reuses one
transport cache, and runs the four matched arms sequentially on the same GPU.
It intentionally requires the exact parent, seed and start-byte offset from
the previous matched JEPA experiment rather than guessing them.

```bash
export TRAIN_RAW=/path/to/wiki.train.raw
export VALID_RAW=/path/to/wiki.valid.raw
export PARENT_CKPT=/path/to/consol366c_parent.pt
export RUN_DIR=/path/to/transport_jepa_4arm
export SEED=<exact_matched_seed>
export START_BYTE=<exact_matched_start_byte>
bash binarylm/research/v3.22/run_transport_jepa_arms.sh
```

Optional environment overrides include `STEPS`, `BATCH`, `CHUNK`,
`EVAL_STEPS`, `DEVICE`, `PRECISION`, `BACKEND`, `BANK_INDEX`,
`SIGNATURE_DIM`, and `MEMORY_CHUNK_BYTES`. Defaults are 4096 steps,
batch 2, 256-bit chunks, FP32, reference backend and a 16-dimensional
signature. The four arms are sequential because they share one GPU; the
GitHub CPU preflight runs independently.
