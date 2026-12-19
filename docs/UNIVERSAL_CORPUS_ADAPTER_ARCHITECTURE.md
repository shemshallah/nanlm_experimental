# Universal Learning Core with Corpus-Specific Adapters

Status: architecture proposal; no model weights or canonical runtime code changed.
Base: canonical master `5d89875e4518d9f5f34acdd2d63a2fd3c1a43be9`.

## 1. Objective

Build one continuously learning model that can ingest heterogeneous corpora through specialized adapters without turning each corpus into an independent model. The universal core owns transferable representations and predictive skill. Adapters own source-specific decoding, provenance, local evidence, and reversible access to source records.

The design must support adding a corpus without rewriting the core, preserve source identity and licensing/split boundaries, and prove transfer rather than merely reward memorization.

## 2. Non-negotiable invariants

1. **One shared learner.** All adapters feed the same parameterized learning core and shared optimizer lineage. An adapter may not silently contain a separately trained general-purpose model.
2. **Causal prediction.** At position t, every feature and memory lookup is derived only from permitted information preceding the target. Evaluation targets and future bytes are never indexable.
3. **Provenance follows evidence.** Every adapter output carries source ID, source hash, split, byte/token span, adapter/schema version, and evidence origin.
4. **No hidden cross-split reuse.** Training, calibration, validation, and test ranges are explicit. A memory built from one split cannot be queried as if it were training evidence for another.
5. **No forced fusion.** Missing or invalid adapter evidence is an exact identity operation: the universal prediction remains unchanged.
6. **Versioned compatibility.** Adapter, feature, memory, and core interfaces are independently versioned and validated before loading.
7. **Reproducibility.** Dataset manifests, index manifests, code revision, core checkpoint fingerprint, optimizer state, and calibration artifacts are recorded together.
8. **No promotion by proxy.** An adapter is promoted only on frozen, untouched evaluation panels and only if the required non-regression gates pass.

## 3. System decomposition

```text
                 corpus A ── adapter A ──┐
                 corpus B ── adapter B ──┼──> shared event/feature contract
                 corpus C ── adapter C ──┘              │
                                                        v
                                            UNIVERSAL LEARNING CORE
                                           shared representation + learner
                                                        │
                                     ┌──────────────────┴─────────────────┐
                                     v                                    v
                              universal prediction                 shared latent state
                                     │                                    │
                                     └──────────────┬─────────────────────┘
                                                    v
                                      evidence arbitration / fusion
                                                    │
                                                    v
                                          final causal prediction
```

The core is the only general learner. Adapters are translators and bounded evidence stores. They may have small source-conditioned calibration parameters only when explicitly declared and evaluated; they must not become shadow language models.

## 4. Adapter contract

Every adapter implements the following logical operations:

- `describe() -> AdapterManifest`: immutable identity and compatibility metadata.
- `encode(raw, offsets) -> EventBatch`: convert source records into canonical events while preserving original offsets and reversible mappings where possible.
- `features(context, state) -> AdapterFeatures`: emit causal features for the shared core.
- `retrieve(context, query_policy) -> EvidenceBatch`: optional local evidence with explicit support counts and provenance.
- `learn(events, core_state) -> LearningBatch`: expose training events to the shared learner; the adapter does not own an independent optimizer.
- `audit(query, target_span) -> AuditRecord`: explain exactly which source records and spans contributed to an output.

### Canonical EventBatch

Minimum fields:

- `source_id`, `source_hash`, `split_id`
- `record_id`, `start_offset`, `end_offset`
- `input_ids` or raw event bytes, with declared encoding
- `target_ids` and causal mask
- `adapter_name`, `adapter_version`, `schema_version`

The event contract must not assume all future data is text. A byte/text adapter is the first implementation; other modalities can map into timestamped typed events while retaining modality-specific payloads.

### Adapter manifest

Required fields:

- stable `adapter_id` and human-readable name
- adapter semantic version and event schema version
- modality and encoding/tokenization contract
- source identity, source URI or acquisition description, license/usage terms
- cryptographic source and preprocessing hashes
- split definitions and exact excluded intervals
- normalization/preprocessing recipe and code revision
- memory format/version, shard layout, record counts, and per-shard checksums
- compatibility constraints and deterministic build parameters

Do not treat a SHA-256 hash as complete provenance: it establishes byte identity, not permission, origin, or split semantics.

## 5. Two memory planes, one learner

### Universal memory

The shared core's parameters and shared learned state. It captures reusable sequence structure, syntax, compositional regularities, and cross-domain abstractions. All sources can update it through a common objective and shared optimizer lineage.

### Adapter-local evidence memory

Optional source-indexed, causal records used for exact or approximate evidence. It can remember source-specific names, rare strings, exact continuations, domain facts, or formatting regularities. It is not independently trained to become a general model.

Each retrieved item must return:
- evidence distribution or feature payload;
- effective count / support and uncertainty;
- source and split identity;
- exact context definition and matching rule;
- index build fingerprint and exclusion policy.

A local memory may improve exact recall, but the architecture must measure how much useful knowledge remains in the universal core when the adapter is disabled. This distinguishes learning from lookup.

## 6. Evidence arbitration

Start with conservative, inspectable fusion. The core prediction is always the fallback. Local evidence may contribute only when:
- its adapter manifest is compatible;
- its source and split are permitted for the current evaluation;
- the context match is causal and exact under the declared rule;
- evidence count clears a minimum support threshold;
- calibration was fitted on training-only calibration data.

For a core distribution p and adapter evidence q, use a bounded mixture:
`p_final = (1 - w) p + w q`, with `w = 0` when evidence is absent or invalid. The initial weight function should be simple, monotonic in support, and capped. Avoid another opaque learned trust gate until the evidence itself demonstrates complementary predictive value.

Calibration must be source-aware but must not learn test-source labels or use evaluation outcomes. Record the selected weight rule and calibration split in the run manifest.

## 7. Storage and scaling

Do not make a single giant NPZ the universal adapter format. Keep the current PR #15 NPZ as a small-data/reference interchange format.

For production local memories, define a versioned shard directory:
```text
adapter/
  manifest.json
  shards/
    shard-000/
      keys.bin
      counts.bin
      shard.json
    ...
  checksums.json
```

Requirements:
- configurable shard count and routing key; do not hard-code 256 shards as a universal rule;
- immutable sorted key/count arrays per shard;
- independently checksummed shards and atomic manifest publication;
- lazy shard loading and optional memory mapping;
- incremental append/rebuild generation with no in-place mutation of a published index;
- deterministic compaction and duplicate aggregation;
- bounded build chunks, explicit disk-space estimates, and peak-RAM reporting;
- exact query parity against the in-memory reference implementation.

For the byte continuation retrieval prototype, routing by first context byte is a natural 256-way partition. That is a property of that index, not a constraint on every future adapter.

## 8. Training protocol

1. Validate and freeze each source manifest before training.
2. Split each source into train, train-only calibration, validation, and test partitions before building memories.
3. Build adapter-local evidence only from explicitly allowed training records.
4. Feed events from all enabled adapters into the shared core. Use a declared mixture schedule with per-source exposure counters; prevent the largest corpus from silently dominating.
5. Keep a single shared optimizer state for a continuing core lineage. Save source-mixture schedule, optimizer state, and per-source exposure.
6. Evaluate both the core alone and core-plus-adapters.
7. Run adapter ablations and transfer tests before any promotion.

Sampling should begin with transparent source-balanced or capped-proportional schedules. Adaptive balancing is a later hypothesis and must be evaluated against a fixed schedule, not assumed beneficial.

## 9. Evaluation matrix

Every new adapter is evaluated across these conditions:

| Condition | What it tests |
|---|---|
| Core only, source A | Core baseline on A |
| Core + adapter A, source A | Local evidence benefit |
| Core only, source B | Transfer to unseen source |
| Core + adapter A, source B | Whether A's adapter contaminates or helps B |
| Core trained on A+B, core only on A and B | Shared learning from mixed sources |
| Core trained on A+B, one adapter disabled | Retained universal knowledge |
| Leave-one-source-out training | Generalization beyond source identity |
| Source-ID ablation/permutation | Whether the core learned shortcuts |
| Wrong-context and randomized-label controls | Whether retrieval gain is genuinely causal |
| Memory removed after training | Lookup dependence versus learned transfer |

Report per-source BPB / task metric, macro average, worst-source delta, coverage, adapter evidence rate, calibration, throughput, peak RAM, disk size, and build time. Always retain the canonical four-panel regression suite.

### Promotion gates

- No leakage or provenance violations.
- Exact parity between reference and sharded retrieval.
- Positive held-out gain beyond measurement noise on the intended source.
- No unacceptable regression on any canonical panel or previously supported source.
- Gain survives randomized-label and mismatched-context controls.
- Core-only ablation quantifies retained transferable learning.
- Repeated seeds or deterministic repeated runs establish stability.
- Full artifact and manifest are reproducible.

A source-specific win is not automatically a universal-model win.

## 10. First implementation sequence

**Phase A — contract only (CPU, no model training):**
1. Add typed manifest/event/evidence dataclasses and strict validation.
2. Add a byte-sequence adapter wrapping the existing causal retrieval primitive.
3. Add deterministic manifest serialization and provenance checks.
4. Add adapter conformance tests, including causal span exclusion and malformed-manifest rejection.

**Phase B — storage:**
5. Add a sharded on-disk format with lazy loading.
6. Prove query parity against PR #15's in-memory reference on synthetic fixtures and a small real corpus slice.
7. Report realistic build RAM/disk costs before attempting the full 540 MB WikiText corpus.

**Phase C — model integration:**
8. Add a narrow adapter interface to SSCF's final routed bit predictions; do not wire retrieval to a single expert.
9. Calibrate fusion only on the declared Wiki train calibration interval, excluding that entire interval from the retrieval index.
10. Evaluate the four canonical panels plus retrieval controls.

**Phase D — universal learning:**
11. Add a second genuinely distinct corpus adapter.
12. Train the same shared core on both sources with one optimizer lineage.
13. Run cross-source, adapter-disable, and leave-one-source-out experiments.
14. Only then consider promoting a universal-core or adapter improvement.

## 11. Relationship to PR #15

PR #15 remains the causal exact-context retrieval experiment. Its current implementation is a useful byte-adapter primitive and a reference correctness implementation, not the final universal adapter system. Keep that PR's scope focused; build this contract on a separate research branch. Do not change canonical SSCF files or weights as part of this architecture proposal.

## 12. Immediate next engineering task

Implement Phase A on this branch:
- `binarylm/adapters/contracts.py`
- `binarylm/adapters/byte_retrieval.py`
- `binarylm/test_adapter_contracts.py`

Keep the first implementation dependency-light and testable without PyTorch. Do not begin full-corpus indexing until the manifest, split-exclusion, and adapter conformance tests pass.


## 13. Implementation status — 2026-12-19

- Phase A contracts and reference adapter are implemented.
- The existing causal retrieval reference is vendored on this isolated research branch and wrapped by the adapter interface.
- A disk-sharded 256-way byte index is implemented with one-partition-at-a-time aggregation, per-shard SHA-256 checksums, lazy memory-mapped query, and transactional generation publication.
- Reference-versus-sharded query parity, adapter provenance, checksum failure, overwrite, and conditional-bit evaluator parity tests are included.
- A T4 preflight script and end-to-end SSCF routed-bit evaluation harness are implemented. Fusion calibration is confined to the four train-only calibration windows; their complete byte interval is excluded from the retrieval index.
- GitHub Actions passed the adapter contract/reference/sharded tests on commit `d893479a844e7af2f14a3ed0d37aed4e55f3f56a`. The PR head subsequently advanced with workflow-only CI compilation coverage; no GPU execution has yet been performed.
- The next execution gate is a real Colab/T4 run: build the sharded index from the verified Wiki train file, run preflight, then execute the four-panel evaluation harness. Resource use and predictive metrics must be measured, not inferred from synthetic CI fixtures.
