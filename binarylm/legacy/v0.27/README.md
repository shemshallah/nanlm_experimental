# NaNGenesis v0.27 — one billion binary observations

Completed CPU-only serial five-bank model (11,217 parameter slots, 128 state dimensions), unchanged from v0.26. Native backend, AdamW moments, recurrent lanes, previous bits and rewiring state inherited from the v0.26 ordinary-learning-rate 2,048-bit candidate. No tokenizer, model-facing segmentation, source identifier or greedy decoding.

## Experiment

- Initial lifetime: 887,226,368 bits. Primary: 54 x 2,097,152-bit chunks = 113,246,208 new bits, ending at 1,000,472,576. No loss guard. Median throughput 206,794 bits/s (one CPU thread).
- First 36 chunks: original layered environment (Python documentation + generated nursery sentences, with cryptographic noise and delayed subword relationships). After 36 chunks: 962,723,840 bits; checkpoint `pre_upstream.pt`.
- Final 18 chunks: exactly 128 of 512 blocks per chunk replaced with corpus-derived layered blocks. All other blocks unchanged from the original precomputed streams. Each replacement block contains 2,048 payload bits and 2,048 untouched `os.urandom` bits. Random insertion positions, no marker bits or model-facing layer labels. Total upstream payload 4,718,592 bits, same count of untouched noise within those replacement blocks. This is repeated exposure, not 4.7M unique text bits.
- Matched legacy control: same pre-upstream checkpoint and original 18 unmodified streams, same noise source, optimizer cadence, model, lanes, and horizon. Ends at same 1,000,472,576 bits. No loss guard. Combined primary and control new exposure 150,994,944 bits.
- Source retrieval via GitHub plugin: first 300 words of first20hours/google-10000-english (listed in NaNROUTER wordlists README), selected public-domain book excerpts from GITenberg editions of Alice's Adventures in Wonderland (Gutenberg ID 11) and Pride and Prejudice (1342). Normalized text checksums matched retrieved content. See `upstream/provenance.json`. The literal files in upstream total 7,996 bytes; repeated use was a limited pilot. Exact NaNROUTER release archive membership of the two books is unverified. No actual binary release archive was downloaded. Connector only supports text and direct container network is unavailable.

## Matched final 37.75M-bit phase

| Metric | Upstream pilot | Legacy control |
|---|---:|---:|
| Average clean bits/bit | 0.421478 | 0.418809 |
| Final clean bits/bit | 0.420073 | 0.419203 |
| Final mixed bits/bit | 0.749519 | 0.750425 |
| Final random-noise bits/bit | 1.017474 | 1.018262 |
| SymPy held-out mean clean bits/bit | 0.617500 | 0.614155 |

Pilot won 1 of 18 matched clean validation checkpoints. No promotion of corpus recipe. Both remain usable developmental checkpoints. The deep-bank causal signal is still negative after 2,048 noise bits; no claim of emergent useful deep memory. Single seed, narrow training texts, fixed validation used repeatedly, partial upstream excerpts only. No actual 10B run. All 72 consumed stream hashes, 18 modified stream regenerations, exact initial inheritance, deterministic native restoration, seeded sampling passed `verify27.py`.

## Files and continuation

- `primary/latest.pt`: enriched pilot endpoint; `matched_legacy/control/latest.pt`: matched legacy endpoint, preferred by clean loss. Both have complete optimizer states.
- `primary/report.json`, `matched_legacy/control/report.json`: every training chunk. `pre_upstream_diagnostics.json`, `primary_diagnostics.json`, `legacy_diagnostics.json`, `fresh_before27.json`, `fresh_after27.json`: causal, geometry, native sampling and fresh-text diagnostics.
- `streams/`: all original noise and actual trained packed streams; `pre_upstream/`: unmodified matched originals plus insertion masks; `upstream/`: verified text excerpts and provenance. Masks and metadata are host-only audit files. The old `episodes` field in modified stream metadata describes original generation, not the number of surviving delayed episodes after replacement.
- `layer27.py --start 36 --end 54 --verify` reproduces the modified blocks. `python verify27.py` checks consumption and restoration. Native shared library may need rebuilding on other hosts: delete `kernels.so` and import fast26 (requires PyTorch, NumPy, SciPy, g++, compatible OpenBLAS). Current numerical reference parity was inherited from v0.26; exact deterministic native restoration rerun here.

## Full NaNROUTER archive import (future network-enabled CPU host)

Confirmed GitHub release assets; these commands require GitHub CLI, network, tar with zstd, and access to the repository. Download each tag to its own directory and check the release checksum before unpacking. Do not substitute manifests for corpus text.

```sh
mkdir -p router/words router/sentences router/paragraphs
(cd router/words && gh release download wordlist-google-10000-english -R shemshallah/NaNROUTER && sha256sum -c google-10000-english.SHA256SUMS && tar --zstd -xf google-10000-english.tar.zst)
(cd router/sentences && gh release download corpora-sentences-0001 -R shemshallah/NaNROUTER && sha256sum -c sentences-0001.SHA256SUMS && tar --zstd -xf sentences-0001.tar.zst)
(cd router/paragraphs && gh release download corpora-paragraphs-0001 -R shemshallah/NaNROUTER && sha256sum -c paragraphs-0001.SHA256SUMS && tar --zstd -xf paragraphs-0001.tar.zst)
```

Locate the extracted `google-10000-english.txt` and run `python router_stream27.py --wordlist PATH --sentences router/sentences --paragraphs router/paragraphs --out router_streams --chunks 54`. It produces packed MSB-first UTF-8/noise streams, 50% untouched noise per 4096-bit block, with a global deterministic Gutenberg-ID split (80/10/10 nominal). Books 11 and 1342 are pinned to train because this pilot exposed them. This does not guarantee cross-edition deduplication or disjointness against older corpora; verify overlap separately before claiming independent evaluation. Importer tested on small local fixtures only, not actual release downloads. It is a proposed full-corpus environment, distinct from the matched pilot recipe. For continuation, stage new streams and chosen endpoint in a fresh run directory using existing `train26.py` with horizon 2048 and deep LR 1; use the endpoint as `inherited_v25.pt` (the filename is historical), plus inherited foundation files. Do not overwrite the archived run.
