# groklm bits-per-byte (bpb) protocol and first records

Bits-per-byte is the tokenizer-independent metric for comparing groklm language
models. All bpb numbers must state the protocol version.

## Protocol (BPE v1)

- Tokenizer: byte-level BPE 32,768 (`groklm-bpe-code` `tokenizer.json`).
- Validation set: held-out tail of the BPE corpus (manifest `val_start =
  9,804,201,384`; total tokens 10,004,287,127; validation 200,085,743 tokens).
- Evaluation windows: 32 non-overlapping blocks x 4 sequences x 2,048 tokens =
  262,144 tokens, starting at `val_start + 20,000` (shard 12), identical windows
  for every checkpoint.
- Loss: token cross entropy in nats/token, pad ignored, fp16 autocast.
- Bytes/token: 100,000 contiguous validation tokens at `val_start + 200,000`,
  decoded with the tokenizer skipping special tokens, measuring UTF-8 bytes:
  **454,158 bytes / 100,000 tokens = 4.5416 bytes/token** (special token fraction
  0.0023 in that sample).
- Conversion: `bits_per_token = nats / ln(2)`, `bpb = bits_per_token / 4.5416`.

## First records (kernel `shem42/groklm-bpb-eval`)

| checkpoint | step | ckpt val (nats) | measured nats/tok | bits/tok | **bpb** |
|---|--:|--:|--:|--:|--:|
| base best EMA | 28,000 | 3.2580 | 3.2685 | 4.7155 | **1.0383** |
| base EMA | 28,212 | 3.2571 | 3.2673 | 4.7137 | **1.0379** |
| OpenOrca SFT best | 5,000 | — | 6.6127 | 9.5401 | 2.1006 |
| OpenOrca SFT final | 11,222 | — | 8.3705 | 12.0761 | 2.6590 |

The SFT checkpoint was trained on OpenOrca instruction data; its bpb on FineWeb
validation is out-of-domain and records degradation/overfitting of the base
distribution (still useful as the instruction-tuned baseline).

Base training-log trajectory (same bytes/token conversion; checkpoint val used
the training eval windows at ctx 4096):

| step | val nats | EMA nats | EMA bpb |
|--:|--:|--:|--:|
| 26,000 | 3.2849 | 3.2737 | 1.0399 |
| 27,000 | 3.2754 | 3.2637 | 1.0368 |
| 28,000 | 3.2692 | 3.2580 | 1.0349 |

Note the 0.003–0.004 bpb difference between training-eval windows and the
262k-token bpb windows; always compare checkpoints under the same protocol.
Future evals should print nats/token, bytes/token, and bpb together.

## WikiText-103 raw bpb (`shem42/groklm-wikitext`)

Official HF parquet validation/test split downloaded in-kernel, reconstructed
text tokenized with the groklm BPE tokenizer. Non-overlapping ctx-2048 windows,
every token after the first scored (`scored` tokens excludes the final partial
tail window). `bpb = total_nats / ln2 / total_utf8_bytes_of_split_text`.

| split | chars | UTF-8 bytes | tokens | bytes/tok | scored | nats/tok | bits/tok | **bpb** |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| valid | 1,142,150 | 1,144,248 | 256,096 | 4.4680 | 256,000 | 3.7161 | 5.3611 | **1.1994** |
| test | 1,285,622 | 1,287,656 | 292,856 | 4.3969 | 290,816 | 3.6587 | 5.2785 | **1.1921** |

(values shown for base EMA step 28,212; base best EMA step 28,000 is 1.2000
valid / 1.1927 test). WikiText is out-of-domain for groklm (fineweb-edu
training), and uses fewer bytes/token (4.40–4.47 vs 4.54), so its bpb is higher
than FineWeb validation (1.038) for the same checkpoint.

Interpretation: FineWeb-Edu held-out **1.04 bpb** is the in-domain base score;
WikiText-103 raw is **1.19 bpb** (valid/test 1.199/1.192). OpenOrca SFT is not
worth continuing for base LM quality: held-out OpenOrca val improved
2.72 -> 2.54 but dense-reasoning exact accuracy was unchanged (2/220 vs 3/220)
and FineWeb bpb degraded to 2.10 (best) / 2.66 (final).
