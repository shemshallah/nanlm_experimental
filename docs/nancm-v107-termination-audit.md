# NaNCM v107 termination audit (2026-11-28)

Status: diagnostic only; no checkpoint promotion. v108 repaired fusion, v109 completion calibration and its independent completion audit were still executing when this audit was recorded.

## Provenance

- Original v106: run 46177595715, artifact 15277220956.
- v107: run 46183262562, artifact 15278917096.
- Natural short-answer regression panel: run 46178992375, artifact 15276199550.
- Source architecture: v108 source snapshot aa6330ecc90c75e51aa6ddcc70f42c76ffd69894, inherited Chat106.
- CPU PyTorch, one thread, frozen parameters. The original 24 greedy v107 outputs replayed byte-for-byte, including EOT status.
- These are reused evaluation panels, not new independent test data or calibration data.

## Autonomous termination-only intervention

Scale the probability of EOT before greedy argmax; leave all other relative byte probabilities and recurrent updates unchanged. All prompts use the same 96-byte budget. This is a diagnostic intervention, not an accepted decoder. Reference recall is multiset ASCII alphanumeric token overlap divided by reference-token count. Premature-stop proxy: EOT and reference >=4 tokens and generated token count <25% of reference count.

| EOT multiplier | EOT /24 | Median bytes | Reference recall | Token F1 | Word trigram repetition | Byte 4-gram repetition | Premature /24 | Max identical-byte run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17 | 18 | .154774 | .199105 | .068684 | .116563 | 13 | 2 |
| .5 | 14 | 42.5 | .183924 | .224060 | .111690 | .196589 | 9 | 2 |
| .25 | 11 | 96 | .183924 | .214963 | .194131 | .280967 | 7 | 3 |
| .125 | 8 | 96 | .207734 | .217228 | .229584 | .355788 | 6 | 76 |

A uniform EOT reduction exposes some additional content but reintroduces recurrence. Do not select a production multiplier from this reused panel.

## Teacher-forced probability decomposition

Use actual reference prefixes, not generated histories. For non-EOT target b, split the NLL exactly into -log2 P(b | not EOT) and -log2(1-P(EOT)). For the terminal target, use -log2 P(EOT). Report the first two terms per content byte and the terminal term per reference ending. Predictions at each position remain causal.

| Panel | Version | Content bytes | Conditional content BPB | Nonterminal stopping BPB | Terminal bits/ending | Total BPB | Content byte top1 | Content byte top5 | EOT argmax at content positions | EOT argmax at true ending |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Archive (24) | v106 | 3007 | 1.801766 | .012997 | 2.142414 | 1.817358 | .644164 | .878949 | 15 | 7 |
| Archive (24) | v107 | 3007 | 1.811772 | .072373 | .916443 | 1.876482 | .630861 | .874293 | 103 | 19 |
| Short (32) | v106 | 981 | 1.545093 | .004823 | 3.543935 | 1.612907 | .713558 | .883792 | 0 | 9 |
| Short (32) | v107 | 981 | 1.536817 | .063945 | 1.098462 | 1.584895 | .703364 | .876656 | 27 | 26 |

The archive conditional content penalty changes by only .010006 bits/content byte; the nonterminal stop penalty rises by .059375. Mean EOT probability on the first quarter of reference content rises from .004499 to .038384. This implicates stopping calibration rather than wholesale destruction of byte-level language knowledge, although teacher-forced results cannot establish free-generation coherence.

Preserve v107's exact checkpoint and six optimizer histories. Evaluate v109 against both previous checkpoints, including nonterminal survival, reference recall, correct learned termination and repeated byte runs. Do not promote on termination rate alone.
