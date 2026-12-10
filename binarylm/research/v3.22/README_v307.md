# NaNGenesis v3.07 — Asynchronous developmental fields

Promotion: retain v3.03 `collapsed_half` for pilots and v2.99 as the large-scale reference. v3.06 `key_lag4_fast` and v3.07 `clock_compact` are candidates, not promoted defaults. No weights included. The complete v3.06 archive is retained byte-for-byte in history.

## Implementation
- `clock_hierarchy`: six banks write at periods (1,1,2,2,4,8), using previous event keys; all read every completed group. At steady state 43.75% fewer scheduled writes. `clock2`, `clock4` use uniform periods. `clock_hierarchy_raw` isolates the prior-event addressing; `rate_control` writes continuously at beta=.5/period. `clock_hierarchy_average` accumulates values since the preceding event. `clock_hierarchy_fast` uses beta=1; `clock_hierarchy_eventdecay` applies decay only at events. `clock_novelty` and `clock_repeat` use normalized adjacent-state cosine threshold .2 and a periodic forced event every eight steps. `clock_soft` uses a continuous novelty-dependent rate. `clock_hierarchy_lag4*` combines event acquisition with delayed coordinates. `clock_hierarchy_delay` queries using prior event addresses. The dense implementations do not skip the bank computation.
- `clock_compact`: mathematically equivalent to `clock_hierarchy` (up to floating-point error). Uses the host-side integer phase to select event indices and solve only the event submatrix. Reads every step using rectangular causal weighting. Handles chunks with no events. This is not a sparse end-to-end bank implementation. The existing base remains exactly accessible. Extra state stores previous raw/event addresses, unfinished value totals and counts, and phase counter.

## Outcome
Hierarchical writes help initial and wider integrated metrics; event-based forgetting yields a small legal-text integrated improvement but neural-only regression. Combined lag4/faster hierarchy is worse than v3.06 delayed/faster alone on the wider panel; legal combination also regresses. No promotion. Compact solver passes forward/gradient comparison, sequential recurrence, causality, streaming across short chunks, and the 27 targeted v303-v307 tests. At width 256 (3,031,552 parameters), 1 stream, 128 bits, 2 CPU threads, median of three timed forward/backward passes after one warm-up, dense 62.39 ms and 42,803,200 saved tensor bytes; compact 57.82 ms and 37,854,976 bytes. Logical tensor volume, not peak RAM; no GPU speed claim. Both wide optimizer tests completed (4 updates at 50M, 2 at 128M per arm). Mixed predictive results. No sufficient training to evaluate scaling.

## Reproduction
Extract and enter v307/. Requires torch, numpy, numba and the recorded local package metadata / license sources. Corpus bytes not redistributed; package versions may vary, check recorded hashes.
```sh
python metadata_corpus.py --out corpus
python confirmation_corpus.py
mkdir -p results292 results307
python license_corpus292.py
python -m unittest test_v303 test_v304 test_v305 test_v306 test_v307 -q
python train307.py --mode clock_hierarchy --width 96 --seed 30702 --steps 100 --chunk 64 --batch 2 --eval-bits 768 --out results307/repro.json
python scale307.py --mode clock_compact --width 1052 --seed 30704 --steps 4 --chunk 32 --eval-bits 32 --out results307/repro50.json
python scale307.py --mode clock_compact --width 1684 --seed 30704 --steps 2 --chunk 32 --eval-bits 32 --out results307/repro128.json
```
Use `--mode collapsed_half` for the matched parent. All CPU only; reused small corpus panels, different seeds/width/exposure confounded across screens. Wide audits only 64 evaluated bits (no inserted noise gaps). No full historical suite, no GPU, mixed precision or sustained training verification. Clock periods, novelty threshold and event decay were chosen experimentally, not acquired autonomously. No claimed symbol emergence. No old external full-fusion test this round.

## Completed arms
25 arms; 238,464 aggregate training bits; 1,872 optimizer updates.

| Run | Parameters | Train bits | Clean | Noise | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| legal_clock_hierarchy | 445,792 | 15,360 | 0.508959 | 0.553011 | 0.723293 |
| legal_clock_hierarchy_eventdecay | 445,792 | 15,360 | 0.508162 | 0.552205 | 0.720656 |
| legal_clock_hierarchy_lag4_fast | 445,792 | 15,360 | 0.520037 | 0.561633 | 0.737393 |
| legal_clock_novelty | 445,792 | 15,360 | 0.510922 | 0.552918 | 0.711330 |
| legal_collapsed_half | 445,792 | 15,360 | 0.510529 | 0.553924 | 0.712475 |
| legal_key_lag4_fast | 445,792 | 15,360 | 0.508609 | 0.552825 | 0.705909 |
| scale128_clock_compact | 128,134,132 | 64 | 1.207521 | 1.207521 | 1.311743 |
| scale128_collapsed_half | 128,134,132 | 64 | 1.193587 | 1.193587 | 1.283996 |
| scale50_clock_compact | 50,152,252 | 128 | 1.006053 | 1.006053 | 0.990838 |
| scale50_collapsed_half | 50,152,252 | 128 | 1.029063 | 1.029063 | 1.018176 |
| screen_clock_hierarchy | 205,120 | 5,120 | 0.811674 | 0.825953 | 0.826821 |
| screen_clock_hierarchy_average | 205,120 | 5,120 | 0.818166 | 0.831857 | 0.832364 |
| screen_clock_hierarchy_fast | 205,120 | 5,120 | 0.816427 | 0.830377 | 0.831807 |
| screen_clock_novelty | 205,120 | 5,120 | 0.839550 | 0.851050 | 0.851619 |
| screen_collapsed_half | 205,120 | 5,120 | 0.851009 | 0.862859 | 0.863617 |
| screen_rate_control | 205,120 | 5,120 | 0.830439 | 0.843515 | 0.843008 |
| wider_clock_hierarchy | 445,792 | 12,800 | 0.614418 | 0.664822 | 0.656905 |
| wider_clock_hierarchy_eventdecay | 445,792 | 12,800 | 0.613639 | 0.664185 | 0.656373 |
| wider_clock_hierarchy_lag4 | 445,792 | 12,800 | 0.610620 | 0.660192 | 0.652436 |
| wider_clock_hierarchy_lag4_eventdecay | 445,792 | 12,800 | 0.610410 | 0.660236 | 0.652243 |
| wider_clock_hierarchy_lag4_fast | 445,792 | 12,800 | 0.605020 | 0.658846 | 0.648022 |
| wider_clock_hierarchy_raw | 445,792 | 12,800 | 0.617052 | 0.666061 | 0.658611 |
| wider_collapsed_half | 445,792 | 12,800 | 0.617687 | 0.666200 | 0.659262 |
| wider_key_lag4_fast | 445,792 | 12,800 | 0.594744 | 0.650100 | 0.638088 |
| wider_rate_control | 445,792 | 12,800 | 0.618534 | 0.667001 | 0.659860 |
