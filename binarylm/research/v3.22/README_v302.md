# NaNGenesis v3.02 — Independent computational geometry

The v2.99 shared-phase, transition-encoded, literal-context operator architecture remains the maintained reference. This research adds six independently configurable bank interiors and rectangular corrective memories. No new weights or default promoted. Exact v3.01 parent archive included under history. All inherited sources and modes retained.

## Mechanisms
`elastic302.py`: each rectangular bank uses 4 heads, key dimension A/4 and value dimension D/4. Q/K/V projection dimensions are A,A,D. The existing corrective recurrence, decay schedule and strictly past write address are retained; the state is [B,4,A/4,D/4]. It is evaluated with a triangular solve and remains causal. Key width is independently configurable per bank. `CarrierBank` wraps a variable-width bank with projections onto/from a common residual carrier, adding only the bank's residual change to the carrier. The carrier is half the nominal width for asymmetric profiles; the uniform adapter is the control for that bottleneck. Early/middle/deep profiles have the same multiset of widths and same parameter budget. `rect_early`, `rect_late`, `rect_alternating` keep value width fixed and total key width unchanged. `rect_half` halves key width at fixed neural width; `rect_budget_half` expands value width to approximately compensate for saved parameters. Rounding to multiples of four means parameter counts may differ slightly. The profiles are engineered, not autonomously learned. No arbitrary shape restrictions beyond divisibility by 4 in the new reference. The rectangular implementation does not automatically activate the v3.01 temporal blend or v3.00 lags. The inherited older fusion is compatible (targeted gradient test), but the benchmark arms do not enable full external fusion.

## Findings
The short approximately 240K parameter matched-budget screen favors compressed keys and expanded values, but the wider approximately 930K test does not replicate the integrated gain. Asymmetric profiles regress. Exact-width half-key variants improve at width 64 on a second seed after 60 and 240 updates, and on a separate legal-text audit with a third seed; they regress slightly at width 128 on the longer audit. Uneven key-rank redistribution at identical total parameters is worse than the baseline. No unconditional promotion. Wide CPU optimizer smoke comparisons around 50M and 128M completed. The original longer 128M attempt was interrupted; its partial log is retained and the completed 4-update comparison uses a different seed and shorter evaluation. No conclusion about scaling law or GPU training capacity. The wide evaluations are so short that no noise gaps were inserted and the nominal noise scores duplicate clean scores. Source data are inherited metadata and legal text, not novel broad corpus; all evaluated observations are scored before online adaptation; no test-set neural optimization. Random initialization differs when projection shapes differ, even with the same seed. Small runs are matched by sensory exposure, not FLOPs. All current work CPU only. No Kaggle training, CUDA/BF16, full-width checkpoint recovery or coherent generation verified. Five new targeted tests passed; the entire inherited regression suite was not rerun. Neural-only metric still includes internal fast memory. Wide smoke tests use one stream. Full-fusion gradient tests use width 128. No learned weights bundled.

## Reproduce from v301/
```
python -m unittest test_v302
python train302.py --mode rect_budget_half --width 64 --steps 60 --batch 2 --chunk 64 --eval-bits 512 --seed 30201 --out results302/repro.json
python train302.py --mode rect_half --width 64 --steps 240 --batch 2 --chunk 64 --eval-bits 2048 --seed 30205 --out results302/repro_long.json
python scale302.py --width 960 --steps 8 --chunk 32 --eval-bits 256 --seed 30203 --mode rect_budget_half --out results302/repro50.json
python scale302.py --width 1536 --steps 4 --chunk 32 --eval-bits 64 --seed 30204 --mode rect_budget_half --out results302/repro128.json
```
Repeat each command with `--mode base` and a different output path. Requires PyTorch, NumPy, Numba. `results302/` includes argument sets, source hashes, metrics, loss histories and logs. Inherited `train301.py` remains unmodified. `train302.py` defaults to the base architecture. No new static checkpoint weights retained.

## All completed runs

| Run | Parameters | Training bits | Clean bits/bit | Noisy bits/bit | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| legal_base | 241,984 | 20,480 | 0.528268 | 0.587737 | 0.640848 |
| legal_rect_half | 217,408 | 20,480 | 0.512195 | 0.576771 | 0.615769 |
| longrank_base | 241,984 | 30,720 | 0.474301 | 0.545511 | 0.633615 |
| longrank_rect_half | 217,408 | 30,720 | 0.452635 | 0.528231 | 0.593825 |
| rank_base | 241,984 | 7,680 | 0.771365 | 0.788129 | 0.796535 |
| rank_rect_alternating | 241,984 | 7,680 | 0.785228 | 0.801588 | 0.811506 |
| rank_rect_early | 241,984 | 7,680 | 0.799212 | 0.815409 | 0.823720 |
| rank_rect_half | 217,408 | 7,680 | 0.673321 | 0.696710 | 0.708212 |
| rank_rect_late | 241,984 | 7,680 | 0.826674 | 0.834512 | 0.851412 |
| short1536_base | 127,895,296 | 128 | 1.154427 | 1.154427 | 1.260977 |
| short1536_rect_budget_half | 127,780,348 | 128 | 1.136668 | 1.136668 | 1.262766 |
| small_base | 241,984 | 7,680 | 0.820562 | 0.842145 | 0.842404 |
| small_deep | 229,888 | 7,680 | 0.831690 | 0.840236 | 0.862656 |
| small_deep_rect | 208,640 | 7,680 | 0.803562 | 0.815003 | 0.833753 |
| small_early | 229,888 | 7,680 | 0.844535 | 0.851867 | 0.869457 |
| small_middle | 229,888 | 7,680 | 0.836491 | 0.844809 | 0.867215 |
| small_rect_budget_double | 225,208 | 7,680 | 0.830970 | 0.839621 | 0.850227 |
| small_rect_budget_half | 242,404 | 7,680 | 0.714929 | 0.728165 | 0.744607 |
| small_uniform_adapter | 229,312 | 7,680 | 0.799002 | 0.816983 | 0.832286 |
| w128_base | 926,080 | 40,960 | 0.444653 | 0.521137 | 0.579893 |
| w128_deep_rect | 812,832 | 40,960 | 0.474526 | 0.546634 | 0.633279 |
| w128_rect_budget_half | 931,720 | 40,960 | 0.448405 | 0.523611 | 0.577667 |
| w128_rect_half | 827,776 | 40,960 | 0.448770 | 0.522511 | 0.583261 |
| w128_uniform_adapter | 839,008 | 40,960 | 0.473669 | 0.545777 | 0.630229 |
| wide_960_base | 50,074,816 | 256 | 0.967290 | 0.967290 | 1.105603 |
| wide_960_rect_budget_half | 50,291,356 | 256 | 0.965156 | 0.965156 | 1.081815 |

Completed runs: 26; aggregate exposure 407,808 bits; optimizer updates 2,404. Aggregate exposure counts repeated sensory data across arms.
