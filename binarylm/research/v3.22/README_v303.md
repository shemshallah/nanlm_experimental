# NaNGenesis v3.03 — Elastic associative intelligence

## Promotion policy
`train303.py` defaults to `collapsed_half` for small architectural pilots; `--mode base` exactly restores the v2.99 reference. `scale303.py` defaults to base for large-scale training. This is a provisional pilot promotion, not validation at 50M/128M. No weights promoted or bundled. The exact v3.02 archive is included under history, retaining earlier mechanisms and experiments.

## Mechanisms
`RankBank`: partition each head into four fixed coordinate subspaces, normalized gates from a zero-initialized learned selector and optional current/historical energy. Sparsemax supports exact zero gates. Prior energy is a causal cumulative statistic, and stored keys retain the gate used when they were formed. The inverse participation ratio measures effective group count, not mathematical matrix rank; no physical memory reduction in this branch. Diagnostic `last_rank` and `last_active` are last-forward scalar summaries, not whole-corpus averages, and cause device synchronization. The gating does not autonomously grow the matrix. The initial uniform learned gate reproduces the reference within numerical tolerance. Gated variants require width divisible by 16.

`CoupledBank`: combine Q and K as (Q+K)/sqrt(2), or partial symmetric mixing. `tied_half` uses half-width physical addresses, full-width values, and two redundant projected components; `collapsed_half` merges them into a single trainable linear projection at initialization. It reproduces the tied initial computation to numerical tolerance; subsequent AdamW updates are not equivalent. Both use the inherited four retention timescales and exact causal block corrective solver. Key size is rounded to a multiple of four. The collapsed model has no unused duplicate projection. At width 128, 778,624 parameters versus 926,080 reference, 50% less associative matrix storage at identical value width. No full dynamic rank growth or basis reorganization implemented.

## Findings and limitations
31 completed fresh-weight runs, 420,992 aggregate training bits, 3,316 optimizer updates. Exposure matched, not compute matched. The small and wider metadata screens and legal-text audit favor physical key compression, with tied/partially tied geometry improving further. Collapsed shared keys improve on both wider panels, the roughly parameter-matched narrower baseline, and with full older fusion enabled. The approximately 50M and 128M tied and collapsed variants passed actual CPU AdamW updates, but exposure is only 256/128 bits respectively and audit only 128 bits total. Nominal noise metrics duplicate clean in those smoke tests because no noise gaps were inserted. At 128M both candidates regress in likelihood, so no wide promotion. The 50M/128M models use slightly different widths to match parameter counts, and initialization differs with shape. The datasets are reused package metadata and legal-text panels, not broad novel language corpora. Neural-only still includes internal fast memory. No GPU, mixed precision, sustained wide training, full checkpoint recovery, or coherent generation validated. Full inherited test suite was not rerun; 11 targeted parent and new tests passed. Two initial batched shell calls timed out; unfinished arms were rerun and only complete JSON results counted. Historical archives remain unchanged. No corpus bytes included; reconstruct from supplied corpus-building scripts and manifests using matching dependencies or supply matching original corpus files. All exact hashes and arguments in result JSONs.

## Reproduction
Requires PyTorch, NumPy, Numba. From v303/ with corpus binaries supplied:
```
python -m unittest test_v302 test_v303 -v
python train303.py --mode collapsed_half --width 128 --steps 160 --batch 2 --chunk 64 --eval-bits 1024 --seed 30302 --out results303/repro.json
python train303.py --mode collapsed_half --width 128 --steps 240 --batch 2 --chunk 64 --eval-bits 1024 --seed 30303 --dev corpus/licenses292.bin --out results303/repro_legal.json
python train303.py --mode collapsed_half --width 128 --steps 160 --batch 2 --chunk 64 --eval-bits 1024 --seed 30302 --full --out results303/repro_fusion.json
python scale303.py --mode collapsed_half --width 1052 --steps 8 --chunk 32 --eval-bits 64 --seed 30304 --out results303/repro50.json
python scale303.py --mode collapsed_half --width 1684 --steps 4 --chunk 32 --eval-bits 64 --seed 30304 --out results303/repro128.json
```
Compare `--mode base` (wide reference widths 960/1536), `rect_half`, `tied_half`. For exact commands inspect per-run args.

## Completed runs
| Run | Parameters | Training bits | Clean bits/bit | Noisy bits/bit | Neural-only clean |
|---|---:|---:|---:|---:|---:|
| budget_base | 764,116 | 20,480 | 0.570707 | 0.628031 | 0.650692 |
| fusion_base | 926,080 | 20,480 | 0.578803 | 0.636386 | 0.645592 |
| fusion_collapsed_half | 778,624 | 20,480 | 0.536134 | 0.592715 | 0.597629 |
| legal_base | 926,080 | 30,720 | 0.514091 | 0.543852 | 0.702430 |
| legal_collapsed_half | 778,624 | 30,720 | 0.454779 | 0.497472 | 0.615594 |
| legal_rect_half | 827,776 | 30,720 | 0.471498 | 0.513086 | 0.636665 |
| legal_tied_half | 827,776 | 30,720 | 0.455475 | 0.497442 | 0.613904 |
| scale128_base | 127,895,296 | 128 | 1.201456 | 1.201456 | 1.334988 |
| scale128_collapsed_half | 128,134,132 | 128 | 1.241808 | 1.241808 | 1.461009 |
| scale128_tied_half | 127,780,348 | 128 | 1.238272 | 1.238272 | 1.540563 |
| scale50_base | 50,074,816 | 256 | 1.037440 | 1.037440 | 1.039870 |
| scale50_collapsed_half | 50,152,252 | 256 | 1.034205 | 1.034205 | 1.045587 |
| scale50_tied_half | 50,291,356 | 256 | 1.032851 | 1.032851 | 1.034939 |
| screen_anti | 248,128 | 10,240 | 0.665820 | 0.705831 | 0.785383 |
| screen_base | 241,984 | 10,240 | 0.661056 | 0.701987 | 0.780150 |
| screen_fixed_half | 248,128 | 10,240 | 0.665941 | 0.707950 | 0.779821 |
| screen_history | 248,128 | 10,240 | 0.658980 | 0.700258 | 0.778363 |
| screen_learned | 248,128 | 10,240 | 0.660302 | 0.701353 | 0.779186 |
| screen_novelty | 248,128 | 10,240 | 0.664273 | 0.704781 | 0.780864 |
| screen_partial | 241,984 | 10,240 | 0.654953 | 0.696299 | 0.774478 |
| screen_partial_half | 217,408 | 10,240 | 0.635188 | 0.684177 | 0.734979 |
| screen_rect_half | 217,408 | 10,240 | 0.639594 | 0.687664 | 0.739256 |
| screen_salience | 248,128 | 10,240 | 0.664710 | 0.705632 | 0.780146 |
| screen_sparse | 248,128 | 10,240 | 0.657084 | 0.698501 | 0.775873 |
| screen_tied | 241,984 | 10,240 | 0.662374 | 0.702932 | 0.779255 |
| screen_tied_half | 217,408 | 10,240 | 0.635868 | 0.684913 | 0.735622 |
| wide_base | 926,080 | 20,480 | 0.579578 | 0.636077 | 0.647775 |
| wide_collapsed_half | 778,624 | 20,480 | 0.534253 | 0.591916 | 0.597642 |
| wide_rect_half | 827,776 | 20,480 | 0.556429 | 0.619265 | 0.620705 |
| wide_sparse | 938,368 | 20,480 | 0.577802 | 0.635472 | 0.643242 |
| wide_tied_half | 827,776 | 20,480 | 0.532271 | 0.590142 | 0.595584 |
