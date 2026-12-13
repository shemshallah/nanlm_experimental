# v3.71 — Transport-primary symbiotic with prequential safety

v3.71 preserves the learned v3.70 three-way log-opinion pool and adds a second reliability layer around its *final predictive law*. It compares the fused symbiotic prediction against contextual3 using the already-tested v3.67 prequential router (temperature 0.7, decay 0.97, 1% floor).

The initial outer prior favors symbiotic (logit prior 1.0 versus 0.0 for contextual3), preserving transport's clean-domain advantage. After each bit is scored, the router updates relative expert skill. If transport-led fusion becomes worse than contextual3 under gaps/corruption, its aggregate symbiotic law loses weight; contextual3 remains an active safety partner. The current bit is always predicted before its target updates the router. During generation, router updates are frozen.

This is intentionally a wrapper, not a destructive rewrite:
- The gated native + contextual3 + transport365 log-opinion pool is unchanged.
- The native trunk and optimizer are unchanged.
- The v3.70 gate remains fitted only on training calibration data.
- The outer reliability state is separate and causal.
- The final output is one symbiotic371 law; the runner evaluates/generates only that law by default.

## Quick T4 runner

```bash
cd binarylm/research/v3.22
python -u gpu371.py \
  --device cuda --scale 50 \
  --parent /path/to/verified_gated_student.pt \
  --residual /path/to/verified_residual.pt \
  --posterior /path/to/verified_posterior.pt \
  --train /content/drive/MyDrive/NaNLM_colab/data/wiki.train.raw \
  --valid /content/drive/MyDrive/NaNLM_colab/data/wiki.valid.raw \
  --out /content/drive/MyDrive/NaNLM_colab/ckpt/symbiotic371_s50_report.json \
  --chunk 256
```

The entry point defaults to 16,384 clean bits + matched gaps-corrupted bits and one generated sample. Existing transport cache is reused when its manifest matches. Keep the exact same checkpoint and artifacts used for v3.70 so the comparison is paired. The runner asserts the checkpoint hash is unchanged.

## CPU preflight

```bash
python -m py_compile robust367.py transport365.py gpu367.py gpu370.py gpu371.py symbiotic368.py symbiotic369.py symbiotic370.py symbiotic371.py
python -u robust367.py --self-test
python -u symbiotic368.py
python -u transport365.py
python -u symbiotic369.py
python -u symbiotic370.py
python -u symbiotic371.py
python -u gpu371.py --help
```

## Acceptance criteria

Compare v3.71 to v3.70 on identical checkpoint, cache, clean/noisy offsets and corruption seed. Require:
1. Clean BPB remains close to v3.70 (target regression no worse than 0.10 BPB).
2. Noisy BPB materially improves and approaches robust367/contextual3 rather than raw transport365.
3. Outer mean weights show adaptation: symbiotic dominates clean; contextual3 gains weight on noisy spans.
4. Causal-prefix invariance, chunk-split parity, normalized laws, frozen generation state, and unchanged checkpoint all pass.
5. Report clean/noisy BPB separately, plus weight trajectories in 256-bit windows, runtime and peak RSS.

No performance claim is made until the paired T4 run completes.
