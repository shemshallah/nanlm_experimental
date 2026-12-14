# NaNLM AR-grounded predictive JEPA

This is a training-only auxiliary objective for the existing NaNGenesis
binary-language-model trunk. It preserves the native model, parameter keys,
autoregressive output law, checkpoint lineage, and inference interface.

## Why this replaces latent imitation

The previous JEPA objective asked a context representation to imitate a
learned EMA future representation. The predictor could solve that auxiliary
geometry without improving next-bit prediction; the weight sweep confirmed
that native BPB stayed flat.

The new objective is grounded in the actual task. Given only the live trunk
representation of the context prefix, a small multi-horizon predictor must
forecast the full observed future-bit trajectory, with nested prefix losses at each configured horizon. Labels are
the actual binary stream, not an embedding or teacher-generated target.

## Gradient routing

- Predictor-fit path receives detached context features and trains the
  forecasting head.
- Trunk-shaping path uses the same predictor with its parameters detached.
  Its gradients pass through the online projector into the live NaNLM banks.
- The native AR loss remains active and unchanged.
- Every 16 steps, the trainer checks nonzero gradients at both the latent tap
  and the native first-bank QKV weight. A latent-only gradient is insufficient.
- The EMA latent target encoder is no longer used by this objective. The
  compatibility factory returns an identity target module; no second trunk
  forward is performed.

The future labels are sliced strictly after the context boundary. The
forecasting head never receives future bits as inputs.

## Run

Use the exact same original 50M parent used in the failed JEPA sweep, corpus hashes, training exposure, held-out
panels, backend, precision, and seed as the native control. Batch size >=2 is
recommended, although this supervised objective does not depend on negatives.

```bash
python -m pytest jepa/tests -q
python -u jepa/train.py \
  --scale 50 --device cuda --precision fp32 \
  --parent /path/to/promoted_50m_parent.pt \
  --train /path/to/wiki.train.raw --valid /path/to/wiki.valid.raw \
  --steps 4096 --batch 2 --chunk 256 --start-byte 0 \
  --jepa-weight 0.05 --predictor-dim 64 \
  --horizons 8,16,32,64,128 \
  --checkpoint /path/to/arf_jepa50.pt --out /path/to/arf_jepa50.json
```

The auxiliary weight controls its contribution. Do not sweep it blindly:
first inspect latent/bank gradients, AR gradients, forecast accuracy/Brier,
and native BPB. If the bank-gradient gate fails, the run aborts. Promotion
requires a matched held-out native BPB improvement, no generation regression,
and acceptable throughput. Forecast accuracy alone is not a promotion
criterion.

Checkpoint metadata is versioned as NaNLM-SP-ARF-JEPA-1; old latent-JEPA
resume states are intentionally rejected. Saved native weights can still be
loaded by ordinary inference code.
