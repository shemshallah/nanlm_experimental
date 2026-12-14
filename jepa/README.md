# NaNLM SP-JEPA — causal multi-scale latent prediction

This package adds a JEPA auxiliary objective to the existing NaNGenesis
binarylm architecture. It does not replace the trunk, change its parameter
names, or alter its next-bit prediction law.

## Integration

- **Online encoder:** the promoted NaNGenesis trunk and its existing causal
  latent `k`. The original autoregressive binary loss and categorical
  auxiliary loss remain intact.
- **EMA target encoder:** a frozen copy of the same trunk processes the same
  stream under `no_grad`; future `k` representations are targets only.
- **Multi-scale targets:** future windows of 8/16/32/64/128 bits, using early
  and late offsets where distinct. Each target is summarized at four scales.
- **Predictor:** a small shared MLP conditioned on context, horizon and target
  offset. It predicts latent embeddings, never future bits.
- **Symbiotic geometry:** cosine invariance plus cross-scale relational
  consistency. Variance/covariance penalties discourage representation collapse.
- **EMA:** both target trunk and target projector follow their online modules;
  target parameters never receive gradients.

The causal boundary is strict: online context features are sliced only from
positions before `context_len`; target features are consumed only by the JEPA
loss. The trainer checks that changing future bits cannot change context
prefix latents. The ordinary NaNLM next-bit law remains the only inference
output; JEPA is training-only in this first integration.

## Run

From repository root:

```bash
python -m pytest jepa/tests -q
python -u jepa/train.py \
  --scale 50 --device cuda --precision fp32 \
  --parent /path/to/promoted_50m_parent.pt \
  --train /path/to/wiki.train.raw --valid /path/to/wiki.valid.raw \
  --steps 4096 --batch 2 --chunk 256 --start-byte 0 \
  --jepa-weight 0.05 --ema-decay 0.996 \
  --horizons 8,16,32,64,128 \
  --checkpoint /path/to/jepa50.pt --out /path/to/jepa50.json
```

Use the exact parent checkpoint, corpus hashes, offsets, backend, batch, chunk,
precision and step count required by the existing NaNLM run. A resume
checkpoint must use the same JEPA configuration. `--parent` imports existing
native model weights and AdamW state when present; `--resume` restores the
complete native + JEPA + EMA + recurrent-state lineage.

The default JEPA weight is conservative. Compare a matched native-only control
against weights 0.025, 0.05 and 0.10 on identical exposure and held-out panels.
Do not promote based on JEPA loss; require lower native held-out BPB, stable
generation, causal checks and reasonable throughput/memory. The target encoder
roughly doubles trunk forward compute and adds one frozen trunk copy in memory.

## Checkpoint contract

The existing `weights` and `optimizer` entries remain the native NaNLM trunk
and optimizer. New entries are namespaced: `jepa` (including its EMA target
projector), `target_encoder`, `jepa_optimizer` and `target_state`.
Existing checkpoints remain loadable by the original trainer because their
original model keys are unchanged; JEPA checkpoints can also be read by
ordinary NaNLM inference code using only `weights`.
