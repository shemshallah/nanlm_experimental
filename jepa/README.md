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
- **Alternating predictor/trunk updates:** the predictor is fitted from detached
  online context features. A second path evaluates that predictor with its
  parameters detached, so the same loss sends gradients through the online
  projector and into the live NaNLM trunk without co-adapting predictor weights
  in that backward pass.
- **Sequence discrimination:** task-matched cross-batch InfoNCE requires each
  context to identify its own EMA future rather than a shared horizon prototype.
  This term is active for batch sizes of at least two; batch-one runs are not
  equivalent and should not be used for the primary experiment.
- **Symbiotic geometry:** cosine invariance and cross-scale relational
  consistency complement the identity-sensitive contrastive objective.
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
  --predictor-dim 64 --context-mask-prob 0.15 \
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


## Gradient-path acceptance

The trainer periodically computes separate gradients of the JEPA and AR
objectives at the live online latent `k`, before the combined backward pass.
It reports JEPA-k norm, AR-k norm and their cosine similarity. A run must show
a finite, nonzero JEPA-k gradient; a low predictor loss alone is not evidence
that the trunk is learning. The new tests also freeze predictor parameters and
verify that JEPA still produces a nonzero context gradient, and check that the
cross-batch objective distinguishes matched from mismatched sequences.

This is an architectural candidate, not a promoted result. Accept it only after
matched native-only and JEPA runs show reproducible held-out AR BPB gains,
healthy generation, and acceptable throughput.
