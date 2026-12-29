#!/usr/bin/env python3
"""Zero-impact MLP width expansion of the dense long-context branch.

Expands SwiGLU hidden width in every DenseLongBlock from H to H+K by
zero-extending w13 rows and w2 columns.  New w2 columns receive small random
values while new w13 rows are zero, so at init the new hidden units produce
exactly zero output while still receiving nonzero gradients.  Exact source
model parity is preserved.
"""
from __future__ import annotations
import argparse, inspect, json, math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (
    BitFirstUnifiedLM, param_breakdown, param_count, save_unified_checkpoint,
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--extra-mlp-hidden', type=int, default=1792)
    ap.add_argument('--seed', type=int, default=1234)
    a = ap.parse_args()
    payload = torch.load(a.src, map_location='cpu', weights_only=False)
    if payload.get('format') != 'sscf-bitfirst-unified-v5':
        raise ValueError(f"unexpected format {payload.get('format')}")
    cfg = dict(payload['config'])
    if int(cfg.get('long_branch_dim', 0)) <= 0:
        raise RuntimeError('no dense long branch in source')
    old_h = int(cfg.get('long_branch_mlp_hidden', 1536))
    K = int(a.extra_mlp_hidden)
    new_h = old_h + K
    if K <= 0:
        raise ValueError('extra-mlp-hidden must be positive')
    cfg['long_branch_mlp_hidden'] = new_h
    sig = inspect.signature(BitFirstUnifiedLM.__init__).parameters
    kwargs = {k: cfg[k] for k in sig if k != 'self' and k in cfg}
    for k in list(kwargs):
        if isinstance(kwargs[k], list) and ('dilations' in k or 'windows' in k or 'offsets' in k):
            kwargs[k] = tuple(int(x) for x in kwargs[k])
        if isinstance(kwargs[k], list) and k == 'retrieval_channel_mask':
            kwargs[k] = tuple(float(x) for x in kwargs[k])
    torch.manual_seed(int(a.seed))
    model = BitFirstUnifiedLM(**kwargs)
    src_sd = dict(payload['weights']); tgt_sd = model.state_dict(); new_sd = {}
    rng = torch.Generator().manual_seed(int(a.seed))
    dim = int(tgt_sd['long_branch.blocks.0.mlp.w13.weight'].shape[1])
    for k, t in tgt_sd.items():
        if k.startswith('long_branch.blocks.') and (k.endswith('.mlp.w13.weight') or k.endswith('.mlp.w2.weight')):
            # map to source key with same prefix/suffix
            old = src_sd[k]
            v = torch.zeros_like(t)
            if k.endswith('.mlp.w13.weight'):
                # old [2H, D] -> new [2(H+K), D]: a block rows 0:H, b block rows H:2H.
                # Keep new silu gate rows (a) zero -> output exactly unchanged,
                # but give new b rows the normal init scale so dL/da is nonzero.
                v[:old_h] = old[:old_h]
                v[new_h:new_h + old_h] = old[old_h:old_h * 2]
                bound = 1.0 / math.sqrt(max(1, dim))
                # new gate rows (a) stay zero; only new b rows and w2 cols are random
                v[new_h + old_h:] = torch.empty((K, dim), dtype=v.dtype).uniform_(-bound, bound, generator=rng)
            else:
                # old [D, H] -> new [D, H+K]
                v[:, :old_h] = old
                bound = 1.0 / math.sqrt(max(1, old_h))
                v[:, old_h:] = torch.empty((dim, K), dtype=v.dtype).uniform_(-bound, bound, generator=rng)
            new_sd[k] = v
        elif k in src_sd and tuple(src_sd[k].shape) == tuple(t.shape):
            new_sd[k] = src_sd[k].clone()
        else:
            new_sd[k] = t.clone()
    res = model.load_state_dict(new_sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f'state dict mismatch {res}')
    meta = dict(payload.get('meta') or {})
    meta['branch_mlp_width_upgrade'] = {
        'source': a.src, 'old_mlp_hidden': old_h, 'new_mlp_hidden': new_h,
        'identity_init': True, 'seed': int(a.seed),
    }
    params = param_count(model)
    meta['params'] = params; meta['param_breakdown'] = param_breakdown(model)
    meta['model_config'] = dict(model.config); meta['eval_units'] = 'bits_per_byte'
    save_unified_checkpoint(a.out, model, meta)
    print('BRANCH_MLP_WIDTH_UPGRADE', json.dumps({
        'out': a.out, 'old_mlp_hidden': old_h, 'new_mlp_hidden': new_h,
        'params': params, 'breakdown': param_breakdown(model)}), flush=True)

if __name__ == '__main__':
    main()
