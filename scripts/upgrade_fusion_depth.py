#!/usr/bin/env python3
"""Zero-impact residual capacity expansion of the deep per-bit fusion head.

Appends residual MLP blocks to fusion.deep_net output.  Each extra block's final
projection is zero-initialized, so the expanded checkpoint reproduces the source
model exactly at init while exposing fresh dense capacity for joint training.
"""
from __future__ import annotations
import argparse, inspect, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (
    BitFirstUnifiedLM, param_breakdown, param_count, save_unified_checkpoint,
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt')
    ap.add_argument('--out', default='/home/ubuntu/data/ckpt/bitfirst_unified/sscf_fusion_depth.pt')
    ap.add_argument('--extra-deep-layers', type=int, default=1)
    a = ap.parse_args()
    payload = torch.load(a.src, map_location='cpu', weights_only=False)
    if payload.get('format') != 'sscf-bitfirst-unified-v5':
        raise ValueError(f"unexpected format {payload.get('format')}")
    cfg = dict(payload['config'])
    if int(cfg.get('fusion_deep_hid', 0)) <= 0:
        raise RuntimeError('source checkpoint has no deep fusion head')
    old_extra = int(cfg.get('fusion_deep_extra_layers', 0))
    new_extra = old_extra + int(a.extra_deep_layers)
    cfg['fusion_deep_extra_layers'] = new_extra
    sig = inspect.signature(BitFirstUnifiedLM.__init__).parameters
    kwargs = {k: cfg[k] for k in sig if k != 'self' and k in cfg}
    for k in list(kwargs):
        if isinstance(kwargs[k], list) and ('dilations' in k or 'windows' in k or 'offsets' in k):
            kwargs[k] = tuple(int(x) for x in kwargs[k])
        if isinstance(kwargs[k], list) and k == 'retrieval_channel_mask':
            kwargs[k] = tuple(float(x) for x in kwargs[k])
    model = BitFirstUnifiedLM(**kwargs)
    src_sd = dict(payload['weights']); tgt_sd = model.state_dict(); new_sd = {}
    missing = []
    for k, t in tgt_sd.items():
        if k.startswith('fusion.deep_extra.'):
            # New residual blocks stay at constructor init (zero-output last linear).
            new_sd[k] = t.clone()
            if k not in src_sd: missing.append(k)
        elif k in src_sd and tuple(src_sd[k].shape) == tuple(t.shape):
            new_sd[k] = src_sd[k].clone()
        else:
            new_sd[k] = t.clone(); missing.append(k)
    res = model.load_state_dict(new_sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f'state dict mismatch {res}')
    meta = dict(payload.get('meta') or {})
    meta['fusion_depth_upgrade'] = {
        'source': a.src, 'old_extra_layers': old_extra,
        'new_extra_layers': new_extra, 'extra_deep_layers': int(a.extra_deep_layers),
        'identity_init': True,
    }
    params = param_count(model)
    meta['params'] = params; meta['param_breakdown'] = param_breakdown(model)
    meta['model_config'] = dict(model.config); meta['eval_units'] = 'bits_per_byte'
    save_unified_checkpoint(a.out, model, meta)
    print('FUSION_DEPTH_UPGRADE', json.dumps({
        'out': a.out, 'old_extra_layers': old_extra, 'new_extra_layers': new_extra,
        'params': params, 'breakdown': param_breakdown(model),
        'new_keys': len(missing)}), flush=True)

if __name__ == '__main__':
    main()
