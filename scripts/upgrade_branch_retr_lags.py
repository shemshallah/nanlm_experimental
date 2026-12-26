#!/usr/bin/env python3
"""Zero-impact expansion of dense-branch historical retrieval-injection lags."""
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
    ap.add_argument('--out', default='/home/ubuntu/data/ckpt/bitfirst_unified/sscf_branch_lags.pt')
    ap.add_argument('--hist-lags', type=int, default=3)
    a = ap.parse_args()
    payload = torch.load(a.src, map_location='cpu', weights_only=False)
    if payload.get('format') != 'sscf-bitfirst-unified-v5':
        raise ValueError(f"unexpected format {payload.get('format')}")
    cfg = dict(payload['config'])
    old_lags = max(1, int(cfg.get('long_branch_retrieval_hist_lags', 1)))
    new_lags = max(old_lags, int(a.hist_lags))
    cfg['long_branch_retrieval_hist_lags'] = new_lags
    sig = inspect.signature(BitFirstUnifiedLM.__init__).parameters
    kwargs = {k: cfg[k] for k in sig if k != 'self' and k in cfg}
    for k in list(kwargs):
        if isinstance(kwargs[k], list) and ('dilations' in k or 'windows' in k or 'offsets' in k):
            kwargs[k] = tuple(int(x) for x in kwargs[k])
        if isinstance(kwargs[k], list) and k == 'retrieval_channel_mask':
            kwargs[k] = tuple(float(x) for x in kwargs[k])
    model = BitFirstUnifiedLM(**kwargs)
    src_sd = dict(payload['weights']); tgt_sd = model.state_dict(); new_sd = {}
    for k, t in tgt_sd.items():
        if k.startswith('long_branch.retr_lag_proj.'):
            # Fresh zero-init lag projections preserve exact parity.
            new_sd[k] = t.clone()
        elif k in src_sd and tuple(src_sd[k].shape) == tuple(t.shape):
            new_sd[k] = src_sd[k].clone()
        else:
            new_sd[k] = t.clone()
    res = model.load_state_dict(new_sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f'state dict mismatch {res}')
    meta = dict(payload.get('meta') or {})
    meta['branch_retr_lag_upgrade'] = {
        'source': a.src, 'old_lags': old_lags, 'new_lags': new_lags,
        'identity_init': True,
    }
    params = param_count(model)
    meta['params'] = params; meta['param_breakdown'] = param_breakdown(model)
    meta['model_config'] = dict(model.config); meta['eval_units'] = 'bits_per_byte'
    save_unified_checkpoint(a.out, model, meta)
    print('BRANCH_RETR_LAG_UPGRADE', json.dumps({
        'out': a.out, 'old_lags': old_lags, 'new_lags': new_lags,
        'params': params, 'breakdown': param_breakdown(model)}), flush=True)

if __name__ == '__main__':
    main()
