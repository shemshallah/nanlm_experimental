#!/usr/bin/env python3
"""Average multiple unified checkpoints (SWA) into one checkpoint."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--weights', default='')
    a = ap.parse_args()
    weights = ([float(x) for x in a.weights.split(',') if x.strip()]
               if a.weights.strip() else [1.0] * len(a.inputs))
    if len(weights) != len(a.inputs):
        raise ValueError('weights count mismatch')
    tot = sum(weights)
    weights = [w / tot for w in weights]
    acc = None
    meta = None
    cfg = None
    for w, path in zip(weights, a.inputs):
        p = torch.load(path, map_location='cpu', weights_only=False)
        if meta is None:
            meta = dict(p.get('meta') or {}); cfg = dict(p['config'])
        sd = p['weights']
        if acc is None:
            acc = {k: v.detach().float().clone() * w if v.is_floating_point()
                   else v.detach().clone() for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if acc[k].is_floating_point():
                    acc[k] += v.detach().float() * w
                else:
                    if not torch.equal(acc[k], v):
                        # non-floating buffers should be identical
                        acc[k] = v.detach().clone()
    # cast averaged tensors back to original dtype from first input
    p0 = torch.load(a.inputs[0], map_location='cpu', weights_only=False)
    sd0 = p0['weights']
    for k in list(acc.keys()):
        acc[k] = acc[k].to(dtype=sd0[k].dtype)
    meta['checkpoint_average'] = {
        'inputs': list(a.inputs), 'weights': weights,
    }
    out = {'format': p0['format'], 'config': cfg, 'weights': acc, 'meta': meta}
    torch.save(out, a.out)
    print('AVERAGED', json.dumps({'out': a.out, 'inputs': len(a.inputs),
                                  'weights': weights}), flush=True)

if __name__ == '__main__':
    main()
