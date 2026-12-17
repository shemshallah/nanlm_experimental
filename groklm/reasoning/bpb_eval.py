"""Bits-per-byte (bpb) evaluation for groklm BPE checkpoints.

Protocol:
  - validation tokens: held-out tail of the BPE corpus (manifest val_start..),
    sampled as 32 non-overlapping blocks x 4 sequences x 2048 tokens = 262,144 tokens
  - loss: cross entropy in nats/token (pad ignored) on identical windows for all models
  - bytes/token: decode 100k contiguous validation tokens with skip_special_tokens=True
    and divide UTF-8 byte length by the number of tokens included in loss
  - bpb = (nats/token / ln 2) / (bytes/token)
Also prints the bpb trajectory from the base training log using the same bytes/token.
"""
import os
import sys
import glob
import re
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

CTX = 2048
B = 4
NBLOCKS = 32
BYTE_SAMPLE = 100000


def find_code():
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'lm_model.py' in files and 'manifest.json' in files:
            return root
    raise RuntimeError('code dataset not found')


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    code = find_code()
    sys.path.insert(0, code)
    from lm_model import LMConfig, CausalLM
    tok = Tokenizer.from_file(os.path.join(code, 'tokenizer.json'))
    manifest = json.load(open(os.path.join(code, 'manifest.json')))
    counts = manifest['counts']
    shards = manifest['shards']
    cum = np.cumsum(counts)
    total = int(cum[-1])
    val_start = int(manifest['val_start'])
    print('manifest total', total, 'val_start', val_start, 'val_tokens', total - val_start, flush=True)

    paths = {}
    for i, s in enumerate(shards):
        p = glob.glob(os.path.join('/kaggle/input', '**', s), recursive=True)
        if p:
            paths[i] = p[0]
            if i >= 12:
                print('shard', i, p[0], os.path.getsize(p[0]), flush=True)
    memmaps = {i: np.memmap(p, dtype=np.uint16, mode='r') for i, p in paths.items()}
    for i, mm in memmaps.items():
        assert len(mm) == counts[i], (i, len(mm), counts[i])

    def read_global(start, n):
        out = np.empty(n, dtype=np.uint16)
        pos, g = 0, int(start)
        while pos < n:
            si = int(np.searchsorted(cum, g, side='right'))
            if si >= len(counts):
                raise RuntimeError('read past end')
            base = int(cum[si - 1]) if si > 0 else 0
            local = g - base
            take = min(n - pos, int(cum[si]) - g)
            if si not in memmaps:
                raise RuntimeError(f'shard {si} not mounted')
            out[pos:pos + take] = memmaps[si][local:local + take]
            pos += take
            g += take
        return out

    # offset inside validation near val_start, fully inside available shard 12
    off12 = int(cum[11])
    max_avail = int(cum[12]) - val_start
    print('tokens available before shard 13:', max_avail, flush=True)
    byte_start = val_start + min(200_000, max(0, max_avail - BYTE_SAMPLE - 10))
    ids_sample = read_global(byte_start, BYTE_SAMPLE).tolist()
    text = tok.decode(ids_sample, skip_special_tokens=True)
    nbytes = len(text.encode('utf-8'))
    bytes_per_token = nbytes / BYTE_SAMPLE
    specials = {tok.token_to_id(s) for s in ('<s>', '</s>', '<pad>') if tok.token_to_id(s) is not None}
    nonspec = sum(1 for i in ids_sample if i not in specials)
    print(f'BYTES sample={BYTE_SAMPLE} bytes={nbytes} bytes_per_token={bytes_per_token:.4f} '
          f'special_frac={1 - nonspec / BYTE_SAMPLE:.4f}', flush=True)

    eval_start = val_start + min(20_000, max(0, max_avail - NBLOCKS * B * (CTX + 1) - 10))
    need = NBLOCKS * B * (CTX + 1)
    raw = read_global(eval_start, need).astype(np.int64)
    raw = torch.from_numpy(raw).reshape(NBLOCKS, B, CTX + 1)
    xs = raw[:, :, :CTX]
    ys = raw[:, :, 1:]
    print('eval tokens', NBLOCKS * B * CTX, 'eval_start', eval_start, flush=True)

    def eval_ckpt(name, ckpt_path):
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        cfg = LMConfig(**ck['config'])
        model = CausalLM(cfg).to(dev).eval()
        model.load_state_dict(ck['model'])
        pad = cfg.pad_id
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for bi in range(NBLOCKS):
                x = xs[bi].to(dev)
                y = ys[bi].to(dev)
                with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
                    logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                       y.reshape(-1), ignore_index=pad, reduction='sum')
                tot += float(loss)
                cnt += int((y != pad).sum())
        nats = tot / cnt
        bits_tok = nats / math.log(2.0)
        bpb = bits_tok / bytes_per_token
        print(f'BPB {name} step={ck.get("step")} ckpt_val={ck.get("val_loss")} '
              f'nats={nats:.4f} bits_tok={bits_tok:.4f} bpb={bpb:.4f}', flush=True)
        del model
        if dev == 'cuda':
            torch.cuda.empty_cache()
        return {'name': name, 'step': ck.get('step'), 'nats': nats, 'bits_tok': bits_tok, 'bpb': bpb}

    results = []
    base_cands = sorted(glob.glob('/kaggle/input/**/groklm_dense_bpe_best_ema_step*.pt', recursive=True))
    base_cands += sorted(glob.glob('/kaggle/input/**/groklm_dense_bpe_ema_step*.pt', recursive=True))
    seen = set()
    for p in base_cands:
        if p in seen:
            continue
        seen.add(p)
        results.append(eval_ckpt(os.path.basename(p).replace('.pt', ''), p))
    for nm in ('reason_sft_best.pt', 'reason_sft_final.pt'):
        hits = glob.glob(os.path.join('/kaggle/input', '**', nm), recursive=True)
        if hits:
            results.append(eval_ckpt(nm.replace('.pt', ''), hits[0]))
        else:
            print('missing', nm, flush=True)
    print('RESULTS_JSON ' + json.dumps(results), flush=True)

    # historical trajectory from base training log
    logs = glob.glob(os.path.join('/kaggle/input', '**', 'train.log'), recursive=True)
    if logs:
        lines = open(logs[0], errors='replace').read().splitlines()
        hist = []
        for l in lines:
            m = re.search(r'EVAL step=(\d+) val=([0-9.]+) ema=([0-9.]+)', l)
            if m:
                step, val, ema = int(m.group(1)), float(m.group(2)), float(m.group(3))
                hist.append((step, val, ema, (ema / math.log(2)) / bytes_per_token))
        print('LOG', logs[0], 'eval points', len(hist), flush=True)
        for step, val, ema, bpb in hist[-12:]:
            print(f'HIST step={step} val={val:.4f} ema={ema:.4f} ema_bpb={bpb:.4f}', flush=True)
        if hist:
            step, val, ema, bpb = hist[0]
            print(f'HIST_FIRST step={step} val={val:.4f} ema={ema:.4f} ema_bpb={bpb:.4f}', flush=True)
    print('BPB DONE', flush=True)


if __name__ == '__main__':
    main()
