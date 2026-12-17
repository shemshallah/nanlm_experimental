"""WikiText-103 raw bpb evaluation for groklm base checkpoints.

Downloads the official HF parquet validation/test splits, reconstructs the text,
tokenizes with groklm's BPE tokenizer, scores non-overlapping ctx-2048 windows
(all tokens after the first), and reports nats/token plus bits-per-byte over
UTF-8 bytes of the original split text.
"""
import os
import sys
import glob
import re
import math
import json
import urllib.request
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

CTX = 2048
B = 4
URLS = {
    'valid': 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/validation-00000-of-00001.parquet',
    'test': 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet',
}


def find_code():
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'lm_model.py' in files:
            return root
    raise RuntimeError('code dataset not found')


def load_wikitext(split):
    path = f'/kaggle/working/wt_{split}.parquet'
    if not os.path.exists(path):
        urllib.request.urlretrieve(URLS[split], path)
    table = pq.read_table(path)
    rows = table['text'].to_pylist()
    has_nl = any(('\n' in r) for r in rows[:200])
    text = (''.join(rows) if has_nl else '\n'.join(rows))
    return text, rows


@torch.no_grad()
def score(model, ids, pad, dev):
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    starts = list(range(0, n - CTX - 1, CTX))
    tot, cnt = 0.0, 0
    for bi in range(0, len(starts), B):
        batch_starts = starts[bi:bi + B]
        xs = np.full((len(batch_starts), CTX), pad, dtype=np.int64)
        ys = np.full((len(batch_starts), CTX), pad, dtype=np.int64)
        for k, s in enumerate(batch_starts):
            xs[k] = ids[s:s + CTX]
            ys[k] = ids[s + 1:s + CTX + 1]
        x = torch.from_numpy(xs).to(dev)
        y = torch.from_numpy(ys).to(dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
            logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
                               ignore_index=pad, reduction='sum')
        tot += float(loss)
        cnt += int((y != pad).sum())
    return tot, cnt


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    code = find_code()
    sys.path.insert(0, code)
    from lm_model import LMConfig, CausalLM
    tok = Tokenizer.from_file(os.path.join(code, 'tokenizer.json'))

    splits = {}
    for split in ('valid', 'test'):
        text, rows = load_wikitext(split)
        ids = tok.encode(text).ids
        nbytes = len(text.encode('utf-8'))
        print(f'SPLIT {split} chars={len(text)} bytes={nbytes} tokens={len(ids)} '
              f'bytes_per_token={nbytes/len(ids):.4f} rows={len(rows)}', flush=True)
        splits[split] = (text, ids, nbytes)

    ckpts = []
    ckpts += sorted(glob.glob('/kaggle/input/**/groklm_dense_bpe_best_ema_step*.pt', recursive=True))
    ckpts += sorted(glob.glob('/kaggle/input/**/groklm_dense_bpe_ema_step*.pt', recursive=True))
    seen = set()
    for p in ckpts:
        if p in seen:
            continue
        seen.add(p)
        ck = torch.load(p, map_location='cpu', weights_only=False)
        cfg = LMConfig(**ck['config'])
        model = CausalLM(cfg).to(dev).eval()
        model.load_state_dict(ck['model'])
        name = os.path.basename(p).replace('.pt', '')
        for split in ('valid', 'test'):
            text, ids, nbytes = splits[split]
            tot, cnt = score(model, ids, cfg.pad_id, dev)
            nats = tot / cnt
            bits_tok = nats / math.log(2)
            bpb = tot / math.log(2) / nbytes
            print(f'WIKITEXT {split} {name} step={ck.get("step")} scored={cnt} '
                  f'nats_tok={nats:.4f} bits_tok={bits_tok:.4f} bpb={bpb:.4f}', flush=True)
        del model
        if dev == 'cuda':
            torch.cuda.empty_cache()
    print('WIKITEXT DONE', flush=True)


if __name__ == '__main__':
    main()
