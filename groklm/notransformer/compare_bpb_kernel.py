"""Matched-bpb comparison: hybrid conv/SSM-style backbone + sparse attention vs
the transformer baseline, on the groklm BPE corpus validation tail.

Both arms: d=256, 6 layers, ctx 512, bs 32, 4000 steps, identical data order.
Report params, tokens, wall time, val nats/token and bits-per-byte.
"""
import os
import sys
import glob
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

CTX = 512
BS = 32
STEPS = 4000
EVAL_BATCHES = 12

CODE = None
for root, dirs, files in os.walk('/kaggle/input'):
    if 'lm_model.py' in files and 'manifest.json' in files:
        CODE = root
        break
assert CODE, 'code dir not found'
sys.path.insert(0, CODE)
from lm_model import LMConfig, CausalLM


# ---------------------------------------------------------------- hybrid model
class CausalConv(nn.Module):
    def __init__(self, d, kernel=3, dilation=1):
        super().__init__()
        self.kernel, self.dilation = kernel, dilation
        self.conv = nn.Conv1d(d, d, kernel, dilation=dilation, groups=d)
        self.point = nn.Conv1d(d, d, 1)

    def forward(self, x):
        y = x.transpose(1, 2)
        y = F.pad(y, ((self.kernel - 1) * self.dilation, 0))
        return self.point(self.conv(y)).transpose(1, 2)


class ConvBlock(nn.Module):
    def __init__(self, d, kernel=3, dilation=1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.conv = CausalConv(d, kernel, dilation)
        self.gate = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        y = self.ln1(x)
        y = self.conv(y) * torch.sigmoid(self.gate(y))
        x = x + y
        return x + self.mlp(self.ln2(x))


class AttnBlock(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, mask):
        y = self.ln1(x)
        a, _ = self.attn(y, y, y, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


def causal_mask(T, device):
    return torch.triu(torch.full((T, T), float('-inf'), device=device), diagonal=1)


class HybridLM(nn.Module):
    def __init__(self, vocab, d=256, layers=6, heads=4, attn_every=3):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        blocks, dilation = [], 1
        for i in range(layers):
            if attn_every and (i + 1) % attn_every == 0:
                blocks.append(AttnBlock(d, heads))
            else:
                blocks.append(ConvBlock(d, kernel=3, dilation=dilation))
                dilation = min(dilation * 2, 16)
        self.blocks = nn.ModuleList(blocks)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx)
        mask = causal_mask(T, idx.device)
        for b in self.blocks:
            x = b(x, mask) if isinstance(b, AttnBlock) else b(x)
        return self.head(self.ln(x))


# ---------------------------------------------------------------- data
def load_corpus():
    manifest = json.load(open(os.path.join(CODE, 'manifest.json')))
    counts = manifest['counts']
    cum = np.cumsum(counts)
    mem = {}
    for i, s in enumerate(manifest['shards']):
        hits = glob.glob(os.path.join('/kaggle/input', '**', s), recursive=True)
        if hits:
            mem[i] = np.memmap(hits[0], dtype=np.uint16, mode='r')
    def read(start, n):
        out = np.empty(n, dtype=np.uint16)
        pos, g = 0, int(start)
        while pos < n:
            si = int(np.searchsorted(cum, g, side='right'))
            base = int(cum[si - 1]) if si > 0 else 0
            take = min(n - pos, int(cum[si]) - g)
            out[pos:pos + take] = mem[si][g - base:g - base + take]
            pos += take
            g += take
        return out
    return manifest, read


def sample_windows(read, lo, hi, B, C, rng):
    starts = rng.integers(lo, hi - C - 1, size=B)
    x = np.stack([read(s, C) for s in starts]).astype(np.int64)
    y = np.stack([read(s + 1, C) for s in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def eval_bpb(model, read, val_lo, val_hi, windows, bpt, dev):
    model.eval()
    tot, cnt = 0.0, 0
    for x, y in windows:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
            logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
                              reduction='sum')
        tot += float(loss)
        cnt += y.numel()
    model.train()
    nats = tot / cnt
    return nats, nats / math.log(2) / bpt


def train_arm(name, model, read, train_hi, val_windows, bpt, dev, steps=STEPS, lr=3e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    rng = np.random.default_rng(0)
    t0 = time.time()
    model.train()
    for step in range(steps):
        x, y = sample_windows(read, 0, train_hi, BS, CTX, rng)
        x, y = x.to(dev), y.to(dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
            logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0:
            nats, bpb = eval_bpb(model, read, 0, 0, val_windows, bpt, dev)
            print(f'  {name} step {step} loss {float(loss.detach()):.4f} val {nats:.4f} bpb {bpb:.4f} '
                  f'{(time.time()-t0)/60:.1f}min', flush=True)
    nats, bpb = eval_bpb(model, read, 0, 0, val_windows, bpt, dev)
    npar = sum(p.numel() for p in model.parameters())
    print(f'RESULT {name} params={npar} steps={steps} tokens={steps*BS*CTX} '
          f'minutes={(time.time()-t0)/60:.1f} val_nats={nats:.4f} bpb={bpb:.4f}', flush=True)
    return bpb


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    tok = Tokenizer.from_file(os.path.join(CODE, 'tokenizer.json'))
    manifest, read = load_corpus()
    counts = manifest['counts']
    total = int(sum(counts))
    val_start = int(manifest['val_start'])
    print('total tokens', total, 'val_start', val_start, flush=True)
    # bytes/token on validation tail
    sample = read(val_start + 200000, 100000).tolist()
    text = tok.decode(sample, skip_special_tokens=True)
    bpt = len(text.encode('utf-8')) / 100000
    print(f'bytes_per_token {bpt:.4f}', flush=True)
    rng = np.random.default_rng(1234)
    val_lo = val_start + 20000
    val_hi = min(total, val_lo + 2000000)
    val_windows = [sample_windows(read, val_lo, val_hi, BS, CTX, rng) for _ in range(EVAL_BATCHES)]

    vocab = len(tok.get_vocab())
    torch.manual_seed(0)
    cfg = LMConfig(vocab=vocab, d=256, nhead=4, layers=6, ffn=1024, dropout=0.0,
                   max_ctx=CTX, pad_id=0, unk_id=1, bos_id=2, eos_id=3)
    tr = CausalLM(cfg).to(dev)
    print('transformer params', sum(p.numel() for p in tr.parameters()), flush=True)
    bpb_tr = train_arm('transformer', tr, read, val_start - 8, val_windows, bpt, dev)
    del tr
    if dev == 'cuda':
        torch.cuda.empty_cache()

    torch.manual_seed(0)
    hy = HybridLM(vocab, d=256, layers=6, heads=4, attn_every=3).to(dev)
    print('hybrid params', sum(p.numel() for p in hy.parameters()), flush=True)
    bpb_hy = train_arm('hybrid-conv+attn', hy, read, val_start - 8, val_windows, bpt, dev)
    print(f'COMPARE transformer {bpb_tr:.4f} bpb vs hybrid {bpb_hy:.4f} bpb', flush=True)
    print('NOTRANSFORMER DONE', flush=True)


if __name__ == '__main__':
    main()
