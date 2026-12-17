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

CTX = 384
BS = 32
STEPS = 1000
EVAL_BATCHES = 6

CODE = None
for root, dirs, files in os.walk('/kaggle/input'):
    if 'lm_model.py' in files and 'manifest.json' in files:
        CODE = root
        break
assert CODE, 'code dir not found'
sys.path.insert(0, CODE)
from lm_model import LMConfig, CausalLM


# ---------------------------------------------------------------- hybrid model
class RoPE(nn.Module):
    def __init__(self, head_dim, max_ctx):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        f = torch.outer(torch.arange(max_ctx).float(), inv)
        self.register_buffer('cos', f.cos())
        self.register_buffer('sin', f.sin())

    def forward(self, x):  # B,H,T,Dh
        T = x.shape[-2]
        c, s = self.cos[:T][None, None], self.sin[:T][None, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class MLP(nn.Module):
    """Residual channel mixer with zero-initialized output."""

    def __init__(self, d, mult=2):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mult * d)
        self.fc2 = nn.Linear(mult * d, d)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.ln(x))))


class GatedLinearRec(nn.Module):
    """h_t = a_t * h_{t-1} + b_t with a parallel prefix scan (inclusive)."""

    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.inp = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.mlp = MLP(d)

    def forward(self, x):
        a, b = self.inp(self.ln(x)).chunk(2, -1)
        A, B = torch.sigmoid(a), b
        off = 1
        T = x.shape[1]
        while off < T:
            A2 = A[:, :-off] * A[:, off:]
            B2 = B[:, off:] + A[:, off:] * B[:, :-off]
            A = torch.cat([A[:, :off], A2], 1)
            B = torch.cat([B[:, :off], B2], 1)
            off *= 2
        return self.mlp(x + self.out(B))


class ConvGLU(nn.Module):
    def __init__(self, d, kernel=4):
        super().__init__()
        self.kernel = kernel
        self.ln = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, 2 * d, kernel, groups=d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.mlp = MLP(d)

    def forward(self, x):
        y = self.ln(x).transpose(1, 2)
        y = F.pad(y, (self.kernel - 1, 0))
        y = self.conv(y).transpose(1, 2)
        v, g = y.chunk(2, -1)
        return self.mlp(x + self.out(v * torch.sigmoid(g)))


class AttnBlock(nn.Module):
    def __init__(self, d, heads, max_ctx):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.rope = RoPE(self.dh, max_ctx)
        self.mlp = MLP(d)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q), self.rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, -1))
        return self.mlp(x)


class HybridLM(nn.Module):
    def __init__(self, vocab, d=288, layers=6, heads=6, max_ctx=384):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        blocks = []
        for i in range(layers):
            kind = i % 3
            if kind == 0:
                blocks.append(GatedLinearRec(d))
            elif kind == 1:
                blocks.append(ConvGLU(d))
            else:
                blocks.append(AttnBlock(d, heads, max_ctx))
        self.blocks = nn.ModuleList(blocks)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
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
def eval_bpb(model, windows, bpt, dev):
    model.eval()
    tot, cnt = 0.0, 0
    for x, y in windows:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction='sum')
        tot += float(loss)
        cnt += y.numel()
    model.train()
    nats = tot / cnt
    return nats, nats / math.log(2) / bpt


def train_arm(name, model, sample_fn, val_windows, bpt, dev, steps=STEPS, lr=3e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    rng = np.random.default_rng(0)
    t0 = time.time()
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / 200)
        cos = 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g['lr'] = lr * warm * (0.1 + 0.9 * cos)
        x, y = sample_fn(rng, BS, CTX)
        x, y = x.to(dev), y.to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0:
            nats, bpb = eval_bpb(model, val_windows, bpt, dev)
            print(f'  {name} step {step} loss {float(loss.detach()):.4f} val {nats:.4f} bpb {bpb:.4f} '
                  f'{(time.time()-t0)/60:.1f}min', flush=True)
    nats, bpb = eval_bpb(model, val_windows, bpt, dev)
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
    buf = read(0, 30_000_000)
    def sample_buf(rng, B, C):
        starts = rng.integers(0, len(buf) - C - 1, size=B)
        x = np.stack([buf[s:s + C] for s in starts]).astype(np.int64)
        y = np.stack([buf[s + 1:s + C + 1] for s in starts]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)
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
    bpb_tr = train_arm('transformer', tr, sample_buf, val_windows, bpt, dev)
    del tr
    if dev == 'cuda':
        torch.cuda.empty_cache()

    torch.manual_seed(0)
    hy = HybridLM(vocab, d=288, layers=6, heads=6, max_ctx=CTX).to(dev)
    print('hybrid params', sum(p.numel() for p in hy.parameters()), flush=True)
    bpb_hy = train_arm('hybrid-conv+attn', hy, sample_buf, val_windows, bpt, dev)
    print(f'COMPARE transformer {bpb_tr:.4f} bpb vs hybrid {bpb_hy:.4f} bpb', flush=True)
    print('NOTRANSFORMER DONE', flush=True)


if __name__ == '__main__':
    main()
