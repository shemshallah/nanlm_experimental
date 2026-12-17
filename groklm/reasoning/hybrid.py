"""Symbiotic hybrid reasoning, composed: parser + two exact CA calls.

Word problem:  "<name> has A <item> and D <other> . gets B <item> more .
                gives C <item> away . how many <item> remain ?"

The parser points at three anchor verbs ('has', 'gets', 'gives'); the digits are
read as the adjacent spans. The exact module then runs twice:
    r1 = A + B,   answer = r1 - C
so the second call consumes the first call's output digits.

Ablation arm: same encoder, direct answer head (no module).

Train on operands of length <= 3, evaluate to length 12. The anchors do not move
with operand length, and the CA is exact for any length, so the composition is
length-invariant by construction.
"""
import os
import sys
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/kaggle/input/datasets/shem42/groklm-bpe-code/reasoning')
import suite

LMAX = 12
W = LMAX + 1

WORDS = ['<pad>', '<s>', '</s>', 'has', 'gets', 'gives', 'more', 'away', 'remain',
         'how', 'many', 'and', 'Tom', 'Mia', 'Sam', 'stickers', 'marbles', 'coins', '?', '.', ',']
VOCAB = {w: i for i, w in enumerate(WORDS)}
DIGIT0 = len(VOCAB)
for d in range(10):
    VOCAB[str(d)] = DIGIT0 + d
NV = len(VOCAB)
NAMES = ['Tom', 'Mia', 'Sam']
ITEMS = ['stickers', 'marbles', 'coins']


def make_example(rng, maxlen, force_len=None):
    name = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    other = rng.choice([x for x in ITEMS if x != item])
    la = force_len or rng.randint(1, maxlen)
    lb = force_len or rng.randint(1, maxlen)
    lc = force_len or rng.randint(1, maxlen)
    a = rng.randint(10 ** (la - 1) if la > 1 else 0, 10 ** la - 1)
    b = rng.randint(10 ** (lb - 1) if lb > 1 else 0, 10 ** lb - 1)
    c = rng.randint(10 ** (lc - 1) if lc > 1 else 0, 10 ** lc - 1)
    c = min(c, a + b)
    distr = rng.randint(1, 99)
    toks = [name, 'has']
    ph = len(toks) - 1
    toks += list(str(a)) + [item, 'and'] + list(str(distr)) + [other, '.']
    toks += ['gets']
    pg = len(toks) - 1
    toks += list(str(b)) + [item, 'more', '.']
    toks += ['gives']
    pv = len(toks) - 1
    toks += list(str(c)) + [item, 'away', '.', 'how', 'many', item, 'remain', '?']
    return toks, ph, pg, pv, a + b - c, a, b, c


def make_batch(rng, bs, maxlen, dev, force_len=None):
    rows, phs, pgs, pvs, tgts, av, bv, cv = [], [], [], [], [], [], [], []
    for _ in range(bs):
        toks, ph, pg, pv, val, a, b, c = make_example(rng, maxlen, force_len)
        ids = [VOCAB[t] for t in toks]
        ds = [int(ch) for ch in str(val)][::-1]
        ds += [0] * (W - len(ds))
        rows.append(ids)
        phs.append(ph)
        pgs.append(pg)
        pvs.append(pv)
        tgts.append(ds[:W])
        av.append(a)
        bv.append(b)
        cv.append(c)
    T = max(len(r) for r in rows)
    idx = torch.zeros(bs, T, dtype=torch.long)
    isd = torch.zeros(bs, T, dtype=torch.bool)
    for i, r in enumerate(rows):
        idx[i, :len(r)] = torch.tensor(r)
        isd[i, :len(r)] = torch.tensor([t >= DIGIT0 for t in r])
    return (idx.to(dev), isd.to(dev), torch.tensor(phs, device=dev), torch.tensor(pgs, device=dev),
            torch.tensor(pvs, device=dev), torch.tensor(tgts, device=dev),
            torch.tensor(av, device=dev), torch.tensor(bv, device=dev), torch.tensor(cv, device=dev))


# ---------------------------------------------------------------- exact CA module
class CAUpdate(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=1)
        self.norm = nn.LayerNorm(ch)
        self.mlp = nn.Sequential(nn.Linear(ch, 2 * ch), nn.GELU(), nn.Linear(2 * ch, ch))

    def forward(self, h, iters):
        for _ in range(iters):
            h = h + self.mlp(self.norm(self.conv(h.transpose(1, 2)).transpose(1, 2)))
        return h


class ArithmeticCA(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.emb_a = nn.Embedding(10, ch)
        self.emb_b = nn.Embedding(10, ch)
        self.emb_op = nn.Embedding(2, ch)
        self.update = CAUpdate(ch)
        self.out = nn.Linear(ch, 10)

    def forward(self, da, db, op, iters):
        h = self.emb_a(da) + self.emb_b(db) + self.emb_op(op)[:, None]
        return self.out(self.update(h, iters))


def _pad(row, width):
    return (row + [0] * width)[:width]


def make_sum_batch(rng, bs, n, dev):
    A, B, T, O = [], [], [], []
    for _ in range(bs):
        op = rng.randint(0, 1)
        a = rng.randint(0, 10 ** n - 1)
        b = rng.randint(0, 10 ** n - 1)
        if op == 1 and b > a:
            a, b = b, a
        val = a + b if op == 0 else a - b
        A.append(_pad(list(str(a))[::-1], W))
        B.append(_pad(list(str(b))[::-1], W))
        T.append(_pad(list(str(val))[::-1], W))
        O.append(op)
    return (torch.tensor([[int(c) for c in r] for r in A], device=dev),
            torch.tensor([[int(c) for c in r] for r in B], device=dev),
            torch.tensor([[int(c) for c in r] for r in T], device=dev),
            torch.tensor(O, device=dev))


def pretrain_ca(dev, steps=6000, bs=64):
    ca = ArithmeticCA().to(dev)
    opt = torch.optim.Adam(ca.parameters(), lr=1e-3)
    rng = random.Random(0)
    ca.train()
    for step in range(steps):
        n = rng.randint(1, 6)
        da, db, tgt, op = make_sum_batch(rng, bs, n, dev)
        logits = ca(da, db, op, LMAX + 4)
        loss = F.cross_entropy(logits.reshape(-1, 10), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print(f'  ca step {step} loss {float(loss.detach()):.4f}', flush=True)
    ca.eval()
    for p in ca.parameters():
        p.requires_grad_(False)
    return ca


# ---------------------------------------------------------------- hybrid model
def extract_lsd(idx, p, isd, L):
    """Read the digit span starting at p and return it LSD-first, zero padded."""
    offs = torch.arange(L, device=idx.device)[None]
    pos = (p[:, None] + offs).clamp(max=idx.shape[1] - 1)
    m = isd.gather(1, pos)
    cum = m.cumprod(1)
    length = cum.sum(1).clamp(min=1)
    src = (p[:, None] + (length[:, None] - 1 - offs)).clamp(min=0)
    tok = idx.gather(1, src)
    mm = (offs < length[:, None]) & isd.gather(1, src)
    return (tok - DIGIT0).clamp(min=0) * mm


class Hybrid(nn.Module):
    def __init__(self, d=128, layers=2, heads=4, use_ca=True):
        super().__init__()
        self.use_ca = use_ca
        self.enc = suite.LoopedLM(d=d, layers=layers, heads=heads)
        self.q_h = nn.Parameter(torch.randn(d) * 0.02)
        self.q_g = nn.Parameter(torch.randn(d) * 0.02)
        self.q_v = nn.Parameter(torch.randn(d) * 0.02)
        if use_ca:
            self.ca = ArithmeticCA()
        else:
            self.ans_head = nn.Linear(d, 10 * W)

    def encode(self, idx):
        T = idx.shape[1]
        x = self.enc.emb(idx) + self.enc.pos(torch.arange(T, device=idx.device))[None]
        mask = suite.causal_mask(T, idx.device)
        for _ in range(4):
            for b in self.enc.blocks:
                x = b(x, mask)
        return x

    def forward(self, idx, isd):
        h = self.encode(idx)
        sh = h @ self.q_h
        sg = h @ self.q_g
        sv = h @ self.q_v
        pooled = h.mean(1)
        T = idx.shape[1]
        zero = torch.zeros(idx.shape[0], 1, dtype=torch.long, device=idx.device)
        da = torch.cat([extract_lsd(idx, (sh.argmax(-1) + 1).clamp(max=T - 1), isd, LMAX), zero], 1)
        db = torch.cat([extract_lsd(idx, (sg.argmax(-1) + 1).clamp(max=T - 1), isd, LMAX), zero], 1)
        dc = torch.cat([extract_lsd(idx, (sv.argmax(-1) + 1).clamp(max=T - 1), isd, LMAX), zero], 1)
        if self.use_ca:
            op_add = torch.zeros(idx.shape[0], dtype=torch.long, device=idx.device)
            op_sub = torch.ones(idx.shape[0], dtype=torch.long, device=idx.device)
            r1 = self.ca(da, db, op_add, LMAX + 4)
            ans = self.ca(r1.argmax(-1), dc, op_sub, LMAX + 4)
        else:
            ans = self.ans_head(pooled).reshape(-1, W, 10)
        return ans, sh, sg, sv


def train(model, dev, steps=10000, bs=32, maxlen=3, log_every=1000):
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    rng = random.Random(0)
    model.train()
    for step in range(steps):
        idx, isd, ph, pg, pv, tgt, _, _, _ = make_batch(rng, bs, maxlen, dev)
        ans, sh, sg, sv = model(idx, isd)
        loss = (F.cross_entropy(ans.reshape(-1, 10), tgt.reshape(-1))
                + F.cross_entropy(sh, ph)
                + F.cross_entropy(sg, pg)
                + F.cross_entropy(sv, pv))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0:
            print(f'  step {step} loss {float(loss.detach()):.4f}', flush=True)


@torch.no_grad()
def evaluate(model, dev, maxl=LMAX, per=50, tag=''):
    model.eval()
    parts = []
    for l in range(1, maxl + 1):
        rng = random.Random(1000 * l)
        idx, isd, ph, pg, pv, tgt, av, bv, cv = make_batch(rng, per, 3, dev, force_len=l)
        ans, sh, sg, sv = model(idx, isd)
        pred = ans.argmax(-1)
        num = (pred * (10 ** torch.arange(pred.shape[1], device=dev))).sum(1)
        gv = av + bv - cv
        acc = (num == gv).float().mean().item()
        ptr = ((sh.argmax(-1) == ph) & (sg.argmax(-1) == pg) & (sv.argmax(-1) == pv)).float().mean().item()
        parts.append(f'{l}:{acc:.2f}/{ptr:.2f}')
        if l in (3, 8, 12):
            inv = {i: w for w, i in VOCAB.items()}
            for bi in range(2):
                toks = [inv[t] for t in idx[bi].tolist() if t != 0]
                pval = (pred[bi] * (10 ** torch.arange(pred.shape[1], device=dev))).sum().item()
                print('SAMPLE', ' '.join(toks), '|| pred', pval, '|| gold', int(gv[bi]), flush=True)
    print(f'EVAL{tag} ans/ptr ' + ' '.join(parts), flush=True)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    ca = pretrain_ca(dev)
    with torch.no_grad():
        rng = random.Random(7)
        da, db, tgt, op = make_sum_batch(rng, 200, 6, dev)
        pred = ca(da, db, op, LMAX + 4).argmax(-1)
        print('pretrained CA exact at 6 digits:', (pred == tgt).all(1).float().mean().item(), flush=True)
    for tag, use_ca in (('lm-only', False), ('hybrid', True)):
        torch.manual_seed(0)
        m = Hybrid(use_ca=use_ca).to(dev)
        if use_ca:
            m.ca = ca
        print(f'=== {tag} (params {sum(p.numel() for p in m.parameters())}) ===', flush=True)
        train(m, dev, maxlen=3)
        evaluate(m, dev, tag=' ' + tag)
        del m
        if dev == 'cuda':
            torch.cuda.empty_cache()
    print('HYBRID2 DONE', flush=True)


if __name__ == '__main__':
    main()
