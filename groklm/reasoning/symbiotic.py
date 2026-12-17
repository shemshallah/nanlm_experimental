"""Symbiotic reasoning on top of groklm: 110M frozen base + ~0.5M adapter + exact CA.

The base language model provides semantic representations (frozen). A small
trainable adapter (projection to d=224, one attention block, anchored pointer
queries) reads the base's hidden states, points at the anchor verbs of a word
problem, and hands the adjacent digit spans to the exact arithmetic CA, which
runs twice (add then subtract). Total ~110.5M parameters, ~0.5M trainable.

Ablation: same adapter with a direct answer head instead of the CA.

Train on operand lengths <= 3, evaluate to 12.
"""
import os
import sys
import glob
import re
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from tokenizers import Tokenizer
except ImportError:  # local smoke on the phone; Kaggle has tokenizers
    Tokenizer = None

CODE = None
LMAX = 12
W = LMAX + 1
NAMES = ['Tom', 'Mia', 'Sam']
ITEMS = ['stickers', 'marbles', 'coins']


def setup_base(dev):
    global CODE
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'lm_model.py' in files:
            CODE = root
            break
    assert CODE, 'code dir not found'
    sys.path.insert(0, CODE)
    from lm_model import LMConfig, CausalLM
    tok = Tokenizer.from_file(os.path.join(CODE, 'tokenizer.json'))
    ckpts = glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True)
    best = [p for p in ckpts if 'best_ema' in os.path.basename(p)] or ckpts
    ckpt = sorted(best, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    cfg = LMConfig(**ck['config'])
    base = CausalLM(cfg)
    base.load_state_dict(ck['model'])
    base = base.to(dev).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    print('base', ckpt, 'step', ck.get('step'), 'd', cfg.d, flush=True)
    return tok, base, cfg


def make_text(rng, maxlen, force_len=None):
    name = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    other = rng.choice([x for x in ITEMS if x != item])
    la = force_len or rng.randint(1, maxlen)
    lb = force_len or rng.randint(1, maxlen)
    lc = force_len or rng.randint(1, maxlen)
    a = rng.randint(10 ** (la - 1) if la > 1 else 0, 10 ** la - 1)
    b = rng.randint(10 ** (lb - 1) if lb > 1 else 0, 10 ** lb - 1)
    c = min(rng.randint(10 ** (lc - 1) if lc > 1 else 0, 10 ** lc - 1), a + b)
    distr = rng.randint(1, 99)
    sp = lambda v: ' '.join(str(v))
    text = (f"{name} has {sp(a)} {item} and {sp(distr)} {other} . "
            f"gets {sp(b)} {item} more . gives {sp(c)} {item} away . "
            f"how many {item} remain ?")
    return text, a, b, c, a + b - c


def tokenize(tok, text):
    ids = tok.encode(text).ids
    parts = [tok.decode([i]) for i in ids]
    dvals = []
    for part in parts:
        s = part.strip()
        dvals.append(int(s) if len(s) == 1 and s.isdigit() else -1)
    return ids, parts, dvals


def find_anchor(parts, word):
    for i, part in enumerate(parts):
        if part.strip() == word:
            return i
    return -1


def make_batch(tok, rng, bs, maxlen, dev, force_len=None, pad=0):
    rows, dvs = [], []
    phs, pgs, pvs, tgts, av, bv, cv = [], [], [], [], [], [], []
    bad = 0
    while len(rows) < bs:
        text, a, b, c, val = make_text(rng, maxlen, force_len)
        ids, parts, dvals = tokenize(tok, text)
        ph = find_anchor(parts, 'has')
        pg = find_anchor(parts, 'gets')
        pv = find_anchor(parts, 'gives')
        if min(ph, pg, pv) < 0:
            bad += 1
            if bad == 1:
                print('anchor miss (skipping):', text[:120], '||', parts[:40], flush=True)
            if bad > 4 * bs:
                raise RuntimeError('too many anchor misses')
            continue
        ds = [int(ch) for ch in str(val)][::-1]
        ds += [0] * (W - len(ds))
        rows.append(ids)
        dvs.append(dvals)
        phs.append(ph)
        pgs.append(pg)
        pvs.append(pv)
        tgts.append(ds[:W])
        av.append(a)
        bv.append(b)
        cv.append(c)
    T = max(len(r) for r in rows)
    idx = torch.full((bs, T), pad, dtype=torch.long)
    dval = torch.full((bs, T), -1, dtype=torch.long)
    valid = torch.zeros(bs, T, dtype=torch.bool)
    for i, (r, d) in enumerate(zip(rows, dvs)):
        idx[i, :len(r)] = torch.tensor(r)
        dval[i, :len(r)] = torch.tensor(d)
        valid[i, :len(r)] = True
    return (idx.to(dev), dval.to(dev), valid.to(dev),
            torch.tensor(phs, device=dev), torch.tensor(pgs, device=dev), torch.tensor(pvs, device=dev),
            torch.tensor(tgts, device=dev), torch.tensor(av, device=dev),
            torch.tensor(bv, device=dev), torch.tensor(cv, device=dev))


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


def extract_lsd(dval, p, L):
    offs = torch.arange(L, device=dval.device)[None]
    pos = (p[:, None] + offs).clamp(max=dval.shape[1] - 1)
    m = dval.gather(1, pos) >= 0
    length = m.cumprod(1).sum(1).clamp(min=1)
    src = (p[:, None] + (length[:, None] - 1 - offs)).clamp(min=0)
    tok = dval.gather(1, src)
    mm = (offs < length[:, None]) & (tok >= 0)
    return tok.clamp(min=0) * mm


# ---------------------------------------------------------------- adapter
class Symbiotic(nn.Module):
    def __init__(self, d_base=768, d=224, heads=4, use_ca=True):
        super().__init__()
        self.use_ca = use_ca
        self.proj = nn.Linear(d_base, d)
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.q_h = nn.Parameter(torch.randn(d) * 0.02)
        self.q_g = nn.Parameter(torch.randn(d) * 0.02)
        self.q_v = nn.Parameter(torch.randn(d) * 0.02)
        if use_ca:
            self.ca = ArithmeticCA()
        else:
            self.ans_head = nn.Linear(d, 10 * W)

    def forward(self, hbase, valid, dval):
        x = self.ln(self.proj(hbase))
        y = self.ln2(x)
        a, _ = self.attn(y, y, y, key_padding_mask=~valid, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        neg = torch.finfo(x.dtype).min
        sh = (x @ self.q_h).masked_fill(~valid, neg)
        sg = (x @ self.q_g).masked_fill(~valid, neg)
        sv = (x @ self.q_v).masked_fill(~valid, neg)
        T = x.shape[1]
        zero = torch.zeros(x.shape[0], 1, dtype=torch.long, device=x.device)
        da = torch.cat([extract_lsd(dval, (sh.argmax(-1) + 1).clamp(max=T - 1), LMAX), zero], 1)
        db = torch.cat([extract_lsd(dval, (sg.argmax(-1) + 1).clamp(max=T - 1), LMAX), zero], 1)
        dc = torch.cat([extract_lsd(dval, (sv.argmax(-1) + 1).clamp(max=T - 1), LMAX), zero], 1)
        if self.use_ca:
            op_add = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            op_sub = torch.ones(x.shape[0], dtype=torch.long, device=x.device)
            r1 = self.ca(da, db, op_add, LMAX + 4)
            ans = self.ca(r1.argmax(-1), dc, op_sub, LMAX + 4)
        else:
            ans = self.ans_head(x.mean(1)).reshape(-1, W, 10)
        return ans, sh, sg, sv


def train(tok, base, model, dev, steps=4000, bs=16, maxlen=3, log_every=500):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-4)
    rng = random.Random(0)
    model.train()
    for step in range(steps):
        idx, dval, valid, ph, pg, pv, tgt, _, _, _ = make_batch(tok, rng, bs, maxlen, dev)
        with torch.no_grad():
            if dev == 'cuda':
                with torch.autocast('cuda', dtype=torch.float16):
                    hbase, _ = base.trunk(idx)
                hbase = hbase.float()
            else:
                hbase, _ = base.trunk(idx)
        ans, sh, sg, sv = model(hbase, valid, dval)
        loss = (F.cross_entropy(ans.reshape(-1, 10), tgt.reshape(-1))
                + F.cross_entropy(sh, ph) + F.cross_entropy(sg, pg) + F.cross_entropy(sv, pv))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % log_every == 0:
            print(f'  step {step} loss {float(loss.detach()):.4f}', flush=True)


@torch.no_grad()
def evaluate(tok, base, model, dev, maxl=LMAX, per=50, tag=''):
    model.eval()
    parts = []
    for l in range(1, maxl + 1):
        rng = random.Random(1000 * l)
        idx, dval, valid, ph, pg, pv, tgt, av, bv, cv = make_batch(tok, rng, per, 3, dev, force_len=l)
        if dev == 'cuda':
            with torch.autocast('cuda', dtype=torch.float16):
                hbase, _ = base.trunk(idx)
            hbase = hbase.float()
        else:
            hbase, _ = base.trunk(idx)
        ans, sh, sg, sv = model(hbase, valid, dval)
        pred = ans.argmax(-1)
        num = (pred * (10 ** torch.arange(pred.shape[1], device=dev))).sum(1)
        gv = av + bv - cv
        acc = (num == gv).float().mean().item()
        ptr = ((sh.argmax(-1) == ph) & (sg.argmax(-1) == pg) & (sv.argmax(-1) == pv)).float().mean().item()
        parts.append(f'{l}:{acc:.2f}/{ptr:.2f}')
        if l == 1:
            print('diag first example tokens:', tok.decode(idx[0].tolist())[:220], flush=True)
            print('diag anchors', ph[0].item(), pg[0].item(), pv[0].item(),
                  'pred', sh[0].argmax().item(), sg[0].argmax().item(), sv[0].argmax().item(), flush=True)
    print(f'EVAL{tag} ans/ptr ' + ' '.join(parts), flush=True)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    tok, base, cfg = setup_base(dev)
    ca = pretrain_ca(dev)
    with torch.no_grad():
        rng = random.Random(7)
        da, db, tgt, op = make_sum_batch(rng, 200, 6, dev)
        pred = ca(da, db, op, LMAX + 4).argmax(-1)
        print('pretrained CA exact at 6 digits:', (pred == tgt).all(1).float().mean().item(), flush=True)
    for tag, use_ca in (('lm-only', False), ('hybrid', True)):
        torch.manual_seed(0)
        m = Symbiotic(d_base=cfg.d, use_ca=use_ca).to(dev)
        if use_ca:
            m.ca = ca
        ntr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        nbase = sum(p.numel() for p in base.parameters())
        print(f'=== {tag} base {nbase/1e6:.2f}M + adapter {ntr/1e6:.3f}M = {(nbase+ntr)/1e6:.2f}M ===', flush=True)
        train(tok, base, m, dev)
        evaluate(tok, base, m, dev, tag=' ' + tag)
        del m
        if dev == 'cuda':
            torch.cuda.empty_cache()
    print('SYMBIOTIC DONE', flush=True)


if __name__ == '__main__':
    main()
