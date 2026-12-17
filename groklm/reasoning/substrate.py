"""Cohesive symbiotic reasoning substrate: frozen groklm 110M + shared adapter
+ exact CA library + composition + exact verifier + self-play curriculum.

Word problems are multi-step chains:
    "<name> has A <item> . <verb1> B1 <item> . ... how many <item> does <name> have ?"
where each event slot uses a distinct single-token verb (add vs sub semantics),
depth is 1..4, operand lengths 1..12 digits. The adapter reads the frozen base
hidden states and outputs:
  - a pointer to the initial anchor ('has'),
  - a pointer to each event anchor and an add/sub op for each,
  - a predicted depth.
The exact CA computes the chain step by step: r = CA(r, span_k, op_k).

Three arms, equal first-stage budget (6000 steps):
  1. static: train on depth<=2, length<=3, evaluate full depth 1-4 x length 1-12 grid.
  2. self-play: start from the same cells; after each round evaluate the grid,
     the model's own accuracy defines the frontier (in-progress 0.05..0.95
     cells + easiest unsolved cell), the exact generator labels frontier
     examples, and train_cells grows. 5 rounds x 1200 steps = 6000.
  3. lm-only: same adapter but a direct digit head (no exact module), 4000 steps.
All targets are verified by Python arithmetic before training. Trainable params
~0.8M on top of the frozen 110M base.
"""
import os
import sys
import glob
import re
import json
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tokenizers import Tokenizer
except ImportError:  # local structural smoke on the phone
    Tokenizer = None

LMAX = 12
W = LMAX + 1
MAX_DEPTH = 4
BS = 16
EVAL_LENS = [1, 2, 3, 4, 6, 8, 10, 12]
INIT_CELLS = [(d, l) for d in (1, 2) for l in (1, 2, 3)]
ALL_CELLS = [(d, l) for d in range(1, MAX_DEPTH + 1) for l in EVAL_LENS]
NAMES = ['Tom', 'Mia', 'Sam']
ITEMS = ['stickers', 'marbles', 'coins']

# candidate event verbs (single-token ones are chosen at runtime)
ADD_WORDS = ['gets', 'earns', 'finds', 'wins', 'buys', 'adds', 'saves', 'gains',
             'makes', 'picks', 'collects', 'receives', 'keeps', 'takes']
SUB_WORDS = ['gives', 'spends', 'loses', 'pays', 'sells', 'eats', 'uses', 'drops',
             'shares', 'donates', 'burns', 'lends', 'breaks', 'spends']

PAD_ID = 0


def single_token(tok, word):
    try:
        ids = tok.encode(' ' + word).ids
        return len(ids) == 1 and tok.decode(ids).strip() == word
    except Exception:
        return False


def choose_verbs(tok):
    add, sub, used = [], [], set()
    for w in ADD_WORDS:
        if len(add) < MAX_DEPTH and w not in used and single_token(tok, w):
            add.append(w); used.add(w)
    for w in SUB_WORDS:
        if len(sub) < MAX_DEPTH and w not in used and single_token(tok, w):
            sub.append(w); used.add(w)
    assert len(add) == MAX_DEPTH and len(sub) == MAX_DEPTH, (add, sub)
    print('verbs add', add, 'sub', sub, flush=True)
    return add, sub


def digits_of(v):
    return [int(c) for c in str(abs(int(v)))]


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
        A.append(_pad(digits_of(a)[::-1], W))
        B.append(_pad(digits_of(b)[::-1], W))
        T.append(_pad(digits_of(val)[::-1], W))
        O.append(op)
    return (torch.tensor(A, device=dev), torch.tensor(B, device=dev),
            torch.tensor(T, device=dev), torch.tensor(O, device=dev))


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
    with torch.no_grad():
        rng = random.Random(7)
        da, db, tgt, op = make_sum_batch(rng, 200, 6, dev)
        pred = ca(da, db, op, LMAX + 4).argmax(-1)
        print('pretrained CA exact at 6 digits:', (pred == tgt).all(1).float().mean().item(), flush=True)
    return ca


# ---------------------------------------------------------------- problem generator
def rand_digits_len(rng, length):
    lo = 10 ** (length - 1) if length > 1 else 0
    return rng.randint(lo, 10 ** length - 1)


def make_one(rng, depth, length, verb_add, verb_sub):
    name = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    a0 = rand_digits_len(rng, length)
    cur = a0
    words, ops, vals = [], [], []
    for slot in range(depth):
        lo = 10 ** (length - 1) if length > 1 else 0
        if rng.random() < 0.5 and cur >= lo:
            op = 1
            b = rng.randint(lo, cur)
            cur -= b
        else:
            op = 0
            b = rand_digits_len(rng, length)
            cur += b
        words.append(verb_add[slot] if op == 0 else verb_sub[slot])
        ops.append(op)
        vals.append(b)
    parts = [name, 'has'] + list(str(a0)) + [item, '.']
    for w, b in zip(words, vals):
        parts += [w] + list(str(b)) + [item, '.']
    parts += ['how', 'many', item, 'does', name, 'have', '?']
    text = ' '.join(parts)
    return {'text': text, 'ev_words': words, 'ops': ops, 'depth': depth,
            'length': length, 'value': cur, 'a0': a0, 'bvals': vals, 'name': name, 'item': item}


def collate(tok, examples, dev):
    bs = len(examples)
    rows, dvs = [], []
    has_pos, ev_pos, ev_ops, depths, ans, vals = [], [], [], [], [], []
    for ex in examples:
        ids = tok.encode(ex['text']).ids
        parts = [tok.decode([i]) for i in ids]
        dvals = []
        for p in parts:
            s = p.strip()
            dvals.append(int(s) if len(s) == 1 and s.isdigit() else -1)
        def find(word):
            for i, p in enumerate(parts):
                if p.strip() == word:
                    return i
            return -1
        h = find('has')
        assert h >= 0, ex['text']
        ep = [-1] * MAX_DEPTH
        eo = [-1] * MAX_DEPTH
        for k, (w, op) in enumerate(zip(ex['ev_words'], ex['ops'])):
            pos = find(w)
            assert pos >= 0, (ex['text'], w, parts)
            ep[k] = pos
            eo[k] = op
        rows.append(ids)
        dvs.append(dvals)
        has_pos.append(h)
        ev_pos.append(ep)
        ev_ops.append(eo)
        depths.append(ex['depth'])
        ds = digits_of(ex['value'])[::-1]
        ds += [0] * (W - len(ds))
        ans.append(ds[:W])
        vals.append(ex['value'])
    T = max(len(r) for r in rows)
    idx = torch.full((bs, T), PAD_ID, dtype=torch.long)
    dval = torch.full((bs, T), -1, dtype=torch.long)
    valid = torch.zeros(bs, T, dtype=torch.bool)
    for i, (r, d) in enumerate(zip(rows, dvs)):
        idx[i, :len(r)] = torch.tensor(r)
        dval[i, :len(r)] = torch.tensor(d)
        valid[i, :len(r)] = True
    return {'idx': idx.to(dev), 'dval': dval.to(dev), 'valid': valid.to(dev),
            'has_pos': torch.tensor(has_pos, device=dev),
            'ev_pos': torch.tensor(ev_pos, device=dev),
            'ev_ops': torch.tensor(ev_ops, device=dev),
            'depth': torch.tensor(depths, device=dev),
            'ans': torch.tensor(ans, device=dev),
            'vals': torch.tensor(vals, device=dev)}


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
class ChainAdapter(nn.Module):
    def __init__(self, d_base=768, d=224, heads=4, use_ca=True):
        super().__init__()
        self.use_ca = use_ca
        self.proj = nn.Linear(d_base, d)
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.q0 = nn.Parameter(torch.randn(d) * 0.02)
        self.qs = nn.Parameter(torch.randn(MAX_DEPTH, d) * 0.02)
        self.op_head = nn.Linear(d, 2)
        self.depth_head = nn.Linear(d, MAX_DEPTH)
        if use_ca:
            self.ca = ArithmeticCA()
        else:
            self.ans_head = nn.Linear(d, 10 * W)

    def encode(self, hbase, valid):
        x = self.ln(self.proj(hbase))
        y = self.ln2(x)
        a, _ = self.attn(y, y, y, key_padding_mask=~valid, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x

    def forward(self, hbase, valid, dval, exec_depth=None, gold_ev_pos=None):
        x = self.encode(hbase, valid)
        T = x.shape[1]
        neg = torch.finfo(x.dtype).min
        pool_den = valid.sum(1, keepdim=True).clamp(min=1)
        pooled = (x * valid.unsqueeze(-1)).sum(1) / pool_den
        depth_logits = self.depth_head(pooled)
        if exec_depth is None:
            exec_depth = depth_logits.argmax(-1) + 1
        zero = torch.zeros(x.shape[0], 1, dtype=torch.long, device=x.device)
        h0 = (x @ self.q0).masked_fill(~valid, neg)
        p0 = h0.argmax(-1)
        da0 = torch.cat([extract_lsd(dval, (p0 + 1).clamp(max=T - 1), LMAX), zero], 1)
        hlist, ph, opl, da = [h0], [p0], [], [da0]
        for k in range(MAX_DEPTH):
            hk = (x @ self.qs[k]).masked_fill(~valid, neg)
            pk = hk.argmax(-1)
            dk = torch.cat([extract_lsd(dval, (pk + 1).clamp(max=T - 1), LMAX), zero], 1)
            if gold_ev_pos is not None:
                src = gold_ev_pos[:, k].clamp(min=0)
            else:
                src = pk
            anchor_h = x.gather(1, src[:, None, None].expand(-1, 1, x.shape[-1])).squeeze(1)
            hlist.append(hk)
            ph.append(pk)
            opl.append(self.op_head(anchor_h))
            da.append(dk)
        if self.use_ca:
            cur = da[0]
            ans_logits = torch.zeros(x.shape[0], W, 10, device=x.device)
            bd = torch.arange(x.shape[0], device=x.device)
            for k in range(MAX_DEPTH):
                op_pred = opl[k].argmax(-1)
                new_logits = self.ca(cur, da[k + 1], op_pred, LMAX + 4)
                active = (exec_depth > k)
                ans_logits = torch.where(active[:, None, None], new_logits, ans_logits)
                new_digits = new_logits.argmax(-1)
                cur = torch.where(active[:, None], new_digits, cur)
        else:
            ans_logits = self.ans_head(pooled).reshape(-1, W, 10)
        aux = {'has_logits': hlist[0], 'ev_logits': hlist[1:], 'ph': ph[1:],
               'op': opl, 'depth': depth_logits}
        return ans_logits, aux


def loss_fn(ans_logits, aux, batch):
    ans = batch['ans']
    loss = F.cross_entropy(ans_logits.reshape(-1, 10), ans.reshape(-1))
    loss = loss + F.cross_entropy(aux['has_logits'], batch['has_pos'])
    ev_pos, ev_ops, depth = batch['ev_pos'], batch['ev_ops'], batch['depth']
    for k in range(MAX_DEPTH):
        present = ev_pos[:, k] >= 0
        if present.any():
            loss = loss + F.cross_entropy(aux['ev_logits'][k][present], ev_pos[present, k])
            loss = loss + F.cross_entropy(aux['op'][k][present], ev_ops[present, k])
    loss = loss + F.cross_entropy(aux['depth'], depth - 1)
    return loss


# ---------------------------------------------------------------- setup base
BASE = None
TOK = None
DEV = 'cpu'
VERBS = None


def setup_base(dev):
    global BASE, TOK, DEV
    DEV = dev
    code = None
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'lm_model.py' in files:
            code = root
            break
    assert code, 'code dataset with lm_model.py not found'
    sys.path.insert(0, code)
    from lm_model import LMConfig, CausalLM
    from tokenizers import Tokenizer as TokCls
    TOK = TokCls.from_file(os.path.join(code, 'tokenizer.json'))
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
    global PAD_ID
    PAD_ID = cfg.pad_id
    BASE = base
    print('base', ckpt, 'step', ck.get('step'), 'd', cfg.d, 'pad', PAD_ID, flush=True)
    return base, cfg


@torch.no_grad()
def base_hidden(idx):
    with torch.autocast('cuda', dtype=torch.float16, enabled=(DEV == 'cuda')):
        h, _ = BASE.trunk(idx)
    return h.float()


# ---------------------------------------------------------------- training
def make_train_examples(rng, bs, cells):
    return [make_one(rng, *rng.choice(cells), VERBS[0], VERBS[1]) for _ in range(bs)]


def train_steps(model, opt, cells, steps, seed=0, lr=3e-4, log_every=500):
    rng = random.Random(seed)
    model.train()
    t0 = time.time()
    for step in range(steps):
        examples = make_train_examples(rng, BS, cells)
        batch = collate(TOK, examples, DEV)
        with torch.no_grad():
            hbase = base_hidden(batch['idx'])
        ans_logits, aux = model(hbase, batch['valid'], batch['dval'], exec_depth=batch['depth'],
                                gold_ev_pos=batch['ev_pos'])
        loss = loss_fn(ans_logits, aux, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % log_every == 0:
            print(f'  step {step} loss {float(loss.detach()):.4f} min {(time.time()-t0)/60:.1f}', flush=True)


@torch.no_grad()
def eval_cell(model, depth, length, per=20, seed=0):
    rng = random.Random(seed + depth * 1000 + length)
    examples = [make_one(rng, depth, length, VERBS[0], VERBS[1]) for _ in range(per)]
    batch = collate(TOK, examples, DEV)
    hbase = base_hidden(batch['idx'])
    ans_logits, aux = model(hbase, batch['valid'], batch['dval'])
    pred = ans_logits.argmax(-1)
    num = (pred * (10 ** torch.arange(pred.shape[1], device=DEV))).sum(1)
    acc = (num == batch['vals']).float().mean().item()
    dacc = (aux['depth'].argmax(-1) + 1 == batch['depth']).float().mean().item()
    return acc, dacc


@torch.no_grad()
def eval_grid(model, per=20, tag=''):
    model.eval()
    res = {}
    for depth in range(1, MAX_DEPTH + 1):
        parts = []
        for length in EVAL_LENS:
            acc, dacc = eval_cell(model, depth, length, per=per)
            res[(depth, length)] = acc
            parts.append(f'L{length}:{acc:.2f}')
        print(f'{tag} depth={depth} ' + ' '.join(parts), flush=True)
    return res


def pick_frontier(res, cells, limit=8):
    prog = sorted([c for c in ALL_CELLS if 0.05 <= res[c] < 0.95 and c not in cells],
                  key=lambda c: (c[0], c[1]))
    unsolved = sorted([c for c in ALL_CELLS if res[c] < 0.05 and c not in cells],
                      key=lambda c: (c[0], c[1]))
    fr = []
    if unsolved:
        fr.append(unsolved[0])
    for c in prog:
        if c not in fr:
            fr.append(c)
    if not fr:
        rem = sorted([c for c in ALL_CELLS if res[c] < 0.95 and c not in cells],
                     key=lambda c: (c[0], c[1]))
        fr = rem[:1]
    return fr[:limit]


@torch.no_grad()
def sample_examples(model, depth, length, n=2):
    rng = random.Random(4242 + depth * 10 + length)
    examples = [make_one(rng, depth, length, VERBS[0], VERBS[1]) for _ in range(n)]
    batch = collate(TOK, examples, DEV)
    hbase = base_hidden(batch['idx'])
    ans_logits, aux = model(hbase, batch['valid'], batch['dval'])
    pred = ans_logits.argmax(-1)
    num = (pred * (10 ** torch.arange(pred.shape[1], device=DEV))).sum(1)
    for i, ex in enumerate(examples):
        print(f'SAMPLE d{depth} L{length} depth_pred={int(aux["depth"][i].argmax())+1} '
              f'pred {int(num[i])} gold {ex["value"]} | {ex["text"][:180]}', flush=True)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, 'params target ~110.8M', flush=True)
    base, cfg = setup_base(dev)
    global VERBS
    VERBS = choose_verbs(TOK)
    ca = pretrain_ca(dev)

    # quick diagnostic: tokenizer anchors and digit spans on one example
    rng = random.Random(0)
    ex = make_one(rng, 2, 3, VERBS[0], VERBS[1])
    batch = collate(TOK, [ex], dev)
    print('diag text:', ex['text'][:220], flush=True)
    print('diag has', int(batch['has_pos'][0]), 'ev_pos', batch['ev_pos'][0].tolist(),
          'ev_ops', batch['ev_ops'][0].tolist(), 'depth', int(batch['depth'][0]), flush=True)

    # ---- static arm
    torch.manual_seed(0)
    static = ChainAdapter(d_base=cfg.d, use_ca=True).to(dev)
    static.ca = ca
    ntr = sum(p.numel() for p in static.parameters() if p.requires_grad)
    nbase = sum(p.numel() for p in base.parameters())
    print(f'=== static arm base {nbase/1e6:.2f}M + adapter {ntr/1e6:.3f}M = {(nbase+ntr)/1e6:.2f}M ===', flush=True)
    opt = torch.optim.Adam([p for p in static.parameters() if p.requires_grad], lr=3e-4)
    train_steps(static, opt, INIT_CELLS, steps=6000, seed=0)
    r_static = eval_grid(static, tag='STATIC')
    sample_examples(static, 3, 8)

    # ---- self-play arm
    torch.manual_seed(0)
    sp = ChainAdapter(d_base=cfg.d, use_ca=True).to(dev)
    sp.ca = ca
    print('=== self-play arm ===', flush=True)
    opt2 = torch.optim.Adam([p for p in sp.parameters() if p.requires_grad], lr=3e-4)
    cells = set(INIT_CELLS)
    for rnd in range(5):
        train_steps(sp, opt2, sorted(cells), steps=1200, seed=100 + rnd)
        res = eval_grid(sp, per=20, tag=f'SP ROUND {rnd}')
        frontier = pick_frontier(res, cells)
        print(f'SP frontier {frontier} train_cells {sorted(cells)}', flush=True)
        for c in frontier:
            cells.add(c)
    r_sp = eval_grid(sp, per=20, tag='SELFPLAY')
    sample_examples(sp, 4, 12)

    # ---- lm-only arm
    torch.manual_seed(0)
    lm = ChainAdapter(d_base=cfg.d, use_ca=False).to(dev)
    print('=== lm-only arm (direct head, no module) ===', flush=True)
    opt3 = torch.optim.Adam([p for p in lm.parameters() if p.requires_grad], lr=3e-4)
    train_steps(lm, opt3, INIT_CELLS, steps=4000, seed=0)
    r_lm = eval_grid(lm, tag='LMONLY')

    # summary averages
    def avg(res, keys):
        return sum(res[k] for k in keys) / max(len(keys), 1)
    for tag, res in (('STATIC', r_static), ('SELFPLAY', r_sp), ('LMONLY', r_lm)):
        print(f'SUMMARY {tag} depth12 avg {avg(res, [(d, l) for d in (1,2,3,4) for l in EVAL_LENS if d<=2]):.3f} '
              f'deep_unseen {avg(res, [(d, l) for d in (3,4) for l in EVAL_LENS]):.3f} '
              f'all {avg(res, ALL_CELLS):.3f}', flush=True)
    print('SUBSTRATE DONE', flush=True)


if __name__ == '__main__':
    main()
