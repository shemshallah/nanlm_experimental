"""Situation model + register file + exact CA + self-play curriculum.

Multi-entity transfer word problems:
    Tom has 40 coins .
    Tom gives 17 coins to Mia .
    Mia hands 9 coins to Sam .
    ...
    how many coins does Sam have ?

The same frozen groklm 110M base supplies semantics.  A shared 0.58M adapter
predicts pointers for: the 'has' anchor, the initial entity token, and for each
event slot the subject entity token, the unique verb anchor (digits follow it),
and the recipient entity token; a depth head predicts how many events occur.
Execution is an exact register machine: six entity registers (base-10 digit
vectors) are updated by the pretrained exact CA (subtract amount from sender,
add to recipient) for predicted depth steps; the queried entity's register is
the answer.  Training loss is pointer + depth cross entropy.

Arms: static (depth<=2, len<=3, 5000 steps) vs self-play (4 rounds x 1250
steps, same 5000 budget; frontier cells defined by the model's own accuracy on
the (depth 1-4) x (length 1-12) grid).  All targets verified in Python.
"""
import os
import sys
import glob
import re
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

LMAX = 12
W = LMAX + 1
MAX_DEPTH = 4
MAX_ENT = 6
BS = 16
EVAL_LENS = [1, 2, 3, 4, 6, 8, 10, 12]
INIT_CELLS = [(d, l) for d in (1, 2) for l in (1, 2, 3)]
ALL_CELLS = [(d, l) for d in range(1, MAX_DEPTH + 1) for l in EVAL_LENS]
ITEM = 'coins'
NAME_CANDIDATES = ['Tom', 'Mia', 'Sam', 'Ada', 'Leo', 'Nina', 'Omar', 'Zoe', 'Max', 'Lena',
                   'Raj', 'Sofia', 'Ken', 'Ana', 'Paul', 'Ruth', 'Yusuf', 'Emma']
VERB_CANDIDATES = ['gives', 'hands', 'passes', 'pays', 'lends', 'sends', 'moves', 'brings',
                   'trades', 'shows', 'sells', 'offers']

PAD_ID = 0
BASE = None
TOK = None
DEV = 'cpu'
NAMES = None
VERBS = None
PREFIX = None
NAME_TO_ID = None


def single_token(tok, word):
    try:
        ids = tok.encode(' ' + word).ids
        return len(ids) == 1 and tok.decode(ids).strip() == word
    except Exception:
        return False


def choose_prefix(tok):
    for w in ['Story', 'Note', 'Case', 'Data', 'Info', 'Item', 'Text']:
        ids = tok.encode(w).ids
        if len(ids) == 1 and tok.decode(ids).strip() == w:
            return w
    raise RuntimeError('no single-token prefix found')


def choose_words(tok):
    names, verbs, used = [], [], set()
    for w in NAME_CANDIDATES:
        if len(names) < MAX_ENT and w not in used and single_token(tok, w):
            names.append(w); used.add(w)
    for w in VERB_CANDIDATES:
        if len(verbs) < MAX_DEPTH and w not in used and single_token(tok, w):
            verbs.append(w); used.add(w)
    assert len(names) == MAX_ENT and len(verbs) == MAX_DEPTH, (names, verbs)
    print('names', names, 'verbs', verbs, flush=True)
    return names, verbs


def digits_of(v):
    return [int(c) for c in str(abs(int(v)))]


# ---------------------------------------------------------------- exact CA + register machine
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
        n = rng.randint(1, 8)
        da, db, tgt, op = make_sum_batch(rng, bs, n, dev)
        logits = ca(da, db, op, LMAX + 4)
        loss = F.cross_entropy(logits.reshape(-1, 10), tgt.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            print(f'  ca step {step} loss {float(loss.detach()):.4f}', flush=True)
    ca.eval()
    for p in ca.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        rng = random.Random(7)
        da, db, tgt, op = make_sum_batch(rng, 200, 8, dev)
        pred = ca(da, db, op, LMAX + 4).argmax(-1)
        print('pretrained CA exact at 8 digits:', (pred == tgt).all(1).float().mean().item(), flush=True)
    return ca


def rand_digits_len(rng, length):
    lo = 10 ** (length - 1) if length > 1 else 0
    return rng.randint(lo, 10 ** length - 1)


# ---------------------------------------------------------------- generator
def make_one(rng, depth, length):
    E = len(NAMES)
    init = rng.randrange(E)
    a0 = rand_digits_len(rng, length)
    bal = [0] * E
    bal[init] = a0
    parts = [PREFIX, ':', NAMES[init], 'has'] + list(str(a0)) + [ITEM, '.']
    has_part = 3
    init_part = 2
    events = []
    for slot in range(depth):
        lo = 10 ** (length - 1) if length > 1 else 1
        cands = [e for e in range(E) if bal[e] >= lo]
        if not cands:  # length == 1 and all zero; allow a zero transfer
            cands = [rng.randrange(E)]
        subj = rng.choice(cands)
        amt_lo = 10 ** (length - 1) if length > 1 else 0
        b = rng.randint(amt_lo, bal[subj]) if bal[subj] >= amt_lo else 0
        recv = rng.randrange(E - 1)
        if recv >= subj:
            recv += 1
        bal[subj] -= b
        bal[recv] += b
        verb = VERBS[slot]
        subj_part = len(parts)
        parts += [NAMES[subj]]
        verb_part = len(parts)
        parts += [verb] + list(str(b)) + [ITEM, 'to']
        recv_part = len(parts)
        parts += [NAMES[recv], '.']
        events.append({'subj_part': subj_part, 'verb_part': verb_part,
                       'recv_part': recv_part, 'subj': subj, 'recv': recv, 'amt': b})
    involved = [init] + [e for ev in events for e in (ev['subj'], ev['recv'])]
    target = rng.choice(sorted(set(involved)))
    q_part = len(parts) + 4  # 'how many coins does <name> have ?'
    q_start = len(parts)
    parts += ['how', 'many', ITEM, 'does', NAMES[target], 'have', '?']
    assert q_part == q_start + 4
    text = ' '.join(parts)
    effect = bal[target]
    return {'text': text, 'parts': parts, 'values': [a0] + [ev['amt'] for ev in events],
            'events': events, 'depth': depth, 'length': length, 'target': target,
            'value': effect, 'bal': bal, 'has_part': has_part, 'init_part': init_part,
            'target_part': q_part}


# ---------------------------------------------------------------- collate
def collate(tok, examples, dev):
    bs = len(examples)
    rows, dvs, ents = [], [], []
    has_pos, init_pos, target_pos = [], [], []
    subj_pos, verb_pos, recv_pos = [], [], []
    depths, gold_vals = [], []
    for ex in examples:
        ids = tok.encode(ex['text']).ids
        dec = [tok.decode([i]) for i in ids]
        # map logical part index -> token index (parts are space separated)
        p = 0
        part_pos = []
        for part in ex['parts']:
            while p < len(dec) and dec[p].strip() != part:
                p += 1
            if p >= len(dec):
                raise RuntimeError('tokenize mismatch: ' + repr(ex['text'][:120]) + ' part ' + repr(part))
            part_pos.append(p)
            p += 1
        dvals = []
        entv = []
        for part in dec:
            s = part.strip()
            dvals.append(int(s) if len(s) == 1 and s.isdigit() else -1)
            entv.append(NAME_TO_ID.get(s, -1))
        ep = [-1] * MAX_DEPTH
        sp_ = [-1] * MAX_DEPTH
        vp_ = [-1] * MAX_DEPTH
        rp_ = [-1] * MAX_DEPTH
        for k, ev in enumerate(ex['events']):
            sp_[k] = part_pos[ev['subj_part']]
            vp_[k] = part_pos[ev['verb_part']]
            rp_[k] = part_pos[ev['recv_part']]
        rows.append(ids)
        dvs.append(dvals)
        ents.append(entv)
        has_pos.append(part_pos[ex['has_part']])
        init_pos.append(part_pos[ex['init_part']])
        target_pos.append(part_pos[ex['target_part']])
        subj_pos.append(sp_); verb_pos.append(vp_); recv_pos.append(rp_)
        depths.append(ex['depth'])
        gold_vals.append(ex['value'])
    T = max(len(r) for r in rows)
    idx = torch.full((bs, T), PAD_ID, dtype=torch.long)
    dval = torch.full((bs, T), -1, dtype=torch.long)
    ent = torch.full((bs, T), -1, dtype=torch.long)
    valid = torch.zeros(bs, T, dtype=torch.bool)
    for i, (r, d, e) in enumerate(zip(rows, dvs, ents)):
        idx[i, :len(r)] = torch.tensor(r)
        dval[i, :len(r)] = torch.tensor(d)
        ent[i, :len(r)] = torch.tensor(e)
        valid[i, :len(r)] = True
    return {'idx': idx.to(dev), 'dval': dval.to(dev), 'ent': ent.to(dev), 'valid': valid.to(dev),
            'has_pos': torch.tensor(has_pos, device=dev),
            'init_pos': torch.tensor(init_pos, device=dev),
            'target_pos': torch.tensor(target_pos, device=dev),
            'subj_pos': torch.tensor(subj_pos, device=dev),
            'verb_pos': torch.tensor(verb_pos, device=dev),
            'recv_pos': torch.tensor(recv_pos, device=dev),
            'depth': torch.tensor(depths, device=dev),
            'gold_val': torch.tensor(gold_vals, device=dev)}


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
class SituationAdapter(nn.Module):
    def __init__(self, d_base=768, d=224, heads=4):
        super().__init__()
        self.proj = nn.Linear(d_base, d)
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.q_has = nn.Parameter(torch.randn(d) * 0.02)
        self.q_init = nn.Parameter(torch.randn(d) * 0.02)
        self.q_target = nn.Parameter(torch.randn(d) * 0.02)
        self.q_subj = nn.Parameter(torch.randn(MAX_DEPTH, d) * 0.02)
        self.q_verb = nn.Parameter(torch.randn(MAX_DEPTH, d) * 0.02)
        self.q_recv = nn.Parameter(torch.randn(MAX_DEPTH, d) * 0.02)
        self.depth_head = nn.Linear(d, MAX_DEPTH)

    def forward(self, hbase, valid):
        x = self.ln(self.proj(hbase))
        y = self.ln2(x)
        a, _ = self.attn(y, y, y, key_padding_mask=~valid, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        neg = torch.finfo(x.dtype).min
        pool_den = valid.sum(1, keepdim=True).clamp(min=1)
        pooled = (x * valid.unsqueeze(-1)).sum(1) / pool_den
        depth_logits = self.depth_head(pooled)
        def ql(q):
            h = (x @ q).masked_fill(~valid, neg)
            return h, h.argmax(-1)
        h_has, p_has = ql(self.q_has)
        h_init, p_init = ql(self.q_init)
        h_targ, p_targ = ql(self.q_target)
        h_sub, p_sub, h_verb, p_verb, h_recv, p_recv = [], [], [], [], [], []
        for k in range(MAX_DEPTH):
            h, p = ql(self.q_subj[k]); h_sub.append(h); p_sub.append(p)
            h, p = ql(self.q_verb[k]); h_verb.append(h); p_verb.append(p)
            h, p = ql(self.q_recv[k]); h_recv.append(h); p_recv.append(p)
        aux = {'has': h_has, 'init': h_init, 'target': h_targ,
               'subj': h_sub, 'verb': h_verb, 'recv': h_recv,
               'depth': depth_logits}
        pred = {'p_has': p_has, 'p_init': p_init, 'p_target': p_targ,
                'p_subj': p_sub, 'p_verb': p_verb, 'p_recv': p_recv,
                'depth': depth_logits.argmax(-1) + 1}
        return pred, aux


def pointer_loss(aux, batch):
    loss = F.cross_entropy(aux['has'], batch['has_pos'])
    loss = loss + F.cross_entropy(aux['init'], batch['init_pos'])
    loss = loss + F.cross_entropy(aux['target'], batch['target_pos'])
    subj, verb, recv = batch['subj_pos'], batch['verb_pos'], batch['recv_pos']
    for k in range(MAX_DEPTH):
        present = subj[:, k] >= 0
        if present.any():
            loss = loss + F.cross_entropy(aux['subj'][k][present], subj[present, k])
            loss = loss + F.cross_entropy(aux['verb'][k][present], verb[present, k])
            loss = loss + F.cross_entropy(aux['recv'][k][present], recv[present, k])
    loss = loss + F.cross_entropy(aux['depth'], batch['depth'] - 1)
    return loss


# ---------------------------------------------------------------- exact execution
@torch.no_grad()
def execute_answers(ca, pred, batch):
    B, T = batch['idx'].shape
    dev = batch['idx'].device
    ar = torch.arange(B, device=dev)
    def pos_clamped(p):
        return p.clamp(0, T - 1)
    p_init = pos_clamped(pred['p_init'])
    init_e = batch['ent'].gather(1, p_init.unsqueeze(-1)).squeeze(1).clamp(0, MAX_ENT - 1)
    p_has = pos_clamped(pred['p_has'])
    a0 = torch.cat([extract_lsd(batch['dval'], (p_has + 1).clamp(max=T - 1), LMAX),
                    torch.zeros(B, 1, dtype=torch.long, device=dev)], 1)
    bal = torch.zeros(B, MAX_ENT, W, dtype=torch.long, device=dev)
    oh = F.one_hot(init_e, MAX_ENT).long()
    bal = bal + oh[:, :, None] * a0[:, None, :]
    depth = pred['depth'].clamp(1, MAX_DEPTH)
    for k in range(MAX_DEPTH):
        active = depth > k
        p_sub = pos_clamped(pred['p_subj'][k])
        p_ver = pos_clamped(pred['p_verb'][k])
        p_rec = pos_clamped(pred['p_recv'][k])
        es = batch['ent'].gather(1, p_sub.unsqueeze(-1)).squeeze(1).clamp(0, MAX_ENT - 1)
        er = batch['ent'].gather(1, p_rec.unsqueeze(-1)).squeeze(1).clamp(0, MAX_ENT - 1)
        amt = torch.cat([extract_lsd(batch['dval'], (p_ver + 1).clamp(max=T - 1), LMAX),
                         torch.zeros(B, 1, dtype=torch.long, device=dev)], 1)
        bal_s = bal[ar, es]
        bal_r = bal[ar, er]
        op_sub = torch.ones(B, dtype=torch.long, device=dev)
        op_add = torch.zeros(B, dtype=torch.long, device=dev)
        new_s = ca(bal_s, amt, op_sub, LMAX + 4).argmax(-1)
        new_r = ca(bal_r, amt, op_add, LMAX + 4).argmax(-1)
        for e in range(MAX_ENT):
            ms = active & (es == e)
            mr = active & (er == e)
            bal[:, e, :] = torch.where(ms[:, None], new_s, bal[:, e, :])
            # receiver uses old balance for the add; if s==r (only when prediction wrong) keep add
            bal[:, e, :] = torch.where(mr[:, None], new_r, bal[:, e, :])
    p_targ = pos_clamped(pred['p_target'])
    et = batch['ent'].gather(1, p_targ.unsqueeze(-1)).squeeze(1).clamp(0, MAX_ENT - 1)
    target_digits = bal[ar, et]
    powers = 10 ** torch.arange(W, device=dev)
    vals = (target_digits * powers).sum(1)
    return vals


# ---------------------------------------------------------------- base + train/eval
def setup_base(dev):
    global BASE, TOK, DEV, PAD_ID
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
    PAD_ID = cfg.pad_id
    BASE = base
    print('base', ckpt, 'step', ck.get('step'), 'd', cfg.d, 'pad', PAD_ID, flush=True)
    return base, cfg


@torch.no_grad()
def base_hidden(idx):
    with torch.autocast('cuda', dtype=torch.float16, enabled=(DEV == 'cuda')):
        h, _ = BASE.trunk(idx)
    return h.float()


def make_train_examples(rng, bs, cells):
    return [make_one(rng, *rng.choice(cells)) for _ in range(bs)]


def train_steps(model, opt, cells, steps, seed=0, lr=3e-4, log_every=500):
    rng = random.Random(seed)
    model.train()
    t0 = time.time()
    for step in range(steps):
        examples = make_train_examples(rng, BS, cells)
        batch = collate(TOK, examples, DEV)
        hbase = base_hidden(batch['idx'])
        pred, aux = model(hbase, batch['valid'])
        loss = pointer_loss(aux, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % log_every == 0:
            print(f'  step {step} loss {float(loss.detach()):.4f} min {(time.time()-t0)/60:.1f}', flush=True)


@torch.no_grad()
def eval_cell(model, ca, depth, length, per=20, seed=0):
    rng = random.Random(seed + depth * 1000 + length)
    examples = [make_one(rng, depth, length) for _ in range(per)]
    batch = collate(TOK, examples, DEV)
    hbase = base_hidden(batch['idx'])
    pred, aux = model(hbase, batch['valid'])
    vals = execute_answers(ca, pred, batch)
    acc = (vals == batch['gold_val']).float().mean().item()
    dacc = (pred['depth'] == batch['depth']).float().mean().item()
    return acc, dacc


@torch.no_grad()
def eval_grid(model, ca, per=20, tag=''):
    model.eval()
    res = {}
    for depth in range(1, MAX_DEPTH + 1):
        parts = []
        for length in EVAL_LENS:
            acc, dacc = eval_cell(model, ca, depth, length, per=per)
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
def sample_examples(model, ca, depth, length, n=2):
    rng = random.Random(4242 + depth * 10 + length)
    examples = [make_one(rng, depth, length) for _ in range(n)]
    batch = collate(TOK, examples, DEV)
    hbase = base_hidden(batch['idx'])
    pred, aux = model(hbase, batch['valid'])
    vals = execute_answers(ca, pred, batch)
    for i, ex in enumerate(examples):
        print(f'SAMPLE d{depth} L{length} depth_pred={int(pred["depth"][i])} '
              f'pred {int(vals[i])} gold {ex["value"]} | {ex["text"][:190]}', flush=True)


def main():
    global NAMES, VERBS, NAME_TO_ID, PREFIX
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    base, cfg = setup_base(dev)
    NAMES, VERBS = choose_words(TOK)
    PREFIX = choose_prefix(TOK)
    print('prefix', PREFIX, flush=True)
    NAME_TO_ID = {w: i for i, w in enumerate(NAMES)}
    ca = pretrain_ca(dev)

    # tokenizer/part diagnostic
    rng = random.Random(0)
    ex = make_one(rng, 2, 3)
    batch = collate(TOK, [ex], dev)
    print('diag text:', ex['text'][:220], flush=True)
    print('diag has/init/target', int(batch['has_pos'][0]), int(batch['init_pos'][0]),
          int(batch['target_pos'][0]), 'subj', batch['subj_pos'][0].tolist(),
          'verb', batch['verb_pos'][0].tolist(), 'recv', batch['recv_pos'][0].tolist(), flush=True)

    # ---- static arm
    torch.manual_seed(0)
    static = SituationAdapter(d_base=cfg.d).to(dev)
    nbase = sum(p.numel() for p in base.parameters()) + sum(p.numel() for p in ca.parameters())
    ntr = sum(p.numel() for p in static.parameters() if p.requires_grad)
    print(f'=== static arm base+ca {nbase/1e6:.2f}M + adapter {ntr/1e6:.3f}M = {(nbase+ntr)/1e6:.2f}M ===', flush=True)
    opt = torch.optim.Adam(static.parameters(), lr=3e-4)
    train_steps(static, opt, INIT_CELLS, steps=5000, seed=0)
    r_static = eval_grid(static, ca, per=20, tag='STATIC')
    sample_examples(static, ca, 4, 12)

    # ---- self-play arm
    torch.manual_seed(0)
    sp = SituationAdapter(d_base=cfg.d).to(dev)
    print('=== self-play arm ===', flush=True)
    opt2 = torch.optim.Adam(sp.parameters(), lr=3e-4)
    cells = set(INIT_CELLS)
    for rnd in range(4):
        train_steps(sp, opt2, sorted(cells), steps=1250, seed=100 + rnd)
        res = eval_grid(sp, ca, per=20, tag=f'SP ROUND {rnd}')
        frontier = pick_frontier(res, cells)
        print(f'SP frontier {frontier} train_cells {sorted(cells)}', flush=True)
        for c in frontier:
            cells.add(c)
    r_sp = eval_grid(sp, ca, per=20, tag='SELFPLAY')
    sample_examples(sp, ca, 4, 12)

    def avg(res, keys):
        return sum(res[k] for k in keys) / max(len(keys), 1)
    for tag, res in (('STATIC', r_static), ('SELFPLAY', r_sp)):
        print(f'SUMMARY {tag} shallow {avg(res, [(d, l) for d in (1,2,3,4) for l in EVAL_LENS if d<=2]):.3f} '
              f'deep_unseen {avg(res, [(d, l) for d in (3,4) for l in EVAL_LENS]):.3f} '
              f'all {avg(res, ALL_CELLS):.3f}', flush=True)
    print('SITUATION DONE', flush=True)


if __name__ == '__main__':
    main()
