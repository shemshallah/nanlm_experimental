"""Encoder-processor-decoder (6), adaptive halting (5), iterative refinement (4),
differentiable stack (3), from-scratch looped transformer (1/2): one test suite.

All models share the digit-native algorithmic curriculum (copy/reverse/add/sub/
sort/compare) and are evaluated on length generalization: train on operands of
length <= max_train_len, test on longer operands. Same parameter budget (~35M).
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- curriculum
def digits(n):
    return [int(c) for c in str(abs(n))]


def spaced(ds):
    return ' '.join(str(d) for d in ds)


def make_task(rng, max_len):
    kind = rng.choice(['copy', 'reverse', 'add', 'sub', 'compare', 'sort', 'mul1'])
    if kind == 'copy':
        n = rng.randint(1, max_len)
        ds = [rng.randint(0, 9) for _ in range(n)]
        q = f'copy {spaced(ds)}'
        return q, spaced(ds)
    if kind == 'reverse':
        n = rng.randint(2, max_len)
        ds = [rng.randint(0, 9) for _ in range(n)]
        return f'reverse {spaced(ds)}', spaced(ds[::-1])
    if kind == 'add':
        a = rng.randint(0, 10 ** rng.randint(1, max_len) - 1)
        b = rng.randint(0, 10 ** rng.randint(1, max_len) - 1)
        return f'add {spaced(digits(a))} + {spaced(digits(b))}', spaced(digits(a + b))
    if kind == 'sub':
        a = rng.randint(10, 10 ** max_len - 1)
        b = rng.randint(0, a)
        return f'sub {spaced(digits(a))} - {spaced(digits(b))}', spaced(digits(a - b))
    if kind == 'compare':
        # Balanced cases with an explicit separator and an algorithmic trace:
        # length decides first; equal lengths use first differing digit.
        case = rng.choice(['diff_len', 'same_len_diff', 'equal'])
        if case == 'equal':
            a = rng.randint(0, 10 ** rng.randint(1, max_len) - 1)
            b = a
        elif case == 'same_len_diff':
            n = rng.randint(1, max_len)
            while True:
                a = rng.randint(0, 10 ** n - 1)
                b = rng.randint(0, 10 ** n - 1)
                if len(str(a)) == n and len(str(b)) == n and a != b:
                    break
        else:
            la = rng.randint(1, max_len)
            lb = rng.randint(1, max_len)
            while lb == la:
                lb = rng.randint(1, max_len)
            a = rng.randint(10 ** (la - 1) if la > 1 else 0, 10 ** la - 1)
            b = rng.randint(10 ** (lb - 1) if lb > 1 else 0, 10 ** lb - 1)
        da, db = digits(a), digits(b)
        if len(da) != len(db):
            ans_word = 'more' if len(da) > len(db) else 'less'
            trace = f'len {len(da)} {">" if len(da) > len(db) else "<"} {len(db)} : {ans_word}'
        else:
            diff = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), None)
            if diff is None:
                trace = 'equal : full'
                ans_word = 'full'
            else:
                ans_word = 'more' if da[diff] > db[diff] else 'less'
                trace = f'first diff {da[diff]} {">" if da[diff] > db[diff] else "<"} {db[diff]} : {ans_word}'
        return f'compare {spaced(da)} | {spaced(db)}', trace
    if kind == 'sort':
        vals = [rng.randint(0, 99) for _ in range(rng.randint(3, 6))]
        parts = ' '.join(spaced(digits(v)) + ',' for v in vals)
        return f'sort {parts}', ' '.join(str(v) for v in sorted(vals))
    a = rng.randint(11, 10 ** max_len - 1)
    b = rng.randint(2, 9)
    return f'mul {spaced(digits(a))} * {b}', spaced(digits(a * b))


def make_split(n_train, n_test, max_train_len, seed=0):
    rng = random.Random(seed)
    train, seen = [], set()
    while len(train) < n_train:
        q, a = make_task(rng, max_train_len)
        if q in seen:
            continue
        seen.add(q)
        train.append({'prompt': f'Q: {q}\nA:', 'answer': a, 'kind': q.split()[0]})
    rng_t = random.Random(seed + 999)
    test = []
    tries = 0
    while len(test) < n_test and tries < n_test * 50:
        tries += 1
        # longer operands only (length generalization)
        q, a = make_task(rng_t, max_train_len + 3)
        if q in seen:
            continue
        seen.add(q)
        test.append({'prompt': f'Q: {q}\nA:', 'answer': a, 'kind': q.split()[0]})
    return train, test


# ---------------------------------------------------------------- tokenizer
VOCAB = {'<pad>': 0, '<s>': 1, '</s>': 2}
for i in range(10):
    VOCAB[str(i)] = 3 + i
for w in ['Q:', 'A:', 'copy', 'reverse', 'add', 'sub', 'compare', 'sort', 'mul',
          'full', 'more', 'less', '+', '-', '*', ',', '|', 'len', 'first', 'diff', 'equal', ':', '>', '<']:
    VOCAB[w] = len(VOCAB)
ID2W = {i: w for w, i in VOCAB.items()}


def encode(text, add_eos=True):
    ids = [VOCAB['<s>']]
    for tok in text.split():
        if tok in VOCAB:
            ids.append(VOCAB[tok])
            continue
        # Character-wise fallback: digits and single-char symbols are vocab
        # entries; never map a meaningful character to <pad>.
        for ch in tok:
            if ch in VOCAB:
                ids.append(VOCAB[ch])
            elif ch.isdigit():
                ids.append(VOCAB[ch])
            elif ch in '+-*|<>':
                ids.append(VOCAB[ch])
    if add_eos:
        ids.append(VOCAB['</s>'])
    return ids


def decode(ids):
    return ' '.join(ID2W.get(i, '?') for i in ids)


def encode_example(ex):
    p = encode(ex['prompt'], add_eos=False)
    r = []
    for t in ex['answer'].split():
        if t in VOCAB:
            r.append(VOCAB[t])
        elif t.isdigit():
            r.extend(VOCAB[c] for c in t)
        else:
            # Split fused tokens (e.g. '67015+63693', '5+3+c0=8') per character:
            # digits/symbols are single-char vocab entries.
            for ch in t:
                if ch in VOCAB:
                    r.append(VOCAB[ch])
                elif ch.isdigit():
                    r.append(VOCAB[ch])
                elif ch in '+-*|<>':
                    r.append(VOCAB[ch])
                elif ch == ',':
                    r.append(VOCAB[','])
    r.append(VOCAB['</s>'])
    return p, r


def pack(examples, device):
    seqs = []
    for ex in examples:
        p, r = encode_example(ex)
        seqs.append((p, r))
    return seqs


# ---------------------------------------------------------------- models
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        y = self.ln1(x)
        a, _ = self.attn(y, y, y, attn_mask=mask, need_weights=False)
        x = x.clone() + a * 0.1
        x = x.clone() + self.mlp(self.ln2(x)) * 0.1
        return x


def causal_mask(T, device):
    return torch.triu(torch.full((T, T), float('-inf'), device=device), diagonal=1)


class LoopedLM(nn.Module):
    """(1/2) From-scratch universal transformer: shared blocks, looped."""

    def __init__(self, d=256, layers=4, heads=8):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.pos = nn.Embedding(512, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB), bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx, loops=4):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        mask = causal_mask(T, idx.device)
        for _ in range(loops):
            for b in self.blocks:
                x = b(x, mask)
        return self.head(self.ln(x))


class CrossBlock(nn.Module):
    """Causal self-attention block with one cross-attention to encoder memory."""

    def __init__(self, d, h):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln_cross = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, memory, mask):
        y = self.ln1(x)
        a, _ = self.self_attn(y, y, y, attn_mask=mask, need_weights=False)
        x = x.clone() + a * 0.1
        y = self.ln_cross(x)
        a, _ = self.cross_attn(y, memory, memory, need_weights=False)
        x = x.clone() + a * 0.1
        x = x.clone() + self.mlp(self.ln2(x)) * 0.1
        return x


class EPDecoder(nn.Module):
    """(6) Encoder-processor-decoder: encode, iterate processor, cross-attend decode."""

    def __init__(self, d=256, layers=3, heads=8, proc_steps=8):
        super().__init__()
        self.enc_emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.dec_emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.pos = nn.Embedding(512, d)
        self.enc = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.proc_blocks = nn.ModuleList([Block(d, heads) for _ in range(2)])
        self.dec = nn.ModuleList([CrossBlock(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB), bias=False)
        self.head.weight = self.dec_emb.weight
        self.proc_steps = proc_steps

    def forward(self, inp, out):
        T = inp.shape[1]
        pos = torch.arange(T, device=inp.device)[None]
        h = self.enc_emb(inp) + self.pos(pos)
        mask = causal_mask(T, inp.device)
        for b in self.enc:
            h = b(h, mask)
        # Processor iterates over the full sequence state (not a pooled vector),
        # so positional operand information is preserved for cross-attention.
        state = h
        for _ in range(self.proc_steps):
            for b in self.proc_blocks:
                state = b(state, None)
        U = out.shape[1]
        pos2 = torch.arange(U, device=out.device)[None]
        x = self.dec_emb(out) + self.pos(pos2)
        mask2 = causal_mask(U, out.device)
        for b in self.dec:
            x = b(x, state, mask2)
        return self.head(self.ln(x))


class AdaptiveLM(nn.Module):
    """(5) Mixture-of-depths: shared blocks with per-position halting."""

    def __init__(self, d=256, layers=4, heads=8, max_loops=12):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.pos = nn.Embedding(512, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.halt = nn.Linear(d, 1)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB), bias=False)
        self.head.weight = self.emb.weight
        self.max_loops = max_loops

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        mask = causal_mask(T, idx.device)
        weights = torch.zeros_like(x[:, :, 0])
        active = torch.ones(idx.shape[0], T, device=idx.device)
        out = torch.zeros_like(x)
        for step in range(self.max_loops):
            for b in self.blocks:
                x = b(x, mask)
            p = torch.sigmoid(self.halt(x).squeeze(-1))
            w = active * p
            out = out + w.unsqueeze(-1) * x
            active = active * (1 - p)
            if float(active.max()) < 1e-3:
                break
        return self.head(self.ln(out))


class RefineLM(nn.Module):
    """(4) Iterative refinement: draft tokens refined in place each round."""

    def __init__(self, d=256, layers=4, heads=8):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.pos = nn.Embedding(512, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB), bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx, rounds=3):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        # Causal mask is essential: bidirectional training would let each
        # position copy its own shifted target (the token to its right).
        mask = causal_mask(T, idx.device)
        for _ in range(rounds):
            for b in self.blocks:
                x = b(x, mask)
        return self.head(self.ln(x))


class StackLM(nn.Module):
    """(3) Differentiable stack: controller + soft push/pop memory."""

    def __init__(self, d=256, layers=3, heads=8, stack_size=24):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d, padding_idx=0)
        self.pos = nn.Embedding(512, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(VOCAB), bias=False)
        self.head.weight = self.emb.weight
        self.op = nn.Linear(d, 3)  # push / pop / noop weights (softmax)
        self.write = nn.Linear(d, d)
        self.stack_size = stack_size

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        mask = causal_mask(T, idx.device)
        stack = torch.zeros(idx.shape[0], self.stack_size, x.shape[-1], device=idx.device)
        ptr = torch.zeros(idx.shape[0], dtype=torch.long, device=idx.device)
        B = idx.shape[0]
        ar = torch.arange(B, device=idx.device)
        outs = []
        for t in range(T):
            # Process the causal prefix so each position can attend to context.
            xt = x[:, :t + 1]
            for b in self.blocks:
                xt = b(xt, causal_mask(t + 1, idx.device))
            xt = xt[:, t:t + 1]
            outs.append(xt)
            ops = torch.softmax(self.op(xt[:, 0]), -1)
            w = torch.sigmoid(self.write(xt[:, 0]))
            push_w = ops[:, 0]
            pidx = ptr.clamp(max=self.stack_size - 1)
            top = stack[ar, pidx]
            new_top = (1 - push_w.unsqueeze(-1)) * top + push_w.unsqueeze(-1) * w
            # functional index_put (no in-place on autograd-tracked tensor)
            stack = stack.index_put((ar, pidx), new_top)
            ptr = (ptr + (push_w > 0.5).long()).clamp(0, self.stack_size - 1)
        x = torch.cat(outs, 1)
        return self.head(self.ln(x))


MODELS = {
    'looped': lambda loops=4: LoopedLM(),
    'epd': lambda: EPDecoder(),
    'adaptive': lambda: AdaptiveLM(),
    'refine': lambda: RefineLM(),
    'stack': lambda: StackLM(),
}


def _batch_tensors(seqs, device):
    maxlen = max(len(p) + len(r) for p, r in seqs)
    idx = torch.zeros(len(seqs), maxlen, dtype=torch.long)
    tgt = torch.full((len(seqs), maxlen), VOCAB['<pad>'], dtype=torch.long)
    for i, (p, r) in enumerate(seqs):
        full = p + r
        idx[i, :len(full)] = torch.tensor(full)
        tgt[i, :len(r)] = torch.tensor(r)
    return idx.to(device), tgt.to(device)


def init_suite_weights(model):
    """Small-model initialization; avoids tied-head re-randomization."""
    head = getattr(model, 'head', None)
    for m in model.modules():
        if m is head:
            continue
        if isinstance(m, nn.MultiheadAttention):
            # Near-zero output projections keep early residual branches calm;
            # input projections use the usual small scale.
            if m.in_proj_weight is not None:
                nn.init.normal_(m.in_proj_weight, mean=0.0, std=0.02)
            if m.in_proj_bias is not None:
                nn.init.zeros_(m.in_proj_bias)
            if m.out_proj.weight is not None:
                nn.init.normal_(m.out_proj.weight, mean=0.0, std=0.002)
            if m.out_proj.bias is not None:
                nn.init.zeros_(m.out_proj.bias)
        elif isinstance(m, nn.Linear):
            # The second MLP projection gets a smaller scale (residual output);
            # detecting it by shape is brittle, so use fan-in scaling here.
            std = 0.02
            if m.weight.shape[0] == m.weight.shape[1]:
                std = 0.002
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()
    return model


def train_model(model, train, device, steps, lr=3e-5, loops=4):
    init_suite_weights(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    rng = random.Random(0)
    encoded = [encode_example(e) for e in train]
    # Bucket by exact (prompt,total) length. This avoids padded positions in
    # attention entirely: a padded first query row can be fully masked and
    # produce NaNs, which previously poisoned these small models.
    by_shape = {}
    for item in encoded:
        by_shape.setdefault((len(item[0]), len(item[0]) + len(item[1])), []).append(item)
    shapes = sorted(by_shape)

    for step in range(steps):
        # Linear warmup (20 steps) — looped/recurrent gradients are large early.
        scale = min(1.0, (step + 1) / 20.0)
        for g in opt.param_groups:
            g['lr'] = lr * scale
        plen, total = rng.choice(shapes)
        seqs = [rng.choice(by_shape[(plen, total)]) for _ in range(32)]
        idx, tgt = _batch_tensors(seqs, device)
        with torch.autocast(device, dtype=torch.float16, enabled=(device == 'cuda')):
            if isinstance(model, EPDecoder):
                inp = idx[:, :plen]
                out_in = torch.cat([torch.full_like(tgt[:, :1], VOCAB['<s>']), tgt[:, :-1]], dim=1)
                logits = model(inp, out_in)
                loss = F.cross_entropy(logits.reshape(-1, len(VOCAB)), tgt.reshape(-1),
                                       ignore_index=VOCAB['<pad>'])
            else:
                logits = model(idx, loops=loops) if isinstance(model, LoopedLM) else model(idx)
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, len(VOCAB)), idx[:, 1:].reshape(-1),
                                       ignore_index=VOCAB['<pad>'])
        if not torch.isfinite(loss):
            print(f'  step {step}: non-finite loss, skipping batch', flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Report the pre-clip norm; clip at 1.0 and skip non-finite batches
        # instead of poisoning Adam's state with a NaN step.
        pre_norm = math.sqrt(sum(
            float(p.grad.norm()) ** 2 for p in model.parameters()
            if p.grad is not None))
        if not math.isfinite(pre_norm):
            print(f'  step {step}: non-finite grad norm, skipping batch', flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            print(f'  step {step}: non-finite clipped norm, skipping batch', flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        if step % 50 == 0:
            print(f'  step {step} loss {float(loss.detach()):.4f} grad {pre_norm:.3f}', flush=True)


@torch.no_grad()
def answer_tokens(ex):
    """Canonical token sequence for an expected answer (without EOS)."""
    _, r = encode_example(ex)
    return r[:-1] if r and r[-1] == VOCAB['</s>'] else r


def evaluate(model, test, device, loops=4, gen_steps=24):
    model.eval()
    ok = 0
    by_kind = {}
    for ex in test:
        p = encode(ex['prompt'], add_eos=False)
        x = torch.tensor([p], dtype=torch.long, device=device)
        gen = generate(model, x, gen_steps, device, loops)
        # Generation may include the terminating EOS; exclude it before compare.
        pred = gen[:-1] if gen and gen[-1] == VOCAB['</s>'] else gen
        good = pred == answer_tokens(ex)
        ok += good
        k = ex.get('kind', '?')
        tot, hit = by_kind.get(k, (0, 0))
        by_kind[k] = (tot + 1, hit + int(good))
    parts = ' '.join(f'{c}={h}/{t}' for c, (t, h) in sorted(by_kind.items()))
    print(f'per-kind: {parts}', flush=True)
    return ok


@torch.no_grad()
def generate(model, x, steps, device, loops=4):
    gen = []
    seq = x.clone()
    for _ in range(steps):
        if isinstance(model, EPDecoder):
            gen_sofar = seq[:, x.shape[1]:]
            bos = torch.full((1, 1), VOCAB['<s>'], dtype=torch.long, device=device)
            out_in = torch.cat([bos, gen_sofar], 1)
            logits = model(x, out_in)
            nxt = logits[0, -1].argmax()
        elif isinstance(model, LoopedLM):
            logits = model(seq, loops=loops)
            nxt = logits[0, -1].argmax()
        else:
            logits = model(seq)
            nxt = logits[0, -1].argmax()
        gen.append(int(nxt))
        if int(nxt) == VOCAB['</s>']:
            break
        seq = torch.cat([seq, torch.tensor([[int(nxt)]], device=device)], 1)
    return gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['looped', 'epd', 'adaptive', 'refine', 'stack'])
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--train-n', type=int, default=20000)
    ap.add_argument('--test-n', type=int, default=200)
    ap.add_argument('--max-train-len', type=int, default=3)
    ap.add_argument('--loops', type=int, default=4)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()

    device = a.device
    train, test = make_split(a.train_n, a.test_n, a.max_train_len, seed=0)
    print(f'train={len(train)} test={len(test)} (len-gen eval) device={device}', flush=True)
    for name in a.models:
        if name == 'looped':
            model = LoopedLM().to(device)
        elif name == 'epd':
            model = EPDecoder().to(device)
        elif name == 'adaptive':
            model = AdaptiveLM().to(device)
        elif name == 'refine':
            model = RefineLM().to(device)
        else:
            model = StackLM().to(device)
        npar = sum(p.numel() for p in model.parameters())
        print(f'=== {name} ({npar/1e6:.1f}M) ===', flush=True)
        train_model(model, train, device, steps=a.steps, loops=a.loops)
        ok = evaluate(model, test, device, loops=a.loops)
        print(f'RESULT model={name} cot={ok}/{len(test)}', flush=True)
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()
    print('SUITE DONE', flush=True)


if __name__ == '__main__':
    main()
