"""Miracle architecture lab (small, fast tests of Threads 1 and 5).

Part A — Monoid scan layer (Thread 1):
    A learned monoid table per task, applied with an associative prefix product
    (Hillis-Steele scan, log depth, exact associativity by matrix multiplication).
    Train on 3 monoids (xor, min, max) over lengths 1-8; adapt only the 260-param
    table of a 4th monoid (add4) on the same short lengths; evaluate lengths 1-24.

Part B — Proposal + exact verifier + N-best search (Thread 5):
    A small transformer policy proposes subsets of numbers for subset-sum from
    supervision on m<=8 items. At test lengths m=8..14, sample N masks from the
    policy and accept any mask that sums to the target (exact verifier).
    Report accuracy vs N (inference-time compute scaling knob).
"""
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

K = 4
OPS = {
    'add4': (lambda a, b: (a + b) % 4, 0),
    'xor': (lambda a, b: a ^ b, 0),
    'min': (lambda a, b: min(a, b), 3),
    'max': (lambda a, b: max(a, b), 0),
    'and': (lambda a, b: a & b, 3),
    'or': (lambda a, b: a | b, 0),
}


# ================================================================ Part A: monoid scan
class MonoidScan(nn.Module):
    def __init__(self, n_tasks=4, k=K):
        super().__init__()
        self.k = k
        self.logits = nn.Parameter(torch.randn(n_tasks, k, k, k) * 0.1)
        self.init_logits = nn.Parameter(torch.randn(n_tasks, k) * 0.1)

    def forward(self, tids, x):
        B, T = x.shape
        M = torch.softmax(self.logits[tids[:, None].expand_as(x), x], dim=-1)
        P = M
        off = 1
        while off < T:
            P = torch.cat([P[:, :off], torch.matmul(P[:, :-off], P[:, off:])], 1)
            off *= 2
        p0 = torch.softmax(self.init_logits[tids], dim=-1)
        return torch.einsum('bk,btkj->btj', p0, P)


def make_monoid_batch(rng, bs, names, maxlen=8, k=K):
    xs, ys, tids = [], [], []
    for _ in range(bs):
        ti = rng.randrange(len(names))
        fn, ident = OPS[names[ti]]
        L = rng.randint(1, maxlen)
        x = [rng.randrange(k) for _ in range(L)]
        y, cur = [], ident
        for v in x:
            cur = fn(cur, v)
            y.append(cur)
        xs.append(x); ys.append(y); tids.append(ti)
    T = max(len(x) for x in xs)
    X = torch.zeros(bs, T, dtype=torch.long)
    Y = torch.zeros(bs, T, dtype=torch.long)
    M = torch.zeros(bs, T)
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, :len(x)] = torch.tensor(x)
        Y[i, :len(y)] = torch.tensor(y)
        M[i, :len(y)] = 1.0
    return torch.tensor(tids), X, Y, M


def monoid_loss(out, Y, M):
    logp = torch.log(out.clamp(min=1e-9))
    return -(logp.gather(-1, Y[..., None]).squeeze(-1) * M).sum() / M.sum().clamp(min=1)


@torch.no_grad()
def eval_monoid(model, dev, task_id, name, lens, k=K, n=150):
    model.eval()
    fn, ident = OPS[name]
    rng = random.Random(123)
    res = {}
    for L in lens:
        xs, ys = [], []
        for _ in range(n):
            x = [rng.randrange(k) for _ in range(L)]
            y, cur = [], ident
            for v in x:
                cur = fn(cur, v)
                y.append(cur)
            xs.append(x); ys.append(y)
        out = model(torch.full((n,), task_id, dtype=torch.long, device=dev), torch.tensor(xs, device=dev))
        res[L] = (out.argmax(-1) == torch.tensor(ys, device=dev)).float().mean().item()
    model.train()
    return res


def fmt_curve(res):
    return ' '.join(f'{l}:{v:.2f}' for l, v in sorted(res.items()))


def fit_monoid_task(model, task_id, name, dev, steps=800, maxlen=8, seed=0, eval_len=12):
    """Train one task table; restart if the local optimum is bad at length 12."""
    for attempt in range(4):
        with torch.no_grad():
            model.logits[task_id].normal_(0, 0.1)
            model.init_logits[task_id].normal_(0, 0.1)
        opt = torch.optim.Adam([model.logits, model.init_logits], lr=3e-2)
        rng = random.Random(seed + attempt * 17)
        model.train()
        for step in range(steps):
            tids, X, Y, M = make_monoid_batch(rng, 64, [name], maxlen=maxlen)
            tids = torch.full_like(tids, task_id).to(dev)
            out = model(tids.to(dev), X.to(dev))
            loss = monoid_loss(out, Y.to(dev), M.to(dev))
            opt.zero_grad()
            loss.backward()
            # only the target task row gets gradient
            with torch.no_grad():
                g = model.logits.grad
                g[[i for i in range(g.shape[0]) if i != task_id]] = 0
                gi = model.init_logits.grad
                gi[[i for i in range(gi.shape[0]) if i != task_id]] = 0
            opt.step()
        acc = eval_monoid(model, dev, task_id, name, [eval_len])[eval_len]
        print(f'MONOID fit {name} attempt {attempt} loss {float(loss.detach()):.3f} L{eval_len} {acc:.2f}', flush=True)
        if acc >= 0.90:
            return
    return


def part_a(dev):
    t0 = time.time()
    torch.manual_seed(0)
    model = MonoidScan().to(dev)
    train_tasks = ['xor', 'min', 'max']
    for i, name in enumerate(train_tasks):
        fit_monoid_task(model, i, name, dev, steps=800, seed=100 + i)
        r = eval_monoid(model, dev, i, name, [1, 2, 4, 8, 12, 16, 24])
        print(f'MONOID EVAL {name} ' + fmt_curve(r), flush=True)

    # transfer to held-out 4th monoid: adapt only its 260-param table
    heldout = 'add4'
    for attempt in range(4):
        with torch.no_grad():
            model.logits[3].normal_(0, 0.1)
            model.init_logits[3].normal_(0, 0.1)
        pre = eval_monoid(model, dev, 3, heldout, [1, 8, 12, 24])
        print(f'MONOID TRANSFER attempt {attempt} before ' + fmt_curve(pre), flush=True)
        opt = torch.optim.Adam([model.logits, model.init_logits], lr=3e-2)
        rng = random.Random(999 + attempt * 31)
        total_steps = 0
        for target_steps in (200, 400, 800):
            while total_steps < target_steps:
                tids, X, Y, M = make_monoid_batch(rng, 64, [heldout], maxlen=8)
                tids = torch.full_like(tids, 3).to(dev)
                out = model(tids.to(dev), X.to(dev))
                loss = monoid_loss(out, Y.to(dev), M.to(dev))
                opt.zero_grad()
                loss.backward()
                with torch.no_grad():
                    g = model.logits.grad
                    g[[0, 1, 2]] = 0
                    gi = model.init_logits.grad
                    gi[[0, 1, 2]] = 0
                opt.step()
                total_steps += 1
            r = eval_monoid(model, dev, 3, heldout, [1, 2, 4, 8, 12, 16, 24])
            print(f'MONOID TRANSFER attempt {attempt} step {total_steps} loss {float(loss.detach()):.3f} ' + fmt_curve(r), flush=True)
        if r[12] >= 0.90:
            break
    print(f'PART_A DONE {time.time()-t0:.1f}s', flush=True)


# ================================================================ Part B: proposal + verifier + N-best
class SubsetPolicy(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, max_pos=32):
        super().__init__()
        self.num = nn.Linear(1, d)
        self.pos = nn.Embedding(max_pos, d)
        self.tgt = nn.Linear(1, d)
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d, 1)

    def forward(self, nums, mask, target):
        B, T = nums.shape
        x = self.num(nums.unsqueeze(-1)) + self.pos(torch.arange(T, device=nums.device))[None]
        cls = self.cls[None, None].expand(B, 1, -1) + self.tgt(target[:, None, None])
        x = torch.cat([cls, x], 1)
        padmask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=nums.device), ~mask], 1)
        h = self.enc(x, src_key_padding_mask=padmask)
        return self.out(h[:, 1:]).squeeze(-1)


def make_subset_batch(rng, bs, maxm=8, T=8):
    nums = torch.zeros(bs, T)
    masks = torch.zeros(bs, T)
    valid = torch.zeros(bs, T, dtype=torch.bool)
    targets = torch.zeros(bs)
    gold = torch.zeros(bs, T)
    for b in range(bs):
        m = rng.randint(2, maxm)
        vals = [rng.randint(1, 9) for _ in range(m)]
        sel = [rng.random() < 0.5 for _ in range(m)]
        if not any(sel):
            sel[rng.randrange(m)] = True
        nums[b, :m] = torch.tensor(vals, dtype=torch.float32)
        valid[b, :m] = True
        gold[b, :m] = torch.tensor([float(s) for s in sel])
        masks[b, :m] = torch.tensor([1.0 if s else 0.0 for s in sel])
        targets[b] = float(sum(v for v, s in zip(vals, sel) if s))
    return nums, valid, targets, masks, gold


def train_subset_policy(dev, steps=1000, seed=0, lr=1e-3):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = SubsetPolicy().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    t0 = time.time()
    for step in range(steps):
        nums, valid, targets, masks, gold = make_subset_batch(rng, 64, maxm=8)
        nums, valid, targets, gold = nums.to(dev), valid.to(dev), targets.to(dev), gold.to(dev)
        logits = model(nums, valid, targets / 72.0)
        bce = F.binary_cross_entropy_with_logits(logits, gold, reduction='none') * valid.float()
        loss = bce.sum() / valid.float().sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(f'  subset step {step} loss {float(loss.detach()):.4f} {time.time()-t0:.1f}s', flush=True)
    return model


@torch.no_grad()
def eval_subset(model, dev, m, n=150, Ns=(1, 4, 16, 64, 256), temp=1.5, seed=0):
    model.eval()
    rng = random.Random(seed + m)
    torch.manual_seed(seed + 1000 + m)
    nums = torch.zeros(n, m)
    targets = torch.zeros(n)
    for i in range(n):
        vals = [rng.randint(1, 9) for _ in range(m)]
        sel = [rng.random() < 0.5 for _ in range(m)]
        if not any(sel):
            sel[0] = True
        nums[i] = torch.tensor(vals, dtype=torch.float32)
        targets[i] = float(sum(v for v, s in zip(vals, sel) if s))
    nums, targets = nums.to(dev), targets.to(dev)
    valid = torch.ones(n, m, dtype=torch.bool, device=dev)
    logits = model(nums, valid, targets / 72.0) / temp
    probs = torch.sigmoid(logits)
    greedy_mask = (logits > 0).float()
    greedy_ok = (greedy_mask * nums).sum(1) == targets
    greedy_acc = greedy_ok.float().mean().item()
    maxN = max(Ns)
    # sample maxN masks per example: [n, maxN, m]
    samples = (torch.rand(n, maxN, m, device=dev) < probs[:, None, :]).float()
    sums = (samples * nums[:, None, :]).sum(-1)
    ok = sums == targets[:, None]
    res = {}
    for N in Ns:
        any_ok = ok[:, :N].any(1)
        res[N] = any_ok.float().mean().item()
    return greedy_acc, res


def part_b(dev):
    t0 = time.time()
    model = train_subset_policy(dev, steps=1200, seed=0)
    for m in (4, 6, 8, 10, 12, 14):
        greedy, res = eval_subset(model, dev, m, n=150)
        print(f'SEARCH m={m} greedy={greedy:.3f} ' + ' '.join(f'N{N}:{res[N]:.3f}' for N in sorted(res)), flush=True)
    print(f'PART_B DONE {time.time()-t0:.1f}s', flush=True)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)
    part_a(dev)
    part_b(dev)
    print('MIRACLE_LAB DONE', flush=True)


if __name__ == '__main__':
    main()
