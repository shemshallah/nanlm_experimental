"""Self-play curriculum for the compare CA.

Loop: train a round -> evaluate per length -> the model's own accuracy defines
the frontier (lengths where it is neither solved nor hopeless) -> add exactly
verified examples at frontier lengths -> train the next round.

Control: the same model and step budget on the static <=6-digit corpus.
The point is whether the frontier moves outward on its own.
"""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

CH = 64


def digits(n):
    return [int(c) for c in str(abs(n))]


class CAUpdate(nn.Module):
    def __init__(self, ch=CH):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=1)
        self.norm = nn.LayerNorm(ch)
        self.mlp = nn.Sequential(nn.Linear(ch, 2 * ch), nn.GELU(), nn.Linear(2 * ch, ch))

    def forward(self, h, iters):
        for _ in range(iters):
            h = h + self.mlp(self.norm(self.conv(h.transpose(1, 2)).transpose(1, 2)))
        return h


class CompareCA(nn.Module):
    def __init__(self, ch=CH):
        super().__init__()
        self.emb_a = nn.Embedding(10, ch)
        self.emb_b = nn.Embedding(10, ch)
        self.update = CAUpdate(ch)
        self.out = nn.Linear(ch, 3)

    def forward(self, da, db, iters):
        return self.out(self.update(self.emb_a(da) + self.emb_b(db), iters))


def decision_targets(a, b):
    dec, row = 0, []
    for x, y in zip(digits(a), digits(b)):
        if dec == 0:
            if x < y:
                dec = 1
            elif x > y:
                dec = 2
        row.append(dec)
    return row


def rand_pair(rng, n):
    a = rng.randint(10 ** (n - 1) if n > 1 else 0, 10 ** n - 1)
    b = rng.randint(10 ** (n - 1) if n > 1 else 0, 10 ** n - 1)
    return a, b


def build_corpus(maxn=6, per=400, seed=0):
    rng = random.Random(seed)
    return {n: [rand_pair(rng, n) for _ in range(per)] for n in range(1, maxn + 1)}


def train_round(model, corpus, dev, steps, lr=1e-3, seed=0, bs=64):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(seed)
    model.train()
    lengths = sorted(corpus)
    for step in range(steps):
        n = rng.choice(lengths)
        pairs = [corpus[n][rng.randrange(len(corpus[n]))] for _ in range(bs)]
        da = torch.tensor([digits(a) for a, b in pairs], device=dev)
        db = torch.tensor([digits(b) for a, b in pairs], device=dev)
        tgt = torch.tensor([decision_targets(a, b) for a, b in pairs], device=dev)
        logits = model(da, db, n + 2)
        loss = F.cross_entropy(logits.reshape(-1, 3), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model, dev, maxn=12, per=50):
    model.eval()
    accs = {}
    for n in range(1, maxn + 1):
        rng = random.Random(1000 * n)
        pairs = [rand_pair(rng, n) for _ in range(per)]
        da = torch.tensor([digits(a) for a, b in pairs], device=dev)
        db = torch.tensor([digits(b) for a, b in pairs], device=dev)
        pred = model(da, db, n + 2).argmax(-1)[:, -1]
        gold = torch.tensor([0 if a == b else (1 if a < b else 2) for a, b in pairs], device=dev)
        accs[n] = (pred == gold).float().mean().item()
    return accs


def fmt(accs):
    return ' '.join(f'{n}:{accs[n]:.2f}' for n in sorted(accs))


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, flush=True)

    torch.manual_seed(0)
    m = CompareCA().to(dev)
    corpus = build_corpus()
    train_round(m, corpus, dev, steps=15000, seed=1)
    print('CONTROL ' + fmt(evaluate(m, dev)), flush=True)
    del m

    torch.manual_seed(0)
    m = CompareCA().to(dev)
    corpus = build_corpus()
    added = 0
    for rnd in range(6):
        loss = train_round(m, corpus, dev, steps=2500, seed=100 + rnd)
        accs = evaluate(m, dev)
        print(f'ROUND {rnd} loss {loss:.3f} ' + fmt(accs), flush=True)
        frontier = [n for n in range(1, 13) if 0.05 < accs[n] < 0.95]
        if not frontier:
            cand = [n for n in range(1, 13) if accs[n] < 0.95]
            frontier = [min(cand)] if cand else [12]
        rng = random.Random(rnd)
        for n in frontier:
            corpus.setdefault(n, [])
            for _ in range(100):
                corpus[n].append(rand_pair(rng, n))
            added += 100
        print('  frontier', frontier, 'added', added, 'corpus', {k: len(v) for k, v in sorted(corpus.items())}, flush=True)
    print('SELFPLAY ' + fmt(evaluate(m, dev)), flush=True)
    print('SELFPLAY DONE', flush=True)


if __name__ == '__main__':
    main()
