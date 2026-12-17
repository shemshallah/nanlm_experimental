"""2D neural cellular automaton for dynamic programming (edit distance).

The Levenshtein table is a local recurrence on a grid:
    D[i,j] = min(D[i-1,j] + 1, D[i,j-1] + 1, D[i-1,j-1] + (a_i != b_j))
with D[i,0] = i and D[0,j] = j. A 2D CA with a shared 3x3 local update can compute
it for any string length: the recurrence is position-independent and iterated.

Supervision: every cell's distance digits (tens, ones) at every valid cell.
Train on strings of length <= 6, evaluate up to 12.
"""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

CH = 48
NONE = 10  # token for "no character" at boundary / padding


class DPCA(nn.Module):
    def __init__(self, ch=CH):
        super().__init__()
        self.emb_a = nn.Embedding(11, ch)
        self.emb_b = nn.Embedding(11, ch)
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm = nn.LayerNorm(ch)
        self.mlp = nn.Sequential(nn.Linear(ch, 2 * ch), nn.GELU(), nn.Linear(2 * ch, ch))
        self.out_t = nn.Linear(ch, 10)
        self.out_o = nn.Linear(ch, 10)

    def forward(self, ea, eb, iters):
        h = self.emb_a(ea) + self.emb_b(eb)
        for _ in range(iters):
            z = self.conv(h.permute(0, 3, 1, 2))
            z = self.mlp(self.norm(z.permute(0, 2, 3, 1)))
            h = h + z
        return self.out_t(h), self.out_o(h)


def edit_dist(a, b):
    la, lb = len(a), len(b)
    D = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        D[i][0] = i
    for j in range(lb + 1):
        D[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1,
                          D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    return D


def make_batch(rng, bs, L, dev):
    ea = torch.full((bs, L + 1, L + 1), NONE, dtype=torch.long)
    eb = torch.full((bs, L + 1, L + 1), NONE, dtype=torch.long)
    tt = torch.zeros(bs, L + 1, L + 1, dtype=torch.long)
    to = torch.zeros_like(tt)
    msk = torch.zeros(bs, L + 1, L + 1)
    lens, final = [], []
    for bi in range(bs):
        la, lb = rng.randint(1, L), rng.randint(1, L)
        a = [rng.randint(0, 9) for _ in range(la)]
        b = [rng.randint(0, 9) for _ in range(lb)]
        D = edit_dist(a, b)
        for i in range(la + 1):
            for j in range(lb + 1):
                msk[bi, i, j] = 1
                tt[bi, i, j] = D[i][j] // 10
                to[bi, i, j] = D[i][j] % 10
                if i >= 1:
                    ea[bi, i, j] = a[i - 1]
                if j >= 1:
                    eb[bi, i, j] = b[j - 1]
        lens.append((la, lb))
        final.append(D[la][lb])
    return (ea.to(dev), eb.to(dev), tt.to(dev), to.to(dev), msk.to(dev),
            lens, torch.tensor(final))


def train(model, dev, steps=20000, bs=64, maxL=6, log_every=1000):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = random.Random(0)
    model.train()
    for step in range(steps):
        L = rng.randint(2, maxL)
        ea, eb, tt, to, msk, _, _ = make_batch(rng, bs, L, dev)
        lt, lo = model(ea, eb, 2 * L)
        denom = msk.sum().clamp(min=1)
        loss = ((F.cross_entropy(lt.reshape(-1, 10), tt.reshape(-1), reduction='none')
                 + F.cross_entropy(lo.reshape(-1, 10), to.reshape(-1), reduction='none'))
                * msk.reshape(-1)).sum() / denom
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0:
            print(f'  step {step} loss {float(loss.detach()):.4f}', flush=True)


@torch.no_grad()
def evaluate(model, dev, maxL=12, per_L=50):
    model.eval()
    parts = []
    for L in range(2, maxL + 1, 2):
        rng = random.Random(1000 * L)
        ea, eb, tt, to, msk, lens, final = make_batch(rng, per_L, L, dev)
        lt, lo = model(ea, eb, 2 * L)
        pt, po = lt.argmax(-1), lo.argmax(-1)
        ans_ok = 0
        tab_ok = 0
        for bi, (la, lb) in enumerate(lens):
            val = pt[bi, la, lb].item() * 10 + po[bi, la, lb].item()
            ans_ok += int(val == final[bi].item())
            tab_ok += int(bool(((pt[bi] == tt[bi]) & (po[bi] == to[bi]) | (msk[bi] == 0)).all()))
        parts.append(f'L{L}: ans={ans_ok / per_L:.2f} table={tab_ok / per_L:.2f}')
    print('EVAL dp-ca ' + ' '.join(parts), flush=True)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    m = DPCA().to(dev)
    print('params', sum(p.numel() for p in m.parameters()), 'device', dev, flush=True)
    train(m, dev, maxL=10)
    evaluate(m, dev)
    print('DPCA DONE', flush=True)


if __name__ == '__main__':
    main()
