"""Experiment 5: a small verifier head over the frozen trunk.

The trunk stays frozen; only a d -> 256 -> 1 MLP is trained (~0.2M params) to
predict whether a candidate trace ends in a correct answer. It enables best-of-n
reranking and is the value function for search.

Usage on Kaggle:
    python verifier.py --train
    python verifier.py --eval
"""
import argparse
import glob
import json
import os
import random
import re
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import extract_answer, is_correct, sample_traces


class Verifier(nn.Module):
    def __init__(self, d, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(),
                                nn.Linear(hidden, 1))

    def forward(self, h):
        return self.net(h).squeeze(-1)

    def score(self, model, tok, prompt, traces, device='cuda'):
        hs = []
        with torch.no_grad():
            for t in traces:
                ids = tok.encode(prompt + t).ids
                x = torch.tensor([ids], dtype=torch.long, device=device)
                h, _ = model.trunk(x)
                hs.append(h[0, -1])
        return self(torch.stack(hs)).sigmoid().tolist()


def load_verifier(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    v = Verifier(ck['d']).to(device).eval()
    v.load_state_dict(ck['model'])
    return v


def find_checkpoint():
    emas = glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True) or \
           glob.glob('/kaggle/input/**/*step*.pt', recursive=True)
    return sorted(emas, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]


def find_tokenizer():
    for p in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True):
        return p
    raise SystemExit('no tokenizer')


def load_model(device):
    from lm_model import LMConfig, CausalLM
    ck = torch.load(find_checkpoint(), map_location=device, weights_only=False)
    cfg = LMConfig(**ck['config'])
    model = CausalLM(cfg).to(device).eval()
    model.load_state_dict(ck['model'])
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg, ck


def build_candidates(model, tok, test, k, device):
    rows = []
    for ex in test:
        traces = sample_traces(model, tok, ex['prompt'], k=k, temp=0.9,
                               steps=48, device=device)
        for t in traces:
            rows.append((ex['prompt'], t, int(is_correct(extract_answer(t), ex['answer']))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--eval', action='store_true')
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--lr', type=float, default=1e-3)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, cfg, ck = load_model(device)
    tok = Tokenizer.from_file(find_tokenizer())
    test = [json.loads(l) for l in open('/kaggle/working/sft_test.jsonl')]
    random.Random(0).shuffle(test)

    if a.train:
        rows = build_candidates(model, tok, test[:300], a.k, device)
        print('candidates', len(rows), 'pos rate',
              sum(r[2] for r in rows) / len(rows), flush=True)
        H = []
        with torch.no_grad():
            for prompt, t, lab in rows:
                ids = tok.encode(prompt + t).ids
                h, _ = model.trunk(torch.tensor([ids], dtype=torch.long, device=device))
                H.append(h[0, -1])
        H = torch.stack(H).detach()
        labels = torch.tensor([r[2] for r in rows], dtype=torch.float32, device=device)
        verifier = Verifier(cfg.d).to(device)
        opt = torch.optim.AdamW(verifier.parameters(), lr=a.lr)
        n = len(rows)
        for step in range(a.steps):
            idx = torch.randint(0, n, (128,), device=device)
            logits = verifier(H[idx])
            loss = F.binary_cross_entropy_with_logits(logits, labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 250 == 0:
                with torch.no_grad():
                    acc = ((verifier(H) > 0).float() == labels).float().mean()
                print(f'step {step} loss {float(loss):.4f} train_acc {float(acc):.3f}', flush=True)
        torch.save({'model': verifier.state_dict(), 'd': cfg.d},
                   '/kaggle/working/verifier.pt')
        print('saved verifier.pt', flush=True)

    if a.eval:
        verifier = load_verifier('/kaggle/working/verifier.pt', device)
        test = test[300:500]
        p1 = pvote = poracle = pver = 0
        for ex in test:
            traces = sample_traces(model, tok, ex['prompt'], k=a.k, temp=0.9,
                                   steps=48, device=device)
            answers = [extract_answer(t) for t in traces]
            p1 += is_correct(answers[0], ex['answer'])
            from common import majority
            pvote += is_correct(majority(answers), ex['answer'])
            poracle += any(is_correct(x, ex['answer']) for x in answers)
            sc = verifier.score(model, tok, ex['prompt'], traces, device)
            pick = max(range(len(traces)), key=lambda j: sc[j])
            pver += is_correct(answers[pick], ex['answer'])
        n = len(test)
        print(f'VERIFIER_EVAL k={a.k} pass@1={p1/n:.3f} vote={pvote/n:.3f} '
              f'oracle={poracle/n:.3f} verifier={pver/n:.3f}', flush=True)


if __name__ == '__main__':
    main()
