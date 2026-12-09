"""Experiment 8: STaR loop (sample -> keep correct -> retrain).

The model bootstraps its own reasoning: for each training question it samples
traces, keeps only those whose extracted answer matches the known answer, and
fine-tunes on the survivors. Two to three rounds is usually enough to see
whether the loop improves or collapses to memorized templates.

Usage on Kaggle:
    python star.py --rounds 3 --samples 8 --questions 3000
"""
import argparse
import glob
import json
import os
import random
import re
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import extract_answer, is_correct, sample_traces


def find_checkpoint():
    emas = glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True) or \
           glob.glob('/kaggle/input/**/*step*.pt', recursive=True)
    return sorted(emas, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]


def find_tokenizer():
    for p in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True):
        return p
    raise SystemExit('no tokenizer')


def sft_epoch(model, tok, examples, opt, cfg, device, rng, max_len=512):
    model.train()
    order = list(range(len(examples)))
    rng.shuffle(order)
    total = 0.0
    for j, i in enumerate(order):
        prompt, response = examples[i]
        p = tok.encode(prompt).ids
        r = tok.encode(response).ids
        ids = p + r
        if len(ids) < 4 or len(ids) > max_len:
            continue
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.autocast(device, dtype=torch.float16, enabled=(device == 'cuda')):
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            start = max(0, len(p) - 1)
            loss = F.cross_entropy(logits[:, start:].reshape(-1, cfg.vocab),
                                   y[:, start:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += float(loss)
        if j % 500 == 0:
            print(f'  sft {j}/{len(order)} loss {float(loss):.4f}', flush=True)
    return total / max(len(order), 1)


def evaluate(model, tok, test, device, k=1):
    model.eval()
    ok = 0
    for ex in test:
        traces = sample_traces(model, tok, ex['prompt'], k=k, temp=0.8,
                               steps=48, device=device)
        ok += is_correct(extract_answer(traces[0]), ex['answer'])
    return ok / len(test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--questions', type=int, default=3000)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=5e-5)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    from lm_model import LMConfig, CausalLM

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(find_checkpoint(), map_location=device, weights_only=False)
    cfg = LMConfig(**ck['config'])
    model = CausalLM(cfg).to(device)
    model.load_state_dict(ck['model'])
    tok = Tokenizer.from_file(find_tokenizer())
    train = [json.loads(l) for l in open('/kaggle/working/sft_train.jsonl')]
    test = [json.loads(l) for l in open('/kaggle/working/sft_test.jsonl')][:200]
    rng = random.Random(0)
    # only questions with a known numeric answer are usable for filtering
    pool = []
    for ex in train[: a.questions]:
        m = re.search(r'answer is ([\d.]+)', ex['response'])
        if m:
            pool.append({'prompt': ex['prompt'], 'answer': m.group(1)})
    pool = pool[: a.questions]
    print('Star pool', len(pool), 'test', len(test), flush=True)
    print('round 0 (base) test', round(evaluate(model, tok, test, device), 3), flush=True)

    for rnd in range(1, a.rounds + 1):
        kept = []
        acc = 0
        for i, ex in enumerate(pool):
            traces = sample_traces(model, tok, ex['prompt'], k=a.samples,
                                   temp=0.9, steps=48, device=device)
            good = [t for t in traces if is_correct(extract_answer(t), ex['answer'])]
            acc += bool(good)
            for t in good[:2]:
                kept.append((ex['prompt'], t))
            if i % 200 == 0:
                print(f' round {rnd} sample {i}/{len(pool)} solve_rate {acc/(i+1):.3f}', flush=True)
        print(f'round {rnd} kept {len(kept)} traces (solve {acc/len(pool):.3f})', flush=True)
        if not kept:
            print('no survivors, stopping', flush=True)
            break
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        for _ in range(a.epochs):
            sft_epoch(model, tok, kept, opt, cfg, device, rng)
        v = evaluate(model, tok, test, device)
        print(f'round {rnd} test pass@1 {v:.3f}', flush=True)
        torch.save({'model': model.state_dict(), 'config': ck['config'],
                    'step': f'star{rnd}', 'base_step': ck.get('step')},
                   f'/kaggle/working/star_round{rnd}.pt')


if __name__ == '__main__':
    main()
