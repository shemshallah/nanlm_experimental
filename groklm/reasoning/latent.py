"""Latent reasoning sidecar: a dedicated ~21M stack trained with continuous
thought tokens (Coconut-style) instead of verbal chain-of-thought.

The base trunk is frozen. Only the extra blocks and the latent projection train.
Each step: compute k latent thoughts by feeding the last hidden state back as the
next token embedding, then train the answer tokens that follow them.

Usage:
    python latent.py --limit 500 --latent-k 4 --test-n 100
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

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
from common import extract_answer, is_correct, tokenize_example


def find_checkpoint():
    emas = glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True) or \
           glob.glob('/kaggle/input/**/*step*.pt', recursive=True)
    return sorted(emas, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]


def find_tokenizer():
    for p in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True):
        return p
    raise SystemExit('no tokenizer.json under /kaggle/input')


def build_latent_model(cfg_dict, device, init_path, extra_layers=3):
    from lm_model import LMConfig, CausalLM
    cfg2 = dict(cfg_dict)
    cfg2['extra_layers'] = extra_layers
    cfg2['latent_proj'] = True
    model = CausalLM(LMConfig(**cfg2)).to(device)
    ck = torch.load(init_path, map_location=device, weights_only=False)
    res = model.load_state_dict(ck['model'], strict=False)
    print(f'built latent model extra={extra_layers} from '
          f'{os.path.basename(init_path)} step={ck.get("step")} '
          f'missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}', flush=True)
    return model, ck


def set_trainable(model, mode='latent'):
    base = model.cfg.layers
    prefixes = tuple(f'blocks.{i}.' for i in range(base, base + model.cfg.extra_layers))
    n = 0
    for name, p in model.named_parameters():
        if mode == 'joint':
            p.requires_grad_(True)
        else:
            p.requires_grad_(name.startswith(prefixes) or name.startswith('latent_proj'))
        n += int(p.requires_grad)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'mode={mode} trainable tensors={n} params={total/1e6:.2f}M '
          f'of {sum(p.numel() for p in model.parameters())/1e6:.2f}M', flush=True)
    return total


def load_examples(path, limit=0):
    rows = [json.loads(l) for l in open(path)]
    random.Random(0).shuffle(rows)
    ex = [(r['prompt'], r['response']) for r in rows]
    return ex[:limit] if limit else ex


def train_latent(model, tok, examples, opt, cfg, device, k=4, epochs=1, tag='latent'):
    model.train()
    for epoch in range(epochs):
        for i, (prompt, response) in enumerate(examples):
            p_ids, r_ids = tokenize_example(tok, prompt, response)
            if len(p_ids) + len(r_ids) + k > 512:
                continue
            x = torch.tensor([p_ids], dtype=torch.long, device=device)
            y = torch.tensor([r_ids], dtype=torch.long, device=device)
            with torch.autocast(device, dtype=torch.float16, enabled=(device == 'cuda')):
                logits, _ = model.forward_latent_answer(x, y, k)
                start = len(p_ids) + k - 1
                loss = F.cross_entropy(logits[:, start:start + len(r_ids)].reshape(-1, cfg.vocab),
                                       y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            if i % 100 == 0:
                print(f'{tag} epoch {epoch} step {i}/{len(examples)} loss {float(loss):.4f}', flush=True)


@torch.no_grad()
def latent_generate(model, tok, prompt, k, steps, device):
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.autocast(device, dtype=torch.float16, enabled=(device == 'cuda')):
        lat = model.latent_prefix(x, k)
        seq_emb = torch.cat([model.emb(x), lat], 1)
        pads = torch.full_like(x[:, :1].expand(-1, k), model.cfg.pad_id) if k else x.new_empty((1, 0))
        seq_ids = torch.cat([x, pads], 1)
        gen = []
        for _ in range(steps):
            h, _ = model.trunk_from_emb(seq_emb, seq_ids)
            logits = model.head(h)[:, -1]
            nxt = logits.argmax(-1, keepdim=True)
            gen.append(nxt)
            seq_emb = torch.cat([seq_emb, model.emb(nxt)], 1)
            seq_ids = torch.cat([seq_ids, nxt], 1)
    return tok.decode([t.item() for t in gen])


@torch.no_grad()
def evaluate_latent(model, tok, test, device, k=4, steps=48):
    model.eval()
    ok = 0
    by_cat = {}
    for ex in test:
        text = latent_generate(model, tok, ex['prompt'], k, steps, device)
        good = is_correct(extract_answer(text), ex['answer'])
        ok += good
        c = ex.get('category', 'word')
        tot, hit = by_cat.get(c, (0, 0))
        by_cat[c] = (tot + 1, hit + int(good))
    parts = ' '.join(f'{c}={h}/{t}' for c, (t, h) in sorted(by_cat.items()))
    print(f'per-category: {parts}', flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default=None)
    ap.add_argument('--extra-layers', type=int, default=3)
    ap.add_argument('--latent-k', type=int, default=4)
    ap.add_argument('--limit', type=int, default=500)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--test-n', type=int, default=100)
    ap.add_argument('--train-file', default='/kaggle/working/dense_train.jsonl')
    ap.add_argument('--test-file', default='/kaggle/working/dense_test.jsonl')
    ap.add_argument('--out', default='/kaggle/working/latent.pt')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--joint', action='store_true',
                    help='also unfreeze the base (incorporation) after latent training')
    a = ap.parse_args()
    from tokenizers import Tokenizer
    from dataclasses import asdict

    device = a.device
    tok = Tokenizer.from_file(find_tokenizer())
    init = a.init or find_checkpoint()
    ck0 = torch.load(init, map_location='cpu', weights_only=False)
    model, _ = build_latent_model(ck0['config'], device, init, a.extra_layers)
    test = [json.loads(l) for l in open(a.test_file)][:a.test_n]
    examples = load_examples(a.train_file, limit=a.limit)
    print(f'examples={len(examples)} test={len(test)} k={a.latent_k} device={device}', flush=True)

    set_trainable(model, 'latent')
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=0.01)
    train_latent(model, tok, examples, opt, model.cfg, device, k=a.latent_k,
                 epochs=a.epochs, tag='latent')
    ok = evaluate_latent(model, tok, test, device, k=a.latent_k)
    print(f'RESULT phase=latent cot={ok}/{len(test)} k={a.latent_k}', flush=True)
    torch.save({'model': model.state_dict(), 'config': asdict(model.cfg),
                'step': 'latent', 'base_step': ck0.get('step')}, a.out)
    print('saved', a.out, flush=True)

    if a.joint:
        set_trainable(model, 'joint')
        opt2 = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
        train_latent(model, tok, examples[:400], opt2, model.cfg, device,
                     k=a.latent_k, epochs=1, tag='joint')
        ok2 = evaluate_latent(model, tok, test, device, k=a.latent_k)
        print(f'RESULT phase=joint cot={ok2}/{len(test)} k={a.latent_k}', flush=True)
        torch.save({'model': model.state_dict(), 'config': asdict(model.cfg),
                    'step': 'latent_joint', 'base_step': ck0.get('step')},
                   '/kaggle/working/latent_joint.pt')
        print('saved latent_joint.pt', flush=True)


if __name__ == '__main__':
    main()
