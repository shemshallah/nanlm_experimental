"""Reasoning sidecar: a ~21M-parameter block trained only on reasoning, then
joint training to incorporate it into the whole model, then distillation back
into the plain 110M base.

Phases
------
sidecar : freeze the base, train only the extra blocks (zero-init = identity at
          start) on chain-of-thought word problems.
joint   : load the sidecar model, unfreeze everything, train at low LR so the
          base learns to use the sidecar.
distill : teacher = joint model (frozen), student = plain 110M initialized from
          the joint model's base weights; CE + KL on the reasoning responses.

Short-test defaults are small (limit/examples and eval sizes are CLI options).
"""
import argparse
import copy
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
from common import (extract_answer, is_correct, tokenize_example)


def find_checkpoint(pattern='*ema_step*.pt'):
    cands = glob.glob(f'/kaggle/input/**/{pattern}', recursive=True)
    if not cands:
        cands = glob.glob('/kaggle/input/**/*step*.pt', recursive=True)
    if not cands:
        raise SystemExit('no checkpoint found under /kaggle/input')
    return sorted(cands, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]


def find_tokenizer():
    for p in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True):
        return p
    raise SystemExit('no tokenizer.json under /kaggle/input')


def build_model(cfg_dict, extra_layers, device, init_path):
    from lm_model import LMConfig, CausalLM
    cfg2 = dict(cfg_dict)
    cfg2['extra_layers'] = extra_layers
    model = CausalLM(LMConfig(**cfg2)).to(device)
    ck = torch.load(init_path, map_location=device, weights_only=False)
    res = model.load_state_dict(ck['model'], strict=False)
    print(f'built extra_layers={extra_layers} from {os.path.basename(init_path)} '
          f'base_step={ck.get("step")} missing={len(res.missing_keys)} '
          f'unexpected={len(res.unexpected_keys)}', flush=True)
    return model, ck


def set_trainable(model, mode):
    base_layers = model.cfg.layers
    n = 0
    for name, p in model.named_parameters():
        if mode == 'joint':
            p.requires_grad_(True)
        elif mode == 'sidecar':
            p.requires_grad_(name.startswith(tuple(
                f'blocks.{i}.' for i in range(base_layers,
                                              base_layers + model.cfg.extra_layers))))
        else:
            raise ValueError(mode)
        n += int(p.requires_grad)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'mode={mode} trainable tensors={n} params={total/1e6:.2f}M '
          f'of {sum(p.numel() for p in model.parameters())/1e6:.2f}M', flush=True)
    return total


def load_examples(path, cot_only=True, limit=0, second_path=None, second_n=0):
    rows = [json.loads(l) for l in open(path)]
    if cot_only:
        rows = [r for r in rows if '=' in r['response']]
    random.Random(0).shuffle(rows)
    ex = [(r['prompt'], r['response']) for r in rows]
    if second_path and second_n:
        rows2 = [json.loads(l) for l in open(second_path)]
        random.Random(1).shuffle(rows2)
        ex = ex + [(r['prompt'], r['response']) for r in rows2[:second_n]]
        random.Random(2).shuffle(ex)
    return ex[:limit] if limit else ex


def train_examples(model, tok, examples, opt, cfg, device, epochs=1, tag=''):
    model.train()
    for epoch in range(epochs):
        for i, (prompt, response) in enumerate(examples):
            p, r = tokenize_example(tok, prompt, response)
            ids = p + r
            if len(ids) < 4 or len(ids) > 512:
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
            if i % 200 == 0:
                print(f'{tag} epoch {epoch} step {i}/{len(examples)} loss {float(loss):.4f}', flush=True)


def train_distill(student, teacher, tok, examples, opt, cfg, device,
                  epochs=1, alpha=0.5, temp=2.0):
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student.train()
    for epoch in range(epochs):
        for i, (prompt, response) in enumerate(examples):
            p, r = tokenize_example(tok, prompt, response)
            ids = p + r
            if len(ids) < 4 or len(ids) > 512:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            with torch.autocast(device, dtype=torch.float16, enabled=(device == 'cuda')):
                s_out = student(x)
                s_logits = s_out[0] if isinstance(s_out, tuple) else s_out
                with torch.no_grad():
                    t_out = teacher(x)
                    t_logits = t_out[0] if isinstance(t_out, tuple) else t_out
                start = max(0, len(p) - 1)
                ce = F.cross_entropy(s_logits[:, start:].reshape(-1, cfg.vocab),
                                     y[:, start:].reshape(-1))
                sl = s_logits[:, start:].float() / temp
                tl = t_logits[:, start:].float() / temp
                kl = F.kl_div(F.log_softmax(sl, -1), F.softmax(tl, -1),
                              reduction='batchmean') * temp * temp
                loss = ce + alpha * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            if i % 200 == 0:
                print(f'distill epoch {epoch} step {i}/{len(examples)} '
                      f'loss {float(loss):.4f} ce {float(ce):.4f} kl {float(kl):.4f}', flush=True)


@torch.no_grad()
def evaluate_cot(model, tok, test, device, steps=48):
    model.eval()
    ok = 0
    by_cat = {}
    for ex in test:
        ids = tok.encode(ex['prompt']).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.autocast(device, dtype=torch.float16, enabled=(device == 'cuda')):
            out = model.generate(x, steps=steps, greedy=True, repetition_penalty=1.1,
                                 no_repeat_ngram=4)
        text = tok.decode(out[0].tolist()[len(ids):])
        good = is_correct(extract_answer(text), ex['answer'])
        ok += good
        c = ex.get('category', 'word')
        tot, hit = by_cat.get(c, (0, 0))
        by_cat[c] = (tot + 1, hit + int(good))
    parts = ' '.join(f'{c}={h}/{t}' for c, (t, h) in sorted(by_cat.items()))
    print(f'per-category: {parts}', flush=True)
    return ok


def load_tests(paths, per_file_n):
    out = []
    for p in paths:
        if p:
            out.extend([json.loads(l) for l in open(p)][:per_file_n])
    return out


def save(model, path, base_step, tag):
    from dataclasses import asdict
    torch.save({'model': model.state_dict(), 'config': asdict(model.cfg),
                'step': tag, 'base_step': base_step}, path)
    print('saved', path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['sidecar', 'joint', 'distill'], required=True)
    ap.add_argument('--init', default=None, help='checkpoint to initialize from')
    ap.add_argument('--extra-layers', type=int, default=3)
    ap.add_argument('--limit', type=int, default=1200)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--test-n', type=int, default=100)
    ap.add_argument('--cot-only', action='store_true',
                    help='keep only responses containing = (old synth.py files)')
    ap.add_argument('--second-file', default=None)
    ap.add_argument('--second-n', type=int, default=0)
    ap.add_argument('--second-test-file', default=None)
    ap.add_argument('--train-file', default='/kaggle/working/sft_train.jsonl')
    ap.add_argument('--test-file', default='/kaggle/working/sft_test.jsonl')
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    from tokenizers import Tokenizer

    device = a.device
    tok = Tokenizer.from_file(find_tokenizer())
    test = load_tests([a.test_file, a.second_test_file], a.test_n)
    examples = load_examples(a.train_file, cot_only=a.cot_only, limit=a.limit,
                              second_path=a.second_file, second_n=a.second_n)
    print(f'phase={a.phase} examples={len(examples)} test={len(test)} device={device}', flush=True)

    if a.phase == 'sidecar':
        init = a.init or find_checkpoint()
        ck0 = torch.load(init, map_location='cpu', weights_only=False)
        model, _ = build_model(ck0['config'], a.extra_layers, device, init)
        set_trainable(model, 'sidecar')
        lr = a.lr or 1e-4
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=lr, weight_decay=0.01)
        train_examples(model, tok, examples, opt, model.cfg, device,
                       epochs=a.epochs, tag='sidecar')
        ok = evaluate_cot(model, tok, test, device)
        print(f'RESULT phase=sidecar cot={ok}/{len(test)}', flush=True)
        save(model, a.out or '/kaggle/working/sidecar.pt', ck0.get('step'), 'sidecar')

    elif a.phase == 'joint':
        init = a.init or find_checkpoint('*sidecar*.pt')
        ck0 = torch.load(init, map_location='cpu', weights_only=False)
        model, _ = build_model(ck0['config'], ck0['config'].get('extra_layers', a.extra_layers),
                               device, init)
        set_trainable(model, 'joint')
        lr = a.lr or 3e-5
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        train_examples(model, tok, examples, opt, model.cfg, device,
                       epochs=a.epochs, tag='joint')
        ok = evaluate_cot(model, tok, test, device)
        print(f'RESULT phase=joint cot={ok}/{len(test)}', flush=True)
        save(model, a.out or '/kaggle/working/joint.pt', ck0.get('step'), 'joint')

    elif a.phase == 'distill':
        init = a.init or find_checkpoint('*joint*.pt')
        ck0 = torch.load(init, map_location='cpu', weights_only=False)
        extra = ck0['config'].get('extra_layers', a.extra_layers)
        teacher, _ = build_model(ck0['config'], extra, device, init)
        teacher.eval()
        student, _ = build_model(ck0['config'], 0, device, init)
        set_trainable(student, 'joint')
        lr = a.lr or 5e-5
        opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
        train_distill(student, teacher, tok, examples, opt, student.cfg, device,
                      epochs=a.epochs)
        ok = evaluate_cot(student, tok, test, device)
        print(f'RESULT phase=distill cot={ok}/{len(test)}', flush=True)
        save(student, a.out or '/kaggle/working/distilled.pt', ck0.get('step'), 'distilled')


if __name__ == '__main__':
    main()
