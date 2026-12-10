"""Symbiotic reasoning sidecar v2 (~45M): recurrent shared blocks +
tied state/place/digit embeddings + verifier head, on top of the frozen 110M.

Phases mirror the verbal sidecar:
  sidecar : base frozen; train sidecar blocks + embeddings + verifier.
            Verifier target: 1 if the response's final answer is correct.
  joint   : unfreeze everything at low LR (incorporation).
  distill : plain 110M student <- joint teacher (CE + KL).

The default sidecar config is 3 extra (unused at inference by sidecar_trunk)
+ 3 recurrent blocks x2 loops + state/place/digit embeddings + 256-d verifier
= 44.6M added parameters (total 154.8M < 200M).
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


def build(cfg_dict, extra, recur, init_path, device):
    from lm_model import LMConfig, CausalLM
    cfg2 = dict(cfg_dict)
    cfg2['extra_layers'] = extra
    cfg2['sidecar_recur'] = recur
    cfg2['sidecar_state'] = 32
    cfg2['sidecar_place'] = 16
    cfg2['verifier_dim'] = 256
    model = CausalLM(LMConfig(**cfg2)).to(device)
    ck = torch.load(init_path, map_location=device, weights_only=False)
    res = model.load_state_dict(ck['model'], strict=False)
    print(f'built extra={extra} recur={recur} from {os.path.basename(init_path)} '
          f'step={ck.get("step")} missing={len(res.missing_keys)} '
          f'unexpected={len(res.unexpected_keys)}', flush=True)
    return model, ck


def set_trainable(model, mode):
    prefixes = ('sidecar_blocks.', 'state_emb.', 'place_emb.', 'digit_emb.', 'verifier.')
    n = 0
    for name, p in model.named_parameters():
        if mode == 'joint':
            p.requires_grad_(True)
        else:
            p.requires_grad_(name.startswith(prefixes))
        n += int(p.requires_grad)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'mode={mode} trainable tensors={n} params={total/1e6:.2f}M '
          f'of {sum(p.numel() for p in model.parameters())/1e6:.2f}M', flush=True)
    return total


def load_rows(paths):
    rows = []
    for p in paths:
        if p:
            rows += [json.loads(l) for l in open(p)]
    return rows


def train_sidecar(model, tok, rows, opt, cfg, device, loops=2, epochs=1, ver_w=0.5, tag='sidecar'):
    model.train()
    for epoch in range(epochs):
        for i, ex in enumerate(rows):
            prompt, response = ex['prompt'], ex['response']
            gold = ex.get('answer', extract_answer(response))
            p, r = tokenize_example(tok, prompt, response)
            ids = p + r
            if len(ids) < 4 or len(ids) > 640:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            target = torch.tensor([1.0 if is_correct(extract_answer(response), gold) else 0.0],
                                  device=device)
            with torch.autocast(device, dtype=torch.float16, enabled=(device == 'cuda')):
                logits = model.sidecar_logits(x, loops=loops)
                start = max(0, len(p) - 1)
                ce = F.cross_entropy(logits[:, start:].reshape(-1, cfg.vocab), y[:, start:].reshape(-1))
                if model.verifier is not None:
                    vlogits = model.verifier(model.sidecar_trunk(model.emb(x), x, loops=loops)[:, -1]).squeeze(-1)
                    vloss = F.binary_cross_entropy_with_logits(vlogits, target)
                else:
                    vloss = torch.zeros((), device=device)
                loss = ce + ver_w * vloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [q for q in model.parameters() if q.requires_grad], 1.0)
            opt.step()
            if i % 200 == 0:
                print(f'{tag} epoch {epoch} step {i}/{len(rows)} loss {float(loss):.4f} ce {float(ce):.4f}', flush=True)


@torch.no_grad()
def evaluate(model, tok, test, device, steps=48):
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


def save(model, path, base_step, tag):
    from dataclasses import asdict
    torch.save({'model': model.state_dict(), 'config': asdict(model.cfg),
                'step': tag, 'base_step': base_step}, path)
    print('saved', path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['sidecar', 'joint', 'distill'], required=True)
    ap.add_argument('--init', default=None)
    ap.add_argument('--extra-layers', type=int, default=3)
    ap.add_argument('--recur', type=int, default=2)
    ap.add_argument('--train-file', default='/kaggle/working/dense_train.jsonl')
    ap.add_argument('--second-file', default=None)
    ap.add_argument('--second-n', type=int, default=0)
    ap.add_argument('--test-file', default='/kaggle/working/dense_test.jsonl')
    ap.add_argument('--second-test-file', default=None)
    ap.add_argument('--limit', type=int, default=2000)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--test-n', type=int, default=100)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    from tokenizers import Tokenizer

    device = a.device
    tok = Tokenizer.from_file(find_tokenizer())
    rows = load_rows([a.train_file])
    random.Random(0).shuffle(rows)
    rows = rows[:a.limit]
    if a.second_file and a.second_n:
        rows2 = load_rows([a.second_file])
        random.Random(1).shuffle(rows2)
        rows = rows + rows2[:a.second_n]
        random.Random(2).shuffle(rows)
    test = load_rows([a.test_file, a.second_test_file])
    # cap each file's contribution at test-n
    per = {}
    capped = []
    for ex in test:
        src = 'dense' if ex.get('category', 'word') not in ('arith_add', 'arith_sub', 'arith_mul', 'arith_div', 'arith_word') else 'arith'
        per[src] = per.get(src, 0) + 1
        if per[src] <= a.test_n:
            capped.append(ex)
    test = capped[: 2 * a.test_n]
    print(f'phase={a.phase} rows={len(rows)} test={len(test)} device={device}', flush=True)

    if a.phase == 'sidecar':
        init = a.init or find_checkpoint()
        ck0 = torch.load(init, map_location='cpu', weights_only=False)
        model, _ = build(ck0['config'], a.extra_layers, a.recur, init, device)
        set_trainable(model, 'sidecar')
        lr = a.lr or 1e-4
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=lr, weight_decay=0.01)
        train_sidecar(model, tok, rows, opt, model.cfg, device, loops=a.recur,
                      epochs=a.epochs, tag='sidecar')
        ok = evaluate(model, tok, test, device)
        print(f'RESULT phase=sidecar cot={ok}/{len(test)}', flush=True)
        save(model, a.out or '/kaggle/working/sidecar_v2.pt', ck0.get('step'), 'sidecar_v2')

    elif a.phase == 'joint':
        init = a.init or find_checkpoint('*sidecar_v2*.pt')
        ck0 = torch.load(init, map_location='cpu', weights_only=False)
        model, _ = build(ck0['config'], ck0['config'].get('extra_layers', a.extra_layers),
                         ck0['config'].get('sidecar_recur', a.recur), init, device)
        set_trainable(model, 'joint')
        lr = a.lr or 3e-5
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        train_sidecar(model, tok, rows, opt, model.cfg, device,
                      loops=ck0['config'].get('sidecar_recur', a.recur),
                      epochs=a.epochs, tag='joint')
        ok = evaluate(model, tok, test, device)
        print(f'RESULT phase=joint cot={ok}/{len(test)}', flush=True)
        save(model, a.out or '/kaggle/working/joint_v2.pt', ck0.get('step'), 'joint_v2')

    elif a.phase == 'distill':
        init = a.init or find_checkpoint('*joint_v2*.pt')
        ck0 = torch.load(init, map_location='cpu', weights_only=False)
        extra = ck0['config'].get('extra_layers', a.extra_layers)
        recur = ck0['config'].get('sidecar_recur', a.recur)
        teacher, _ = build(ck0['config'], extra, recur, init, device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        student, _ = build(ck0['config'], 0, 0, init, device)
        set_trainable(student, 'joint')
        lr = a.lr or 5e-5
        opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
        # CE + KL distillation on responses (teacher = sidecar joint model)
        student.train()
        for epoch in range(a.epochs):
            for i, ex in enumerate(rows):
                p, r = tokenize_example(tok, ex['prompt'], ex['response'])
                ids = p + r
                if len(ids) < 4 or len(ids) > 640:
                    continue
                x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
                with torch.autocast(device, dtype=torch.float16, enabled=(device == 'cuda')):
                    s_logits = student.sidecar_logits(x, loops=1)
                    start = max(0, len(p) - 1)
                    ce = F.cross_entropy(s_logits[:, start:].reshape(-1, student.cfg.vocab),
                                         y[:, start:].reshape(-1))
                    with torch.no_grad():
                        t_logits = teacher.sidecar_logits(x, loops=recur)
                    temp = 2.0
                    kl = F.kl_div(F.log_softmax(s_logits[:, start:].float() / temp, -1),
                                  F.softmax(t_logits[:, start:].float() / temp, -1),
                                  reduction='batchmean') * temp * temp
                    loss = ce + 0.5 * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                if i % 200 == 0:
                    print(f'distill epoch {epoch} step {i}/{len(rows)} loss {float(loss):.4f}', flush=True)
        ok = evaluate(student, tok, test, device)
        print(f'RESULT phase=distill cot={ok}/{len(test)}', flush=True)
        save(student, a.out or '/kaggle/working/distilled_v2.pt', ck0.get('step'), 'distilled_v2')


if __name__ == '__main__':
    main()
