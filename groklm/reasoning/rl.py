"""Experiment 9: verifiable-reward RL (GRPO-lite) on the reasoning tasks.

Reward is exact-match against the known answer (calculator-verified for
arithmetic, executed for Python). Each question gets G rollouts; the group
advantage is (r - mean) / std; the policy gradient uses the response log-prob
with a KL penalty to the initial policy.

Usage on Kaggle:
    python rl.py --steps 300 --group 8 --questions 200
"""
import argparse
import copy
import glob
import json
import math
import os
import re
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (extract_answer, is_correct, group_advantage,
                    tokenize_example)


def find_checkpoint():
    emas = glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True) or \
           glob.glob('/kaggle/input/**/*step*.pt', recursive=True)
    return sorted(emas, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]


def find_tokenizer():
    for p in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True):
        return p
    raise SystemExit('no tokenizer')


def rollout(model, tok, prompt, g, device, steps=40, temp=0.9):
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids] * g, dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(x, steps=steps, temperature=temp, top_p=0.95,
                             greedy=False, repetition_penalty=1.1, no_repeat_ngram=4)
    return [out[i].tolist()[len(ids):] for i in range(g)]


def seq_logprob(model, tok, prompt, response_ids, device):
    p = tok.encode(prompt).ids
    ids = p + response_ids
    if len(ids) < 2:
        return torch.zeros((), device=device)
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    lp = F.log_softmax(logits.float(), -1).gather(-1, y[..., None]).squeeze(-1)
    return lp[:, len(p) - 1:].sum(-1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--group', type=int, default=8)
    ap.add_argument('--questions', type=int, default=200)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--kl', type=float, default=0.02)
    ap.add_argument('--rollout-steps', type=int, default=40)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    from lm_model import LMConfig, CausalLM

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(find_checkpoint(), map_location=device, weights_only=False)
    cfg = LMConfig(**ck['config'])
    model = CausalLM(cfg).to(device)
    model.load_state_dict(ck['model'])
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = Tokenizer.from_file(find_tokenizer())
    train = [json.loads(l) for l in open('/kaggle/working/sft_train.jsonl')]
    pool = []
    for ex in train:
        m = re.search(r'answer is ([\d.]+)', ex['response'])
        if m:
            pool.append({'prompt': ex['prompt'], 'answer': m.group(1)})
    pool = pool[: a.questions]
    print('RL pool', len(pool), 'device', device, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)

    for step in range(a.steps):
        ex = pool[step % len(pool)]
        model.train()
        resp = rollout(model, tok, ex['prompt'], a.group, device,
                       steps=a.rollout_steps)
        rewards = []
        for r in resp:
            text = tok.decode(r)
            rewards.append(1.0 if is_correct(extract_answer(text), ex['answer']) else 0.0)
        adv = group_advantage(rewards)
        if max(rewards) == min(rewards):
            if step % 10 == 0:
                print(f'step {step} reward {sum(rewards)/len(rewards):.2f} (no variance, skipped)', flush=True)
            continue
        loss = torch.zeros((), device=device)
        for r, ad in zip(resp, adv):
            if ad == 0:
                continue
            lp = seq_logprob(model, tok, ex['prompt'], r, device)
            with torch.no_grad():
                lp_ref = seq_logprob(ref, tok, ex['prompt'], r, device)
            loss = loss - ad * lp + a.kl * (lp - lp_ref) ** 2
        loss = loss / max(sum(1 for x in adv if x != 0), 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            print(f'step {step} reward {sum(rewards)/len(rewards):.2f} '
                  f'max {max(rewards):.0f} loss {float(loss):.4f}', flush=True)
        if step % 50 == 49:
            torch.save({'model': model.state_dict(), 'config': ck['config'],
                        'step': 'rl', 'base_step': ck.get('step')},
                       '/kaggle/working/rl.pt')
            print('saved rl.pt', flush=True)


if __name__ == '__main__':
    main()
