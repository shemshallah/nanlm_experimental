"""Fine-tune the 110M checkpoint on synthetic tool-integration + CoT data."""
import argparse
import glob
import json
import math
import os
import random
import re
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
from lm_model import LMConfig, CausalLM
from loop import Calculator, PythonTool, Retriever

WORK = '/kaggle/working'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

PASSAGES = [
    'France is a country in Europe. Its capital is Paris.',
    'Hamlet is a tragedy written by William Shakespeare.',
    'Water boils at 100 degrees Celsius at sea level.',
    'The Eiffel Tower is in Paris.',
    'Python is a programming language.',
]
BENCH = [
    ('What is 47 * 89?', '4183'), ('What is 123 + 456?', '579'),
    ('What is (17 + 25) * 3?', '126'), ('What is 1000 / 8?', '125'),
    ('What is 2 ** 10?', '1024'), ('What is 99 * 99?', '9801'),
    ('python: print(len([1, 2, 3, 4]))', '4'),
    ('python: print(sum(range(10)))', '45'),
    ('python: print(2 ** 16)', '65536'),
    ('What is the capital of France?', 'paris'),
    ('Who wrote Hamlet?', 'shakespeare'),
    ('What is the boiling point of water in Celsius?', '100'),
]


def find_ckpt():
    emas = glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True) or \
           glob.glob('/kaggle/input/**/*step*.pt', recursive=True)
    return sorted(emas, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='cap training examples')
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--test-n', type=int, default=300)
    ap.add_argument('--cot-only', action='store_true')
    args = ap.parse_args()
    ck = torch.load(find_ckpt(), map_location=DEV, weights_only=False)
    cfg = LMConfig(**ck['config'])
    model = CausalLM(cfg).to(DEV)
    model.load_state_dict(ck['model'])
    tok = None
    for cand in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True) + \
                glob.glob(os.path.join(CODE, 'tokenizer.json')):
        tok = Tokenizer.from_file(cand)
        break
    print('base step', ck.get('step'), 'val', ck.get('val_loss'), 'device', DEV, flush=True)

    train = [json.loads(l) for l in open(f'{WORK}/sft_train.jsonl')]
    if args.cot_only:
        train = [e for e in train if '=' in e['response']]
        print('cot-only examples', len(train), flush=True)
    if args.limit:
        train = train[:args.limit]
    test = [json.loads(l) for l in open(f'{WORK}/sft_test.jsonl')][:args.test_n]
    random.Random(0).shuffle(train)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    model.train()
    t0 = 0
    for epoch in range(args.epochs):
      for i, ex in enumerate(train):
          p = tok.encode(ex['prompt']).ids
          r = tok.encode(ex['response']).ids
          ids = p + r
          if len(ids) < 4 or len(ids) > 512:
              continue
          x = torch.tensor([ids[:-1]], device=DEV)
          y = torch.tensor([ids[1:]], device=DEV)
          with torch.autocast(DEV, dtype=torch.float16, enabled=(DEV == 'cuda')):
              out = model(x)
              logits = out[0] if isinstance(out, tuple) else out
              start = max(0, len(p) - 1)
              loss = F.cross_entropy(logits[:, start:].reshape(-1, cfg.vocab),
                                     y[:, start:].reshape(-1))
          opt.zero_grad(set_to_none=True)
          loss.backward()
          torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
          opt.step()
          if i % 500 == 0:
              print(f'epoch {epoch} step {i}/{len(train)} loss {float(loss):.4f}', flush=True)

    model.eval()
    torch.save({'model': model.state_dict(), 'config': ck['config'],
                'step': 'sft', 'base_step': ck.get('step')},
               f'{WORK}/sft.pt')
    print('saved sft.pt', flush=True)

    def gen(prompt, steps=24):
        ids = tok.encode(prompt).ids
        x = torch.tensor([ids], device=DEV)
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16, enabled=(DEV == 'cuda')):
            out = model.generate(x, steps=steps, greedy=True,
                                 repetition_penalty=1.2, no_repeat_ngram=4)
        return tok.decode(out[0].tolist()[len(ids):])

    calc, py, ret = Calculator(), PythonTool(), Retriever(PASSAGES)
    tools = {'calc': calc, 'python': py, 'search': ret}
    from loop import ReasoningLoop
    loop = ReasoningLoop(ret, None)
    tool_ok = 0
    for q, exp in BENCH:
        tool, arg = loop.route(q)
        obs = tools[tool].run(arg) if tool else ''
        prompt = f'Question: {q}\nTool result: {obs}\nAnswer:'
        text = gen(prompt, 20)
        ok = exp.lower() in text.lower()
        tool_ok += ok
        print(f'TOOL [{ok}] {q} -> {text[:90].replace(chr(10), " | ")}', flush=True)

    cot_ok = 0
    for e in test:
        text = gen(e['prompt'], 48)
        nums = re.findall(r'-?\d+(?:\.\d+)?', text)
        pred = nums[-1] if nums else ''
        ok = pred == e['answer']
        cot_ok += ok
    print(f'SFT_EVAL tool={tool_ok}/{len(BENCH)} cot={cot_ok}/{len(test)}', flush=True)


if __name__ == '__main__':
    main()
