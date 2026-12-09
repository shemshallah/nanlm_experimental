"""Benchmark the general tool loop against direct generation on the 110M model."""
import os
import sys
import glob
import re

import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
from lm_model import LMConfig, CausalLM
from loop import ReasoningLoop, Retriever

PASSAGES = [
    'France is a country in Europe. Its capital is Paris.',
    'Hamlet is a tragedy written by William Shakespeare.',
    'Water boils at 100 degrees Celsius at sea level.',
    'The Eiffel Tower is in Paris.',
    'Python is a programming language.',
]

QUESTIONS = [
    ('What is 47 * 89?', '4183'),
    ('What is 123 + 456?', '579'),
    ('What is (17 + 25) * 3?', '126'),
    ('What is 1000 / 8?', '125'),
    ('What is 2 ** 10?', '1024'),
    ('What is 99 * 99?', '9801'),
    ('python: print(len([1, 2, 3, 4]))', '4'),
    ('python: print(sum(range(10)))', '45'),
    ('python: print(2 ** 16)', '65536'),
    ('What is the capital of France?', 'paris'),
    ('Who wrote Hamlet?', 'shakespeare'),
    ('What is the boiling point of water in Celsius?', '100'),
]


def find_checkpoint():
    emas = glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True) or \
           glob.glob(os.path.join(CODE, '**', '*ema_step*.pt'), recursive=True)
    if not emas:
        emas = glob.glob('/kaggle/input/**/*step*.pt', recursive=True)
    return sorted(emas, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]


def main():
    ck = torch.load(find_checkpoint(), map_location='cpu', weights_only=False)
    cfg = LMConfig(**ck['config'])
    model = CausalLM(cfg).eval()
    model.load_state_dict(ck['model'])
    tok = None
    for cand in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True) + \
                glob.glob(os.path.join(CODE, 'tokenizer.json')):
        tok = cand
        break
    tok = Tokenizer.from_file(tok)
    print('checkpoint step', ck.get('step'), 'val', ck.get('val_loss'), flush=True)

    def gen(prompt, steps=24):
        ids = tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            out = model.generate(x, steps=steps, greedy=True,
                                 repetition_penalty=1.2, no_repeat_ngram=4)
        return tok.decode(out[0].tolist()[len(ids):])

    loop = ReasoningLoop(Retriever(PASSAGES), gen)
    direct_ok = loop_tool_ok = loop_text_ok = 0
    for q, exp in QUESTIONS:
        direct = gen(q)
        text, obs = loop.run(q)
        d_ok = exp.lower() in direct.lower()
        t_ok = obs is not None and exp.lower() in str(obs).lower()
        a_ok = exp.lower() in text.lower()
        direct_ok += d_ok
        loop_tool_ok += t_ok
        loop_text_ok += a_ok
        tool = loop.route(q)[0]
        print(f'Q: {q}', flush=True)
        print(f'  direct [{d_ok}] {direct[:120].replace(chr(10), " | ")}', flush=True)
        print(f'  tool={tool} obs [{t_ok}] {str(obs)[:120]} | explain [{a_ok}] {text[:120].replace(chr(10), " | ")}', flush=True)

    n = len(QUESTIONS)
    print(f'SUMMARY direct={direct_ok}/{n} tool={loop_tool_ok}/{n} explain={loop_text_ok}/{n}', flush=True)


if __name__ == '__main__':
    main()
