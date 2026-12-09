"""Experiment 4: self-consistency (and optional verifier reranking) at inference.

Usage on Kaggle:
    python decode.py --k 16 --mode vote
    python decode.py --k 16 --mode verifier --verifier /kaggle/working/verifier.pt
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (extract_answer, majority, entropy, is_correct,
                    sample_traces)


def find_checkpoint():
    emas = glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True) or \
           glob.glob('/kaggle/input/**/*step*.pt', recursive=True)
    return sorted(emas, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]


def find_tokenizer():
    for p in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True):
        return p
    raise SystemExit('no tokenizer')


def load_model(ckpt, device):
    import torch
    from lm_model import LMConfig, CausalLM
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = LMConfig(**ck['config'])
    model = CausalLM(cfg).to(device).eval()
    model.load_state_dict(ck['model'])
    return model, cfg, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--temp', type=float, default=0.8)
    ap.add_argument('--mode', choices=['vote', 'verifier'], default='vote')
    ap.add_argument('--verifier', default=None)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--ckpt', default=None)
    a = ap.parse_args()
    import torch
    from tokenizers import Tokenizer

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, cfg, ck = load_model(a.ckpt or find_checkpoint(), device)
    tok = Tokenizer.from_file(find_tokenizer())
    print('checkpoint step', ck.get('step'), 'device', device, flush=True)

    test = [json.loads(l) for l in open('/kaggle/working/sft_test.jsonl')][:a.n]
    verifier = None
    if a.mode == 'verifier' and a.verifier:
        from verifier import load_verifier
        verifier = load_verifier(a.verifier, device)

    p1 = p_vote = p_oracle = p_ver = 0
    ent = []
    for i, ex in enumerate(test):
        traces = sample_traces(model, tok, ex['prompt'], k=a.k, temp=a.temp,
                               steps=48, device=device)
        answers = [extract_answer(t) for t in traces]
        p1 += is_correct(answers[0], ex['answer'])
        p_vote += is_correct(majority(answers), ex['answer'])
        p_oracle += any(is_correct(x, ex['answer']) for x in answers)
        e = entropy(answers)
        ent.append(e)
        if verifier is not None:
            scores = verifier.score(model, tok, ex['prompt'], traces, device)
            pick = max(range(len(traces)), key=lambda j: scores[j])
            p_ver += is_correct(answers[pick], ex['answer'])
        if i % 20 == 0:
            print(f'{i}/{len(test)} pass@1 {p1/(i+1):.3f} '
                  f'vote {p_vote/(i+1):.3f} oracle {p_oracle/(i+1):.3f} '
                  f'entropy {sum(ent)/len(ent):.2f}', flush=True)
    n = len(test)
    print(f'RESULT k={a.k} temp={a.temp} mode={a.mode} '
          f'pass@1={p1/n:.3f} vote={p_vote/n:.3f} oracle={p_oracle/n:.3f} '
          f'verifier={p_ver/n:.3f} entropy={sum(ent)/len(ent):.3f}', flush=True)


if __name__ == '__main__':
    main()
