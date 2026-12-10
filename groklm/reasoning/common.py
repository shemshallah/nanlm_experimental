"""Shared helpers for the reasoning follow-ups (self-consistency, verifier, STaR, RL)."""
import re
import math
from collections import Counter


def extract_digits(text):
    """Digits from the model's aligned output onward (after '->'), else all digits."""
    if '->' in text:
        text = text.split('->', 1)[1]
    return ''.join(ch for ch in text if ch.isdigit())


def digit_accuracy(text, gold):
    """Prefix digit accuracy: positions before the first wrong digit count."""
    g = ''.join(ch for ch in str(gold) if ch.isdigit())
    if not g:
        return 0.0
    t = extract_digits(text)
    n = 0
    for i in range(min(len(g), len(t))):
        if t[i] == g[i]:
            n += 1
        else:
            break
    return n / len(g)


def extract_answer(text):
    """Pull the final answer out of a generated trace."""
    m = re.search(r'the answer is\s+(-?\d[\d,]*(?:\.\d+)?(?:/\d+)?)', text, re.I)
    if m:
        return m.group(1)
    m = re.search(r'the answer is\s+(yes|no|[a-z][a-z\']*)', text, re.I)
    if m:
        return m.group(1)
    m = re.findall(r'answer:\s*(-?\d[\d,]*(?:\.\d+)?(?:/\d+)?)', text, re.I)
    if m:
        return m[-1].strip().rstrip('.')
    nums = re.findall(r'-?\d+(?:\.\d+)?(?:/\d+)?', text)
    if nums:
        return nums[-1]
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ''


def normalize_answer(a):
    a = str(a).strip().lower().rstrip('.')
    a = a.replace(',', '')
    if '/' in a:
        try:
            from fractions import Fraction
            fr = Fraction(a)
            return str(fr.numerator) if fr.denominator == 1 else f'{fr.numerator}/{fr.denominator}'
        except Exception:
            pass
    try:
        f = float(a)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return re.sub(r'[^a-z0-9 ]', '', a).strip()


def is_correct(pred, gold):
    p, g = normalize_answer(pred), normalize_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    # non-numeric gold (a name/phrase): accept it inside a longer answer
    try:
        float(g)
        return False
    except ValueError:
        return g in p


def majority(votes):
    votes = [normalize_answer(v) for v in votes if v]
    if not votes:
        return ''
    return Counter(votes).most_common(1)[0][0]


def entropy(votes):
    votes = [normalize_answer(v) for v in votes if v]
    if not votes:
        return 0.0
    c = Counter(votes)
    n = len(votes)
    return -sum((v / n) * math.log(v / n) for v in c.values())


def tokenize_example(tok, prompt, response):
    p = tok.encode(prompt).ids
    r = tok.encode(response).ids
    return p, r


def sample_traces(model, tok, prompt, k=8, temp=0.8, steps=48, top_p=0.95,
                  device='cuda'):
    import torch
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids] * k, dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(x, steps=steps, temperature=temp, top_p=top_p,
                             greedy=False, repetition_penalty=1.1, no_repeat_ngram=4)
    return [tok.decode(o.tolist()[len(ids):]) for o in out]


def logprob_of(model, tok, prompt, response, device='cuda'):
    """Sum log-prob of `response` given `prompt` (for RL objectives)."""
    import torch
    import torch.nn.functional as F
    p, r = tokenize_example(tok, prompt, response)
    ids = p + r
    if len(ids) < 2:
        return None
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(x)
        logits = logits[0] if isinstance(logits, tuple) else logits
        lp = F.log_softmax(logits.float(), -1)
        tok_lp = lp.gather(-1, y[..., None]).squeeze(-1)
    return tok_lp[:, len(p) - 1:].sum(-1)[0]


def group_advantage(rewards):
    """GRPO-style advantage: reward minus group mean, divided by group std."""
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var) + 1e-8
    return [(r - mean) / std for r in rewards]
