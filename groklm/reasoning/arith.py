"""Digit-grounded multi-digit arithmetic corpus.

Every trace writes the answer least-significant digit first (with explicit
carries), which is the format small transformers can actually learn: each output
digit depends on a bounded window of the aligned operand digits.

Formats (after `->` the aligned, space-separated digits are listed):

    Question: What is 48 * 127?
    Answer: 48*127 -> 6 9 0 6. The answer is 6096.

    Question: What is 12345 + 6789?
    Answer: 12345+6789 -> 4 3 1 9 1. The answer is 19134.

Subtraction includes borrows; division is exact integer division with a
long-division trace. Multiplication is broken into single-digit partials.
"""
import argparse
import json
import os
import random


def digits_of(n):
    return [int(c) for c in str(abs(n))]


def spaced(ds):
    return ' '.join(str(d) for d in ds)


def finish(q, trace, ans_digits_lsd, ans_value):
    resp = f' {trace} -> {spaced(ans_digits_lsd)}. The answer is {ans_value}.'
    return {'prompt': 'Question: ' + q + '\nAnswer:', 'response': resp,
            'answer': str(ans_value)}


def make_add(rng):
    a = rng.randint(2, 99999)
    b = rng.randint(2, 99999)
    da, db = digits_of(a), digits_of(b)
    da = da[::-1]
    db = db[::-1]
    n = max(len(da), len(db))
    da += [0] * (n - len(da))
    db += [0] * (n - len(db))
    da += [0]
    db += [0]
    carry, out = 0, []
    steps = []
    for i in range(n + 1):
        s = da[i] + db[i] + carry
        out.append(s % 10)
        steps.append(f'{da[i]}+{db[i]}+c{carry}={s}')
        carry = s // 10
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    trace = f'{a}+{b} [' + ','.join(steps) + ']'
    return finish(f'What is {a} + {b}?', trace, out[::-1], a + b)


def make_sub(rng):
    a = rng.randint(3, 99999)
    b = rng.randint(2, a - 1)
    da = digits_of(a)[::-1]
    db = digits_of(b)[::-1]
    n = max(len(da), len(db))
    da += [0] * (n - len(da))
    db += [0] * (n - len(db))
    borrow, out, steps = 0, [], []
    for i in range(n):
        t = da[i] - borrow
        bor = 0
        if t < db[i]:
            t += 10
            bor = 1
        d = t - db[i]
        out.append(d)
        steps.append(f'{da[i]} min {db[i]} bor{borrow} = {d}')
        borrow = bor
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    trace = f'{a}-{b} [' + ','.join(steps) + ']'
    return finish(f'What is {a} - {b}?', trace, out[::-1], a - b)


def make_mul(rng):
    a = rng.randint(12, 9999)
    b = rng.randint(3, 999)
    db = digits_of(b)
    parts = []
    total = 0
    place = 1
    for d in reversed(db):
        part = a * d * place
        parts.append(part)
        total += part
        place *= 10
    body = '+'.join(str(p) for p in parts)
    trace = f'{a}*{b} [' + ' + '.join(str(p) for p in parts) + f'] = {total}'
    return finish(f'What is {a} * {b}?', trace, digits_of(total), total)


def make_div(rng):
    b = rng.randint(3, 99)
    q = rng.randint(11, 999)
    a = b * q
    da = digits_of(a)
    steps = []
    cur = 0
    quo = []
    for i, d in enumerate(da):
        cur = cur * 10 + d
        digit = min(cur // b, 9)
        rem = cur - digit * b
        if i > 0 or digit:
            steps.append(f'take {cur}, {cur} divided by {b} is {digit} remainder {rem}')
            quo.append(digit)
        cur = rem
    if not quo:
        quo = [0]
    while len(quo) > 1 and quo[0] == 0:
        quo = quo[1:]
    trace = '; '.join(steps)
    return finish(f'What is {a} / {b}?', trace, quo, q)


def make_word(rng):
    name = rng.choice(['Tom', 'Mia', 'Sam', 'Ada', 'Leo', 'Nina', 'Omar', 'Zoe'])
    item = rng.choice(['stickers', 'marbles', 'coins', 'books', 'cards'])
    kind = rng.choice(['mul', 'add', 'sub'])
    if kind == 'mul':
        a, b = rng.randint(12, 99), rng.randint(3, 9)
        q = f'{name} has {a} boxes with {b} {item} in each. How many {item} in total?'
        trace = f'{a}*{b}={a * b}'
        return finish(q, trace, digits_of(a * b), a * b)
    if kind == 'add':
        a2, b2 = rng.randint(101, 9999), rng.randint(101, 9999)
        q = f'{name} collects {a2} stamps and then buys {b2} more. How many stamps does {name} have?'
        return make_add_with(rng, a2, b2, q)
    a = rng.randint(1001, 9999)
    b = rng.randint(12, a - 1)
    q = f'{name} had {a} {item} and gave away {b}. How many {item} remain?'
    return make_sub_with(rng, a, b, q)


def make_add_with(rng, a, b, q):
    da, db = digits_of(a)[::-1], digits_of(b)[::-1]
    n = max(len(da), len(db)) + 1
    da += [0] * (n - len(da)); db += [0] * (n - len(db))
    carry, out, steps = 0, [], []
    for i in range(n):
        s = da[i] + db[i] + carry
        out.append(s % 10)
        steps.append(f'{da[i]}+{db[i]}+c{carry}={s}')
        carry = s // 10
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    trace = f'{a}+{b} [' + ','.join(steps) + ']'
    return finish(q, trace, out[::-1], a + b)


def make_sub_with(rng, a, b, q):
    da, db = digits_of(a)[::-1], digits_of(b)[::-1]
    n = max(len(da), len(db))
    da += [0] * (n - len(da)); db += [0] * (n - len(db))
    borrow, out, steps = 0, [], []
    for i in range(n):
        t = da[i] - borrow
        bor = 0
        if t < db[i]:
            t += 10; bor = 1
        d = t - db[i]
        out.append(d)
        steps.append(f'{da[i]} min {db[i]} bor{borrow} = {d}')
        borrow = bor
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    trace = f'{a}-{b} [' + ','.join(steps) + ']'
    return finish(q, trace, out[::-1], a - b)


GENS = {'add': make_add, 'sub': make_sub, 'mul': make_mul, 'div': make_div, 'word': make_word}
WEIGHTS = {'add': 30, 'sub': 25, 'mul': 25, 'div': 10, 'word': 10}


def make(n_train, n_test, seed=0):
    rng_test = random.Random(seed + 777)
    test, seen = [], set()
    cats = list(GENS)
    while len(test) < n_test:
        cat = rng_test.choices(cats, weights=[WEIGHTS[c] for c in cats])[0]
        ex = GENS[cat](rng_test)
        ex['category'] = f'arith_{cat}'
        if ex['prompt'] in seen:
            continue
        seen.add(ex['prompt'])
        test.append(ex)
    rng = random.Random(seed)
    train = []
    tries = 0
    while len(train) < n_train and tries < n_train * 20:
        tries += 1
        cat = rng.choices(cats, weights=[WEIGHTS[c] for c in cats])[0]
        ex = GENS[cat](rng)
        ex['category'] = f'arith_{cat}'
        if ex['prompt'] in seen:
            continue
        seen.add(ex['prompt'])
        train.append(ex)
    return train, test


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='/kaggle/working')
    ap.add_argument('--train-n', type=int, default=20000)
    ap.add_argument('--test-n', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    train, test = make(a.train_n, a.test_n, a.seed)
    with open(os.path.join(a.out_dir, 'arith_train.jsonl'), 'w') as f:
        for e in train:
            f.write(json.dumps(e) + '\n')
    with open(os.path.join(a.out_dir, 'arith_test.jsonl'), 'w') as f:
        for e in test:
            f.write(json.dumps({'prompt': e['prompt'], 'answer': e['answer'],
                                'category': e['category']}) + '\n')
    from collections import Counter
    print('train', len(train), Counter(e['category'] for e in train), flush=True)
    print('test', len(test), Counter(e['category'] for e in test), flush=True)
    for e in train[:5]:
        print(e['prompt'].splitlines()[0], '|', e['response'][:140], flush=True)
