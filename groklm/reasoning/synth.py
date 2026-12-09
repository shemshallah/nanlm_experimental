"""Synthetic data for tool-integration and chain-of-thought SFT."""
import json
import random

NAMES = ['Tom', 'Mia', 'Sam', 'Ada', 'Leo', 'Nina', 'Omar', 'Zoe']
ITEMS = ['apples', 'marbles', 'books', 'coins', 'stickers', 'cookies', 'pencils']
FACTS = [
    ('What is the capital of France?', 'Paris', 'France is a country in Europe. Its capital is Paris.'),
    ('Who wrote Hamlet?', 'Shakespeare', 'Hamlet is a tragedy written by William Shakespeare.'),
    ('What is the boiling point of water in Celsius?', '100', 'Water boils at 100 degrees Celsius at sea level.'),
    ('Where is the Eiffel Tower?', 'Paris', 'The Eiffel Tower is in Paris.'),
]


def arithmetic(rng):
    op = rng.choice(['+', '-', '*'])
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    if op == '-' and a < b:
        a, b = b, a
    if op == '*':
        a, b = rng.randint(2, 12), rng.randint(2, 12)
    val = eval(f'{a}{op}{b}')
    return f'{a} {op} {b}', val


def word_problem(rng):
    a, b = rng.randint(2, 40), rng.randint(2, 40)
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    kind = rng.choice(['add', 'sub', 'mul', 'div'])
    if kind == 'add':
        q = f'{name} has {a} {item} and buys {b} more. How many {item} does {name} have?'
        op, val = '+', a + b
    elif kind == 'sub':
        a, b = max(a, b), min(a, b)
        q = f'{name} has {a} {item} and gives away {b}. How many {item} does {name} have?'
        op, val = '-', a - b
    elif kind == 'mul':
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        q = f'{name} has {a} boxes with {b} {item} in each. How many {item} in total?'
        op, val = '*', a * b
    else:
        b = rng.randint(2, 9)
        a = b * rng.randint(2, 9)
        q = f'{name} has {a} {item} and splits them equally among {b} friends. How many each?'
        op, val = '/', a // b
    return q, f'{a} {op} {b} = {val}. The answer is {val}.', val


def make(n_train=24000, n_test=600, seed=0):
    rng = random.Random(seed)
    train, test = [], []
    for _ in range(n_train):
        kind = rng.random()
        if kind < 0.45:
            q, val = arithmetic(rng)
            obs = str(val)
            train.append(('Question: ' + q + '\nTool result: ' + obs + '\nAnswer:',
                          ' The answer is ' + obs + '.'))
        elif kind < 0.85:
            q, cot, val = word_problem(rng)
            train.append(('Question: ' + q + '\nAnswer:', ' ' + cot))
        else:
            q, ans, ctx = rng.choice(FACTS)
            train.append(('Question: ' + q + '\nContext: ' + ctx + '\nAnswer:',
                          ' The answer is ' + ans + '.'))
    for _ in range(n_test):
        q, cot, val = word_problem(rng)
        test.append({'prompt': 'Question: ' + q + '\nAnswer:', 'answer': str(val)})
    return train, test


if __name__ == '__main__':
    import sys
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 24000
    out = sys.argv[2] if len(sys.argv) > 2 else '/kaggle/working'
    train, test = make(n_train)
    with open(f'{out}/sft_train.jsonl', 'w') as f:
        for p, r in train:
            f.write(json.dumps({'prompt': p, 'response': r}) + '\n')
    with open(f'{out}/sft_test.jsonl', 'w') as f:
        for e in test:
            f.write(json.dumps(e) + '\n')
    print('wrote', len(train), 'train', len(test), 'test', flush=True)
