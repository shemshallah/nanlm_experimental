"""Dense pure-reasoning corpus generator.

Every example is computed by the generator, so the trace and the answer are
correct by construction.  Format matches the SFT pipeline:

    Question: ...
    Answer: <short steps>. The answer is <value>.

Categories: multi-step arithmetic (with decomposition traces), one- and
two-step word problems, linear algebra, sequences, number theory (gcd/lcm/
remainder), percent/rate/average, ordering logic and boolean evaluation,
permutations/combinations/probability, and small code-evaluation traces.

Usage:
    python dense.py --out-dir /kaggle/working --train-n 60000 --test-n 2000
"""
import argparse
import json
import math
import os
import random
from fractions import Fraction

NAMES = ['Tom', 'Mia', 'Sam', 'Ada', 'Leo', 'Nina', 'Omar', 'Zoe', 'Eli', 'Ivy',
         'Max', 'Lena', 'Raj', 'Sofia', 'Ken', 'Ana', 'Paul', 'Ruth', 'Yusuf', 'Emma']
ITEMS = ['apples', 'marbles', 'books', 'coins', 'stickers', 'cookies', 'pencils',
         'toys', 'cards', 'pens', 'oranges', 'crayons', 'blocks', 'seashells']
CONTainers = ['boxes', 'bags', 'shelves', 'rows', 'groups']


def fmt(v):
    if isinstance(v, Fraction):
        return str(v.numerator) if v.denominator == 1 else f'{v.numerator}/{v.denominator}'
    return str(v)


def finish(q, steps, ans):
    resp = ' ' + '. '.join(steps) + f'. The answer is {fmt(ans)}.'
    return q, resp, fmt(ans)


def apply_op(a, op, b):
    if op == '+':
        return a + b
    if op == '-':
        return a - b
    if op == '*':
        return a * b
    if op == '/':
        return Fraction(a, b)


def pair(rng, op, level):
    hi = [20, 60, 300][level - 1]
    a, b = rng.randint(2, hi), rng.randint(2, hi)
    if op == '/' :
        b = rng.randint(2, 12)
        a = b * rng.randint(2, 30)
    if op == '-':
        a, b = max(a, b), min(a, b)
    return a, b


def cat_expr(rng, level):
    op1, op2 = rng.choice(['+', '-', '*']), rng.choice(['+', '-', '*', '/'])
    a, b = pair(rng, op1, level)
    v1 = apply_op(a, op1, b)
    if op2 == '/':
        c = rng.randint(2, 9)
        v1 = int(v1)
        ans = Fraction(v1, c)
        steps = [f'{a} {op1} {b} = {fmt(v1)}', f'{fmt(v1)} / {c} = {fmt(ans)}']
        return finish(f'What is ({a} {op1} {b}) / {c}?', steps, ans)
    c = rng.randint(2, 12)
    ans = apply_op(v1, op2, c)
    steps = [f'{a} {op1} {b} = {fmt(v1)}', f'{fmt(v1)} {op2} {c} = {fmt(ans)}']
    return finish(f'What is ({a} {op1} {b}) {op2} {c}?', steps, ans)


def cat_mul(rng, level):
    if level == 1:
        a, b = rng.randint(11, 99), rng.randint(2, 9)
        steps = [f'{a // 10 * 10} * {b} = {a // 10 * 10 * b}',
                 f'{a % 10} * {b} = {a % 10 * b}',
                 f'{a // 10 * 10 * b} + {a % 10 * b} = {a * b}']
    else:
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        tens = b // 10 * 10
        steps = [f'{a} * {tens} = {a * tens}',
                 f'{a} * {b % 10} = {a * (b % 10)}',
                 f'{a * tens} + {a * (b % 10)} = {a * b}']
    return finish(f'What is {a} * {b}?', steps, a * b)


def cat_word1(rng, level):
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    kind = rng.choice(['add', 'sub', 'mul', 'div', 'cost', 'distance', 'pages'])
    if kind == 'add':
        a, b = rng.randint(3, 90), rng.randint(2, 60)
        q = f'{name} has {a} {item} and buys {b} more. How many {item} does {name} have?'
        return finish(q, [f'{a} + {b} = {a + b}'], a + b)
    if kind == 'sub':
        a = rng.randint(10, 120); b = rng.randint(1, a - 1)
        q = f'{name} has {a} {item} and gives away {b}. How many {item} does {name} have left?'
        return finish(q, [f'{a} - {b} = {a - b}'], a - b)
    if kind == 'mul':
        a, b = rng.randint(2, 15), rng.randint(2, 15)
        q = f'{name} has {a} boxes with {b} {item} in each. How many {item} in total?'
        return finish(q, [f'{a} * {b} = {a * b}'], a * b)
    if kind == 'div':
        b = rng.randint(2, 12); ans = rng.randint(2, 15); a = b * ans
        q = f'{name} has {a} {item} shared equally among {b} friends. How many does each friend get?'
        return finish(q, [f'{a} / {b} = {ans}'], ans)
    if kind == 'cost':
        a, p = rng.randint(2, 12), rng.randint(2, 20)
        q = f'One {item[:-1]} costs {p} dollars. How much do {a} cost?'
        return finish(q, [f'{a} * {p} = {a * p}'], a * p)
    if kind == 'distance':
        s, t = rng.randint(3, 80), rng.randint(2, 12)
        q = f'A car travels at {s} miles per hour for {t} hours. How far does it travel?'
        return finish(q, [f'{s} * {t} = {s * t}'], s * t)
    total = rng.randint(50, 400); per = rng.randint(2, 20); read = per * rng.randint(1, 12)
    q = f'A book has {total} pages. {name} reads {per} pages a day. How many pages are left after {read // per} days?'
    return finish(q, [f'Pages read = {per} * {read // per} = {read}',
                      f'{total} - {read} = {total - read}'], total - read)


def cat_word2(rng, level):
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    kind = rng.choice(['buy_give', 'two_costs', 'earn_spend', 'avg_then_total'])
    if kind == 'buy_give':
        a, b, c = rng.randint(10, 80), rng.randint(2, 40), rng.randint(1, 20)
        q = f'{name} has {a} {item}, buys {b} more, then gives away {c}. How many {item} remain?'
        steps = [f'{a} + {b} = {a + b}', f'{a + b} - {c} = {a + b - c}']
        return finish(q, steps, a + b - c)
    if kind == 'two_costs':
        a, p1, b, p2 = (rng.randint(2, 9), rng.randint(2, 15),
                        rng.randint(2, 9), rng.randint(2, 15))
        q = (f'{name} buys {a} notebooks at {p1} dollars each and {b} pens at '
             f'{p2} dollars each. How much is spent in total?')
        steps = [f'{a} * {p1} = {a * p1}', f'{b} * {p2} = {b * p2}',
                 f'{a * p1} + {b * p2} = {a * p1 + b * p2}']
        return finish(q, steps, a * p1 + b * p2)
    if kind == 'earn_spend':
        rate, hours, spend = rng.randint(5, 30), rng.randint(2, 12), rng.randint(5, 60)
        q = f'{name} earns {rate} dollars per hour and works {hours} hours, then spends {spend} dollars. How much money is left?'
        steps = [f'{rate} * {hours} = {rate * hours}', f'{rate * hours} - {spend} = {rate * hours - spend}']
        return finish(q, steps, rate * hours - spend)
    vals = [rng.randint(40, 95) for _ in range(5)]
    vals[3] += (4 - sum(vals[:4]) % 4) % 4
    q = f'What is the average of the first four numbers in {", ".join(map(str, vals))}?'
    first4 = sum(vals[:4]) // 4
    steps = [f'Sum of the first four = {sum(vals[:4])}', f'{sum(vals[:4])} / 4 = {first4}']
    return finish(q, steps, first4)


def cat_algebra(rng, level):
    kind = rng.choice(['add', 'mul', 'two_step', 'div_add'])
    x = rng.randint(2, 40)
    if kind == 'add':
        a = rng.randint(2, 60); b = x + a
        return finish(f'Solve for x: x + {a} = {b}.',
                      [f'x = {b} - {a}', f'x = {x}'], x)
    if kind == 'mul':
        a = rng.randint(2, 15); b = a * x
        return finish(f'Solve for x: {a}x = {b}.',
                      [f'x = {b} / {a}', f'x = {x}'], x)
    if kind == 'two_step':
        a = rng.randint(2, 12); c = rng.randint(2, 30); b = a * x + c
        return finish(f'Solve for x: {a}x + {c} = {b}.',
                      [f'{a}x = {b} - {c} = {b - c}', f'x = {b - c} / {a} = {x}'], x)
    a = rng.randint(2, 12); c = rng.randint(2, 20); b = x // a + c if x % a else x // a + c
    x = a * rng.randint(2, 20); b = x // a + c
    return finish(f'Solve for x: x / {a} + {c} = {b}.',
                  [f'x / {a} = {b} - {c} = {b - c}', f'x = {a} * {b - c} = {x}'], x)


def cat_sequence(rng, level):
    kind = rng.choice(['next', 'nth', 'sum'])
    if kind == 'next':
        a, d = rng.randint(1, 100), rng.randint(1, 20)
        seq = [a + i * d for i in range(4)]
        q = f'What is the next number in the sequence {", ".join(map(str, seq))}, ...?'
        return finish(q, [f'Each term increases by {d}', f'{seq[-1]} + {d} = {seq[-1] + d}'], seq[-1] + d)
    if kind == 'nth':
        a, d, n = rng.randint(1, 60), rng.randint(1, 20), rng.randint(5, 20)
        ans = a + (n - 1) * d
        q = f'In an arithmetic sequence starting at {a} with difference {d}, what is term number {n}?'
        return finish(q, [f'Term {n} = {a} + ({n} - 1) * {d} = {a} + {(n - 1) * d} = {ans}'], ans)
    a, d, n = rng.randint(1, 50), rng.randint(1, 15), rng.randint(4, 15)
    last = a + (n - 1) * d
    total = n * (a + last) // 2
    q = f'What is the sum of the first {n} terms of {a}, {a + d}, {a + 2 * d}, ...?'
    return finish(q, [f'Last term = {last}', f'Sum = {n} * ({a} + {last}) / 2 = {total}'], total)


def cat_number(rng, level):
    kind = rng.choice(['gcd', 'lcm', 'rem'])
    if kind == 'rem':
        b = rng.randint(3, 30); a = b * rng.randint(3, 40) + rng.randint(0, b - 1)
        return finish(f'What is {a} mod {b}?', [f'{a} / {b} = {a // b} remainder {a % b}'], a % b)
    a, b = rng.randint(6, 120), rng.randint(6, 120)
    steps, (x, y) = [], (a, b)
    while y:
        steps.append(f'{x} mod {y} = {x % y}')
        x, y = y, x % y
    g = x
    if kind == 'gcd':
        return finish(f'What is the greatest common divisor of {a} and {b}?', steps + [f'gcd = {g}'], g)
    return finish(f'What is the least common multiple of {a} and {b}?',
                  steps + [f'gcd = {g}', f'lcm = {a} * {b} / {g} = {a * b // g}'], a * b // g)


def cat_percent(rng, level):
    kind = rng.choice(['pct_of', 'increase', 'average', 'rate'])
    if kind == 'pct_of':
        p = rng.randrange(5, 96, 5); base = rng.randrange(40, 2001, 20)
        unit = rng.choice(['dollars', 'students', 'meters', 'books', 'points', 'grams'])
        ans = base * p // 100
        return finish(f'What is {p}% of {base} {unit}?', [f'{base} * {p} / 100 = {ans}'], ans)
    if kind == 'increase':
        base = rng.choice(list(range(100, 2001, 100))); p = rng.choice([5, 10, 15, 20, 25, 40, 50, 75])
        inc, tot = base * p // 100, base + base * p // 100
        return finish(f'A price of {base} dollars increases by {p}%. What is the new price?',
                      [f'Increase = {base} * {p} / 100 = {inc}', f'{base} + {inc} = {tot}'], tot)
    if kind == 'average':
        vals = [rng.randint(20, 95) for _ in range(4)]
        if sum(vals) % 4:
            vals[-1] += (4 - sum(vals) % 4) % 4
        return finish(f'What is the average of {", ".join(map(str, vals))}?',
                      [f'Sum = {sum(vals)}', f'{sum(vals)} / 4 = {sum(vals) // 4}'], sum(vals) // 4)
    s, t = rng.randint(3, 90), rng.randint(2, 12); d = s * t
    return finish(f'A boat travels {d} miles in {t} hours. What is its speed in miles per hour?',
                  [f'{d} / {t} = {s}'], s)


def cat_logic(rng, level):
    kind = rng.choice(['order', 'bool', 'syllogism'])
    if kind == 'order':
        names = rng.sample(NAMES, 4)
        attr = rng.choice(['taller', 'heavier', 'faster', 'older'])
        facts = [f'{names[i + 1]} is {attr} than {names[i]}' for i in range(3)]
        rng.shuffle(facts)
        sup = {'taller': 'tallest', 'heavier': 'heaviest', 'faster': 'fastest', 'older': 'oldest'}[attr]
        q = ' '.join(f + '.' for f in facts) + f' Who is the {sup}?'
        top = names[-1]
        chain = ' > '.join(reversed(names))
        return finish(q, [f'Order from most to least: {chain}'], top)
    if kind == 'bool':
        p, qq = rng.choice([True, False]), rng.choice([True, False])
        expr = rng.choice(['P and Q', 'P or Q', 'P and not Q', 'not P or Q',
                           'not P', 'not Q', 'P or not Q', 'not (P and Q)'])
        val = eval(expr.lower().replace('p', str(p)).replace('q', str(qq)))
        if rng.random() < 0.5:
            q = f'P is {str(p).lower()} and Q is {str(qq).lower()}. Is "{expr}" true?'
        else:
            q = f'If P is {str(p).lower()} and Q is {str(qq).lower()}, is {expr} true?'
        return finish(q, [f'Evaluate {expr} with P={str(p).lower()}, Q={str(qq).lower()} gives {str(val).lower()}'],
                      'yes' if val else 'no')
    a, b, c = rng.sample(['cats', 'dogs', 'birds', 'fish', 'trees', 'cars', 'books',
                          'roses', 'pines', 'violins', 'novels', 'poems', 'apples', 'oranges'], 3)
    q = f'All {a} are {b}. All {b} are {c}. Are all {a} also {c}?'
    return finish(q, [f'Every {a[:-1]} is a {b[:-1]}, and every {b[:-1]} is a {c[:-1]}',
                      f'So every {a[:-1]} is a {c[:-1]}'], 'yes')


def cat_comb(rng, level):
    kind = rng.choice(['perm', 'comb', 'prob'])
    if kind == 'perm':
        n = rng.randint(4, 20); r = rng.randint(2, min(5, n - 1))
        ans = math.perm(n, r)
        factors = ' * '.join(str(n - i) for i in range(r))
        ctx = rng.choice([
            f'In how many ways can {r} prizes be awarded to {n} people if order matters?',
            f'How many finishing orders are possible for the top {r} places among {n} runners?',
            f'In how many ways can {r} different books be chosen and arranged in order from {n} books?',
            f'How many ways can the president, vice-president and secretary be chosen from {n} members?' if r == 3 else f'In how many ways can {r} distinct prizes be given to {n} people?',
            f'In how many orders can {r} songs be played from a list of {n} songs?',
        ])
        return finish(ctx, [f'P({n},{r}) = {factors} = {ans}'], ans)
    if kind == 'comb':
        n = rng.randint(5, 15); r = rng.randint(2, min(5, n - 2))
        ans = math.comb(n, r)
        num = 1
        for i in range(r):
            num *= (n - i)
        den = math.factorial(r)
        ctx = rng.choice([
            f'How many ways can a committee of {r} be chosen from {n} people?',
            f'How many different teams of {r} can be formed from {n} players?',
            f'In how many ways can {r} toppings be chosen from {n} toppings?',
            f'How many different pizzas with {r} toppings can be made from {n} toppings?',
            f'In how many ways can a team of {r} be picked from {n} students?',
        ])
        steps = [f'C({n},{r}) = {num} / {den}', f'{num} / {den} = {ans}']
        return finish(ctx, steps, ans)
    if rng.random() < 0.5:
        k = rng.randint(1, 5); ans = Fraction(k, 6)
        steps = [f'Favorable outcomes = {k}', 'Total outcomes = 6', f'Probability = {k}/6 = {fmt(ans)}']
        return finish(f'A fair die is rolled once. What is the probability of rolling {k} or less?', steps, ans)
    k = rng.randint(1, 6); ans = Fraction(1, 6)
    steps = ['Favorable outcomes = 1', 'Total outcomes = 6', 'Probability = 1/6']
    return finish(f'A fair die is rolled once. What is the probability of rolling exactly {k}?', steps, ans)


def cat_code(rng, level):
    kind = rng.choice(['sum_range', 'index', 'loop_total', 'mod_expr'])
    if kind == 'sum_range':
        n = rng.randint(3, 30); ans = n * (n - 1) // 2
        steps = [f'sum(range({n})) = 0 + 1 + ... + {n - 1} = {ans}']
        return finish(f'What does python print(sum(range({n})))?', steps, ans)
    if kind == 'index':
        vals = [rng.randint(1, 30) for _ in range(5)]; i = rng.randint(0, 4)
        q = f'What is the element at index {i} of the list {vals}?'
        return finish(q, [f'Index {i} counts from 0, so it is the {i + 1}th element = {vals[i]}'], vals[i])
    if kind == 'loop_total':
        n, add = rng.randint(3, 9), rng.randint(2, 9)
        q = f'A loop runs {n} times and adds {add} each time, starting from 0. What is the final total?'
        return finish(q, [f'Total = {n} * {add} = {n * add}'], n * add)
    a, b = rng.randint(10, 99), rng.randint(2, 12)
    return finish(f'What does python print({a} % {b})?', [f'{a} = {b} * {a // b} + {a % b}'], a % b)


CATS = {
    'expr': cat_expr, 'mul': cat_mul, 'word1': cat_word1, 'word2': cat_word2,
    'algebra': cat_algebra, 'sequence': cat_sequence, 'number': cat_number,
    'percent': cat_percent, 'logic': cat_logic, 'comb': cat_comb, 'code': cat_code,
}
WEIGHTS = {'expr': 18, 'mul': 8, 'word1': 14, 'word2': 16, 'algebra': 10,
           'sequence': 8, 'number': 8, 'percent': 8, 'logic': 8, 'comb': 5, 'code': 5}


def make_one(rng):
    cats = list(CATS)
    cat = rng.choices(cats, weights=[WEIGHTS[c] for c in cats])[0]
    level = rng.choices([1, 2, 3], weights=[4, 4, 2])[0]
    q, resp, ans = CATS[cat](rng, level)
    return {'prompt': 'Question: ' + q + '\nAnswer:', 'response': resp,
            'answer': ans, 'category': cat}


def make(n_train, n_test, seed=0):
    # test first, so small prompt spaces (e.g. combinatorics) are not fully
    # consumed by the much larger train split
    rng_test = random.Random(seed + 99991)
    test, seen = [], set()
    while len(test) < n_test:
        ex = make_one(rng_test)
        if ex['prompt'] in seen:
            continue
        seen.add(ex['prompt'])
        test.append(ex)
    rng = random.Random(seed)
    train = []
    tries = 0
    while len(train) < n_train and tries < n_train * 20:
        tries += 1
        ex = make_one(rng)
        if ex['prompt'] in seen:
            continue
        seen.add(ex['prompt'])
        train.append(ex)
    return train, test


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default='/kaggle/working')
    ap.add_argument('--train-n', type=int, default=60000)
    ap.add_argument('--test-n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    train, test = make(a.train_n, a.test_n, a.seed)
    with open(os.path.join(a.out_dir, 'dense_train.jsonl'), 'w') as f:
        for e in train:
            f.write(json.dumps(e) + '\n')
    with open(os.path.join(a.out_dir, 'dense_test.jsonl'), 'w') as f:
        for e in test:
            f.write(json.dumps({'prompt': e['prompt'], 'answer': e['answer'],
                                'category': e['category']}) + '\n')
    from collections import Counter
    print('train', len(train), Counter(e['category'] for e in train), flush=True)
    print('test', len(test), Counter(e['category'] for e in test), flush=True)
    for e in train[:3]:
        print(e['prompt'], e['response'], flush=True)
