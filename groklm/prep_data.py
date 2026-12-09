"""Tokenize FineWeb-Edu (or any line-per-paragraph text) for HierFreeGen.

Writes:
  tokens.bin      int32 token stream with <p>...</p> around every paragraph
  boundaries.bin  int64 split points at sentence/paragraph ends
  vocab.json      word<->id maps and special ids
  meta.json       counts, val_start
"""
from __future__ import annotations

import argparse, array, json, os, re, sys, time
from collections import Counter

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SPECIALS = ['<pad>', '<unk>', '<s>', '</s>', '<p>', '</p>']


def tokenize_line(line):
    return TOKEN_RE.findall(line)


def load_vocab_from_ckpt(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    w2i = {w: int(i) for w, i in ck['w2i'].items()}
    # ensure specials are exactly 0..5
    for i, w in enumerate(SPECIALS):
        if w not in w2i:
            w2i[w] = i
    return w2i


def build_vocab(path, max_mb, vocab_size):
    counts = Counter()
    read = 0
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            counts.update(tokenize_line(line))
            read += len(line.encode('utf-8', errors='replace'))
            if read >= max_mb * 1024 * 1024:
                break
    w2i = {w: i for i, w in enumerate(SPECIALS)}
    for w, _ in counts.most_common():
        if w in w2i:
            continue
        if len(w2i) >= vocab_size:
            break
        w2i[w] = len(w2i)
    return w2i, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--vocab-from', default=None,
                    help='checkpoint .pt with w2i; otherwise build vocab')
    ap.add_argument('--vocab-size', type=int, default=32768)
    ap.add_argument('--vocab-sample-mb', type=int, default=48)
    ap.add_argument('--max-mb', type=int, default=0, help='0 = whole file')
    ap.add_argument('--val-frac', type=float, default=0.02)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    if args.vocab_from:
        w2i = load_vocab_from_ckpt(args.vocab_from)
        counts = Counter()
        print(f'vocab from checkpoint: {len(w2i)}', flush=True)
    else:
        w2i, counts = build_vocab(args.input, args.vocab_sample_mb, args.vocab_size)
        print(f'built vocab: {len(w2i)} from {args.vocab_sample_mb}MB '
              f'({time.time()-t0:.1f}s)', flush=True)
    i2w = {str(i): w for w, i in w2i.items()}
    unk = w2i['<unk>']
    p_open, p_close = w2i['<p>'], w2i['</p>']
    period, excl, ques = w2i.get('.'), w2i.get('!'), w2i.get('?')
    ids = {w: w2i.get(w, unk) for w in ('.', '!', '?')}
    buf = array.array('i')
    bounds = array.array('q')
    n_tokens = 0
    n_lines = 0
    read = 0
    limit = args.max_mb * 1024 * 1024 if args.max_mb else None
    tok_path = os.path.join(args.out, 'tokens.bin')
    bnd_path = os.path.join(args.out, 'boundaries.bin')
    with open(tok_path, 'wb') as ft, open(bnd_path, 'wb') as fb:
        def flush():
            nonlocal buf, n_tokens
            if buf:
                buf.tofile(ft)
                n_tokens += len(buf)
                buf = array.array('i')
        with open(args.input, encoding='utf-8', errors='replace') as f:
            for line in f:
                if not line.strip():
                    continue
                ts = tokenize_line(line)
                if not ts:
                    continue
                start = n_tokens + len(buf)
                buf.append(p_open)
                for t in ts:
                    buf.append(w2i.get(t, unk))
                    if t in ('.', '!', '?'):
                        bounds.append(start + len(buf))
                buf.append(p_close)
                bounds.append(start + len(buf))
                n_lines += 1
                read += len(line.encode('utf-8', errors='replace'))
                if len(buf) >= 1_000_000:
                    flush()
                if limit and read >= limit:
                    break
        flush()
    # bounds after the last token are useless
    total = n_tokens
    while bounds and bounds[-1] >= total:
        bounds.pop()
    with open(bnd_path, 'wb') as fb:
        bounds.tofile(fb)
    val_start = int(total * (1.0 - args.val_frac))
    meta = {
        'input': args.input, 'total_tokens': total, 'n_lines': n_lines,
        'val_start': val_start, 'vocab': len(w2i),
        'special_ids': {w: w2i[w] for w in SPECIALS},
        'punct_ids': {'period': w2i.get('.'), 'excl': w2i.get('!'),
                      'ques': w2i.get('?')},
        'vocab_from': args.vocab_from, 'max_mb': args.max_mb,
        'seconds': round(time.time() - t0, 1),
    }
    json.dump(meta, open(os.path.join(args.out, 'meta.json'), 'w'), indent=1)
    json.dump({'w2i': w2i, 'i2w': i2w, 'counts': dict(counts.most_common(1000))},
              open(os.path.join(args.out, 'vocab.json'), 'w'))
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == '__main__':
    main()
