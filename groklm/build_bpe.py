import argparse, json, os, shutil, subprocess, time
from array import array

import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

ROOT = '/marimo/groklm/10b_bpe'
RAW = '/marimo/groklm/bpe_raw'
TOK_PATH = os.path.join(ROOT, 'tokenizer.json')
URL = ('https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/'
       'sample/10BT/{:03d}_00000.parquet')
SPECIAL = ['<s>', '</s>', '<pad>']
VOCAB = 32768
KAGGLE_ENV = dict(os.environ)
KAGGLE_ENV.pop('PYTHONPATH', None)
KAGGLE_ENV['KAGGLE_API_TOKEN'] = os.environ.get('KAGGLE_API_TOKEN', '')


def download(idx):
    os.makedirs(RAW, exist_ok=True)
    dst = os.path.join(RAW, f'{idx:03d}.parquet')
    if os.path.exists(dst) and os.path.getsize(dst) > 1e8:
        return dst
    tmp = dst + '.part'
    with requests.get(URL.format(idx), stream=True, timeout=600) as r:
        r.raise_for_status()
        done = 0
        with open(tmp, 'wb') as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk); done += len(chunk)
    os.replace(tmp, dst)
    print('downloaded', idx, round(done / 1e9, 2), 'GB', flush=True)
    return dst


def train_tokenizer(sample_bytes):
    texts = []
    total = 0
    for idx in (0, 1):
        pf = pq.ParquetFile(os.path.join(RAW, f'{idx:03d}.parquet'))
        for batch in pf.iter_batches(batch_size=512, columns=['text']):
            for t in batch.column('text').to_pylist():
                if not t:
                    continue
                texts.append(t); total += len(t)
            if total >= sample_bytes:
                break
        if total >= sample_bytes:
            break
        print('sampled shard', idx, round(total / 1e9, 2), 'GB text', flush=True)
    print('tokenizer sample', len(texts), 'docs', round(total / 1e9, 2), 'GB', flush=True)
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=True)
    t0 = time.time()
    tok.train_from_iterator(texts, trainer=trainer)
    os.makedirs(ROOT, exist_ok=True)
    tok.save(TOK_PATH)
    vocab = tok.get_vocab()
    json.dump({'w2i': vocab}, open(os.path.join(ROOT, 'vocab.json'), 'w'))
    print('tokenizer trained', round(time.time() - t0, 1), 's vocab', len(vocab), flush=True)
    for s in ['The history of the world is', 'When the rain stopped, the street']:
        e = tok.encode(s)
        print('TEST', len(e.ids), e.tokens, '->', tok.decode(e.ids), flush=True)
    return tok


def upload_shard(idx):
    stage = os.path.join('/marimo/groklm', f'bpe_stage_{idx:03d}')
    os.makedirs(stage, exist_ok=True)
    for f in (f'tokens_{idx:03d}.bin', f'meta_{idx:03d}.json'):
        src = os.path.join(ROOT, f)
        dst = os.path.join(stage, f)
        if os.path.exists(dst):
            os.remove(dst)
        os.link(src, dst)
    for f in ('tokenizer.json', 'vocab.json'):
        shutil.copy2(os.path.join(ROOT, f), os.path.join(stage, f))
    json.dump({'title': f'groklm bpe shard {idx:03d}',
               'id': f'shem42/groklm-bpe-s{idx:03d}',
               'licenses': [{'name': 'CC0-1.0'}]},
              open(os.path.join(stage, 'dataset-metadata.json'), 'w'))
    r = subprocess.run(['kaggle', 'datasets', 'create', '-p', stage, '--dir-mode', 'zip'],
                       env=KAGGLE_ENV, capture_output=True, text=True)
    if r.returncode != 0:
        r = subprocess.run(['kaggle', 'datasets', 'version', '-p', stage, '-m', 'shard',
                            '--dir-mode', 'zip'], env=KAGGLE_ENV, capture_output=True, text=True)
    print('upload bpe', idx, 'rc', r.returncode,
          (r.stderr or r.stdout or '')[-120:].replace('\n', ' '), flush=True)


def build_shard(idx, tok, upload=False):
    out = os.path.join(ROOT, f'tokens_{idx:03d}.bin')
    meta_p = os.path.join(ROOT, f'meta_{idx:03d}.json')
    if os.path.exists(out) and os.path.exists(meta_p):
        print('skip', idx, flush=True)
        return
    raw = download(idx)
    s_open = tok.token_to_id('<s>')
    s_close = tok.token_to_id('</s>')
    pf = pq.ParquetFile(raw)
    buf = array('H')
    n = docs = 0
    t0 = time.time()
    with open(out, 'wb') as ft:
        for batch in pf.iter_batches(batch_size=512, columns=['text']):
            texts = [t for t in batch.column('text').to_pylist() if t]
            if not texts:
                continue
            for ids in tok.encode_batch(texts):
                buf.append(s_open); buf.extend(ids.ids); buf.append(s_close)
                n += len(ids.ids) + 2; docs += 1
            if len(buf) >= 2_000_000:
                buf.tofile(ft); buf = array('H')
        if buf:
            buf.tofile(ft)
    meta = dict(shard=idx, tokens=n, docs=docs,
                source=URL.format(idx), seconds=round(time.time() - t0, 1),
                tokenizer='bytelevel-bpe-32768')
    json.dump(meta, open(meta_p, 'w'), indent=1)
    os.remove(raw)
    print('bpe shard', idx, n, 'tokens', docs, 'docs', meta['seconds'], 's', flush=True)
    if upload:
        upload_shard(idx)


def manifest():
    metas = []
    for i in range(14):
        p = os.path.join(ROOT, f'meta_{i:03d}.json')
        if not os.path.exists(p):
            raise SystemExit(f'missing meta_{i:03d}.json')
        metas.append(json.load(open(p)))
    counts = [m['tokens'] for m in metas]
    total = sum(counts)
    val_start = int(total * 0.98)
    json.dump({'shards': [f'tokens_{i:03d}.bin' for i in range(14)],
               'counts': counts, 'dtype': 'uint16', 'val_start': val_start,
               'tokenizer': 'tokenizer.json', 'vocab': VOCAB,
               'note': 'byte-level BPE 32768, <s>/</s> per document packed'},
              open(os.path.join(ROOT, 'manifest.json'), 'w'), indent=1)
    print('manifest total', total, 'val_start', val_start, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-tokenizer', action='store_true')
    ap.add_argument('--sample-gb', type=float, default=0.8)
    ap.add_argument('--shard', type=int, default=-1)
    ap.add_argument('--start', type=int, default=-1)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--upload', action='store_true')
    ap.add_argument('--manifest', action='store_true')
    a = ap.parse_args()
    if a.train_tokenizer:
        train_tokenizer(int(a.sample_gb * 1e9))
    if a.manifest:
        manifest()
    if a.shard >= 0:
        tok = Tokenizer.from_file(TOK_PATH)
        build_shard(a.shard, tok, a.upload)
    if a.start >= 0:
        tok = Tokenizer.from_file(TOK_PATH)
        for i in range(a.start, 14, a.step):
            build_shard(i, tok, a.upload)
