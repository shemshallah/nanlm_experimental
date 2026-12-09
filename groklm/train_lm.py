"""Train a decoder-only word-level LM on a prep_data token stream."""
from __future__ import annotations

import argparse, copy, json, math, os, time

import numpy as np
import torch
import torch.nn.functional as F

from lm_model import CausalLM, LMConfig, save_lm
from prep_data import TOKEN_RE


class ShardedTokens:
    def __init__(self, paths, counts, dtype):
        self.arrs = [np.memmap(p, dtype=np.dtype(dtype), mode='r') for p in paths]
        self.counts = [int(c) for c in counts]
        self.ends = np.cumsum(self.counts)
        self.n = int(self.ends[-1])

    def __len__(self):
        return self.n

    def read(self, start, n):
        out = []
        while n:
            i = int(np.searchsorted(self.ends, start, side='right'))
            local = start - (0 if i == 0 else int(self.ends[i - 1]))
            k = min(n, len(self.arrs[i]) - local)
            out.append(self.arrs[i][local:local + k])
            start += k; n -= k
        return np.concatenate(out) if len(out) > 1 else np.asarray(out[0])


def load_tokens(data_dir):
    vp = os.path.join(data_dir, 'vocab.json')
    if os.path.exists(vp):
        vocab = json.load(open(vp))
    else:
        ck = torch.load('/marimo/groklm/vocab32.pt', map_location='cpu', weights_only=False)
        vocab = {'w2i': ck['w2i'], 'i2w': ck['i2w']}
    w2i = {w: int(i) for w, i in vocab['w2i'].items()}
    i2w = {str(i): w for w, i in w2i.items()}
    mp = os.path.join(data_dir, 'manifest.json')
    if os.path.exists(mp):
        meta = json.load(open(mp))
        paths = [os.path.join(data_dir, s) for s in meta['shards']]
        tokens = ShardedTokens(paths, meta['counts'], meta.get('dtype', 'uint16'))
    else:
        meta = json.load(open(os.path.join(data_dir, 'meta.json')))
        tokens = np.memmap(os.path.join(data_dir, 'tokens.bin'),
                           dtype=np.int32, mode='r')
    return meta, w2i, i2w, tokens


def _window(tokens, start, C):
    if isinstance(tokens, ShardedTokens):
        return tokens.read(start, C)
    return np.asarray(tokens[start:start + C])


def sample_windows(tokens, lo, hi, B, C, rng, K=1):
    starts = rng.integers(lo, hi - C - K - 1, size=B)
    x = np.stack([_window(tokens, s, C) for s in starts]).astype(np.int64)
    ys = [np.stack([_window(tokens, s + k + 1, C) for s in starts]).astype(np.int64)
          for k in range(K)]
    return torch.from_numpy(x), (torch.from_numpy(ys[0]) if K == 1
                                 else [torch.from_numpy(y) for y in ys])


def ce_loss(logits, y, vocab, pad_id, chunk, ls):
    flat = logits.reshape(-1, vocab); fy = y.reshape(-1)
    if chunk and flat.shape[0] > chunk:
        tot = 0.0; cnt = 0
        for i in range(0, flat.shape[0], chunk):
            l = F.cross_entropy(flat[i:i + chunk], fy[i:i + chunk],
                                ignore_index=pad_id, label_smoothing=ls)
            k = min(chunk, flat.shape[0] - i)
            tot = tot + l * k; cnt += k
        return tot / cnt
    return F.cross_entropy(flat, fy, ignore_index=pad_id, label_smoothing=ls)


def evaluate(model, batches, pad_id, amp, device, chunk=4096):
    model.eval(); tot = 0.0; n = 0
    with torch.no_grad():
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device, dtype=amp, enabled=(amp is not None)):
                out = model(x)
                logits = out[0] if model.cfg.experts else out
                loss = ce_loss(logits, y, logits.shape[-1], pad_id, chunk, 0.0)
            tot += float(loss) * y.numel(); n += y.numel()
    model.train(); return tot / max(n, 1)


def encode_prompt(p, w2i, C, tok=None):
    if tok is not None:
        ids = tok.encode(p).ids
    else:
        ids = [w2i.get(t, w2i['<unk>']) for t in TOKEN_RE.findall(p)]
    if not ids:
        ids = [w2i['<s>']]
    return ids[-C:]


def detok(ids, i2w, tok=None):
    if tok is not None:
        return tok.decode(ids)
    return ' '.join(i2w.get(str(int(i)), '<unk>') for i in ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--minutes', type=float, default=60)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--grad-accum', type=int, default=1)
    ap.add_argument('--ctx', type=int, default=1024)
    ap.add_argument('--d', type=int, default=1024)
    ap.add_argument('--nhead', type=int, default=16)
    ap.add_argument('--layers', type=int, default=13)
    ap.add_argument('--ffn', type=int, default=4096)
    ap.add_argument('--experts', type=int, default=0)
    ap.add_argument('--top-k', type=int, default=1)
    ap.add_argument('--shared', action='store_true')
    ap.add_argument('--moe-mode', choices=['ffn', 'lowrank', 'hash'], default='ffn')
    ap.add_argument('--rank', type=int, default=256)
    ap.add_argument('--mtp', type=int, default=1)
    ap.add_argument('--latent-mtp', type=int, default=0)
    ap.add_argument('--latent-weight', type=float, default=0.1)
    ap.add_argument('--recur', type=int, default=1)
    ap.add_argument('--head-rank', type=int, default=0)
    ap.add_argument('--pkm-slots', type=int, default=0)
    ap.add_argument('--pkm-dim', type=int, default=32)
    ap.add_argument('--pkm-topk', type=int, default=4)
    ap.add_argument('--pkm-layer', type=int, default=3)
    ap.add_argument('--aux-weight', type=float, default=0.01)
    ap.add_argument('--loss-chunk', type=int, default=4096)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--min-lr-frac', type=float, default=0.1)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--label-smoothing', type=float, default=0.05)
    ap.add_argument('--ema-decay', type=float, default=0.999)
    ap.add_argument('--eval-every', type=int, default=200)
    ap.add_argument('--sample-every', type=int, default=1000)
    ap.add_argument('--val-batches', type=int, default=16)
    ap.add_argument('--val-batch', type=int, default=32)
    ap.add_argument('--save-every', type=int, default=600)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--resume-opt', action='store_true')
    ap.add_argument('--total-steps', type=int, default=0)
    ap.add_argument('--reseed', action='store_true')
    ap.add_argument('--precision', choices=['auto', 'bf16', 'fp16', 'fp32'], default='bf16')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--patience', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        amp = {'auto': torch.bfloat16, 'bf16': torch.bfloat16,
               'fp16': torch.float16}.get(args.precision)
    else:
        amp = None
    scaler = torch.cuda.amp.GradScaler(enabled=(amp == torch.float16))

    meta, w2i, i2w, tokens = load_tokens(args.data_dir)
    tok = None
    tp = os.path.join(args.data_dir, 'tokenizer.json')
    if os.path.exists(tp):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tp)
        print('bpe tokenizer', tp, 'vocab', tok.get_vocab_size(), flush=True)
    n = len(tokens)
    val_start = int(meta.get('val_start', int(n * 0.98)))
    train_hi = val_start - 8
    val_lo, val_hi = val_start + 8, n - args.ctx - 2
    cfg = LMConfig(vocab=len(w2i), d=args.d, nhead=args.nhead, layers=args.layers,
                   ffn=args.ffn, dropout=args.dropout, max_ctx=args.ctx,
                   experts=args.experts, top_k=args.top_k, shared=args.shared,
                   moe_mode=args.moe_mode, rank=args.rank, mtp=args.mtp,
                   latent_mtp=args.latent_mtp, latent_weight=args.latent_weight,
                   recur=args.recur, head_rank=args.head_rank,
                   pkm_slots=args.pkm_slots, pkm_dim=args.pkm_dim,
                   pkm_topk=args.pkm_topk, pkm_layer=args.pkm_layer,
                   aux_weight=args.aux_weight,
                   pad_id=w2i['<pad>'], unk_id=w2i.get('<unk>', w2i['<pad>']),
                   bos_id=w2i['<s>'], eos_id=w2i['</s>'])
    model = CausalLM(cfg).to(device)
    print(f'params={sum(p.numel() for p in model.parameters()):,} '
          f'd={cfg.d} layers={cfg.layers} ctx={cfg.max_ctx}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.wd)
    start_step = 0
    ck = None
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        start_step = ck.get('step', 0)
        if args.resume_opt and ck.get('optimizer'):
            opt.load_state_dict(ck['optimizer'])
        print('resumed', args.resume, 'step', start_step, 'val', ck.get('val_loss'), flush=True)

    rng = np.random.default_rng(args.seed)
    rng_val = np.random.default_rng(args.seed + 991)
    val_batches = [sample_windows(tokens, val_lo, val_hi, args.val_batch, args.ctx, rng_val)
                   for _ in range(max(4, args.val_batches))]
    if ck is not None and ck.get('rng') and not args.reseed:
        rng.bit_generator.state = ck['rng']
        print('restored data rng at step', start_step, flush=True)
    prompts = ['I remember when', 'The history of the', 'When the rain stopped,',
               'In the morning,', 'The old man said,', 'What is conceptual space?']
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    logf = open(os.path.join(args.out, 'train.jsonl'), 'a')
    t0 = time.time(); last_save = t0; step = start_step; best = 1e9; best_ema = 1e9
    model.train()
    while (time.time() - t0 < args.minutes * 60
           and (args.total_steps <= 0 or step < args.total_steps)):
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _micro in range(args.grad_accum):
            x, y = sample_windows(tokens, 0, train_hi, args.batch_size, args.ctx, rng, args.mtp)
            x = x.to(device, non_blocking=True)
            if args.mtp > 1:
                y = [t.to(device, non_blocking=True) for t in y]
            else:
                y = y.to(device, non_blocking=True)
            with torch.autocast(device, dtype=amp, enabled=(amp is not None)):
                if args.mtp > 1:
                    logits_list, aux = model.mtp_logits(x)
                    loss = sum(ce_loss(logits_list[k], y[k], cfg.vocab, cfg.pad_id,
                                       args.loss_chunk, args.label_smoothing)
                               for k in range(args.mtp)) / args.mtp
                elif args.latent_mtp > 0:
                    logits, lat, aux = model.forward_latent(x)
                    if not args.experts:
                        aux = 0.0
                    loss = (ce_loss(logits, y, cfg.vocab, cfg.pad_id,
                                    args.loss_chunk, args.label_smoothing)
                            + args.latent_weight * lat)
                else:
                    out = model(x)
                    if args.experts:
                        logits, aux = out
                    else:
                        logits, aux = out, 0.0
                    loss = ce_loss(logits, y, cfg.vocab, cfg.pad_id,
                                   args.loss_chunk, args.label_smoothing)
                if args.experts:
                    loss = loss + args.aux_weight * aux
            loss_sum += float(loss.detach())
            scaler.scale(loss / args.grad_accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        elapsed = time.time() - t0
        if step < args.warmup:
            mul = (step + 1) / max(args.warmup, 1)
        else:
            if args.total_steps > 0:
                prog = min(1.0, step / max(1, args.total_steps))
            else:
                prog = min(1.0, elapsed / (args.minutes * 60))
            mul = args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (
                1 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g['lr'] = args.lr * mul
        scaler.step(opt); scaler.update()
        with torch.no_grad():
            d = args.ema_decay
            for e, m in zip(ema.parameters(), model.parameters()):
                e.mul_(d).add_(m.detach(), alpha=1.0 - d)
            for e, m in zip(ema.buffers(), model.buffers()):
                e.copy_(m)
        loss_report = loss_sum / max(1, args.grad_accum)
        if step % 10 == 0:
            rec = {'step': step, 'elapsed': round(elapsed, 1),
                  'loss': round(loss_report, 4),
                  'ppl': round(math.exp(min(loss_report, 20)), 2),
                  'lr': opt.param_groups[0]['lr']}
            logf.write(json.dumps(rec) + '\n'); logf.flush()
            if step % 50 == 0:
                print(json.dumps(rec), flush=True)
        if step and step % args.eval_every == 0:
            v = evaluate(model, val_batches, cfg.pad_id, amp, device, args.loss_chunk)
            ve = evaluate(ema, val_batches, cfg.pad_id, amp, device, args.loss_chunk)
            print(f'EVAL step={step} val={v:.4f} ema={ve:.4f}', flush=True)
            logf.write(json.dumps({'step': step, 'val_loss': round(v, 4),
                                   'ema_loss': round(ve, 4)}) + '\n')
            if v < best:
                best = v
                save_lm(os.path.join(args.out, 'best.pt'), model, opt,
                        {'step': step, 'val_loss': v, 'i2w': i2w, 'meta': meta})
            if ve < best_ema:
                best_ema = ve
                save_lm(os.path.join(args.out, 'best_ema.pt'), ema, None,
                        {'step': step, 'val_loss': ve, 'ema': True, 'i2w': i2w, 'meta': meta})
            model.train()
        if step and step % args.sample_every == 0:
            model.eval()
            with torch.no_grad():
                for p in prompts:
                    ids = encode_prompt(p, w2i, args.ctx, tok)
                    idx = torch.tensor([ids], dtype=torch.long, device=device)
                    out = model.generate(idx, steps=64, greedy=True,
                                         repetition_penalty=1.2, no_repeat_ngram=4)
                    print('SAMPLE', p, '->', detok(out[0].tolist()[len(ids):], i2w, tok)[:300].replace('\n', ' | '), flush=True)
            model.train()
        step += 1
        if time.time() - last_save > args.save_every:
            save_lm(os.path.join(args.out, 'last.pt'), model, opt,
                    {'step': step, 'i2w': i2w, 'meta': meta,
                     'rng': rng.bit_generator.state})
            last_save = time.time()
    v = evaluate(model, val_batches, cfg.pad_id, amp, device, args.loss_chunk)
    ve = evaluate(ema, val_batches, cfg.pad_id, amp, device, args.loss_chunk)
    save_lm(os.path.join(args.out, 'last.pt'), model, opt,
            {'step': step, 'val_loss': v, 'ema_loss': ve, 'i2w': i2w, 'meta': meta,
             'rng': rng.bit_generator.state})
    save_lm(os.path.join(args.out, 'last_ema.pt'), ema, None,
            {'step': step, 'val_loss': ve, 'ema': True, 'i2w': i2w, 'meta': meta})
    print(f'DONE steps={step} val={v:.4f} ema={ve:.4f} seconds={time.time()-t0:.1f}', flush=True)
    logf.close()


if __name__ == '__main__':
    main()
