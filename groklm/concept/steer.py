import os, sys, glob, re, json
import torch
import numpy as np
from tokenizers import Tokenizer

CODE = None
for root, dirs, files in os.walk('/kaggle/input'):
    if 'lm_model.py' in files:
        CODE = root
        break
sys.path.insert(0, CODE)
from lm_model import LMConfig, CausalLM

tok = Tokenizer.from_file(os.path.join(CODE, 'tokenizer.json'))
emas = [p for p in glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True)]
best = [p for p in emas if 'best_ema' in os.path.basename(p)] or emas
ckpt = sorted(best, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]
ck = torch.load(ckpt, map_location='cuda', weights_only=False)
cfg = LMConfig(**ck['config'])
model = CausalLM(cfg).cuda().eval()
model.load_state_dict(ck['model'])
print('checkpoint', ckpt, 'step', ck.get('step'), flush=True)

VAL_NEG = ['awful','terrible','horrible','bad','nasty','poor']
VAL_POS = ['wonderful','great','excellent','good','lovely','fantastic']
ABS_NEG = ['concrete','physical','tangible','material','solid','visible']
ABS_POS = ['abstract','conceptual','theoretical','intangible','mental','ideal']
TEMPLATES = ['The word {}', 'This is {}', 'Consider {}']

def hidden(text):
    ids = tok.encode(text).ids
    x = torch.tensor([ids], device='cuda')
    with torch.no_grad():
        h, _ = model.trunk(x)
    return h[0, -1].float().cpu().numpy()

def direction(neg, pos):
    words = neg + pos
    H = np.stack([np.mean([hidden(t.format(w)) for t in TEMPLATES], axis=0) for w in words])
    d = H[6:].mean(0) - H[:6].mean(0)
    return d / (np.linalg.norm(d) + 1e-9)

dv = direction(VAL_NEG, VAL_POS)
da = direction(ABS_NEG, ABS_POS)

# mean hidden norm
ids = tok.encode('The word good is a common thing').ids
x = torch.tensor([ids], device='cuda')
with torch.no_grad():
    h, _ = model.trunk(x)
mean_norm = float(h[0].norm(dim=-1).mean())
print('mean hidden norm', round(mean_norm, 2), flush=True)

class Steer:
    def __init__(self): self.vec = None
    def __call__(self, module, inp, out):
        if self.vec is None: return out
        h = out.clone(); h[:, -1, :] += self.vec; return h
steer = Steer()
model.ln.register_forward_hook(steer)

POS_WORDS = {'good','great','wonderful','amazing','excellent','happy','beautiful','love','best','fantastic','delightful','pleasant'}
NEG_WORDS = {'bad','terrible','awful','horrible','sad','worst','hate','boring','disappointing','poor','dreadful','unpleasant'}
ABS_WORDS = {'idea','concept','theory','meaning','thought','principle','notion','philosophy','abstract','mental','conceptual','theoretical'}
CON_WORDS = {'table','chair','car','tree','hand','water','street','door','window','stone','physical','concrete'}

def score(text, pos, neg):
    ws = set(re.findall(r"[a-z']+", text.lower()))
    return len(ws & pos) - len(ws & neg)

def gen(prompt, vec, steps=50):
    steer.vec = vec
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], device='cuda')
    with torch.no_grad():
        out = model.generate(x, steps=steps, greedy=True, repetition_penalty=1.2, no_repeat_ngram=4)
    steer.vec = None
    return tok.decode(out[0].tolist()[len(ids):])

PROMPTS = ['The movie was', 'The experience was', 'The food was',
           'The idea is', 'The plan is', 'The concept is']
for name, d, pos, neg in [('VALENCE', dv, POS_WORDS, NEG_WORDS),
                          ('ABSTRACTION', da, ABS_WORDS, CON_WORDS)]:
    print(f'==== {name} ====', flush=True)
    for prompt in PROMPTS:
        for beta in (-0.5, 0.0, 0.5):
            vec = torch.tensor(beta * mean_norm * d, dtype=torch.float32, device='cuda')
            text = gen(prompt, vec)
            s = score(text, pos, neg)
            print(f'{prompt!r} beta={beta:+.1f} score={s:+d} :: {text[:220].replace(chr(10), " | ")}', flush=True)
