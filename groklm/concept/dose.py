import os, sys, glob, re, json, subprocess
import torch
import numpy as np
try:
    from tokenizers import Tokenizer
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'tokenizers'], check=False)
    from tokenizers import Tokenizer

CODE = None
for root, dirs, files in os.walk('/kaggle/input'):
    if 'lm_model.py' in files:
        CODE = root
        break
sys.path.insert(0, CODE)
from lm_model import LMConfig, CausalLM

tok = Tokenizer.from_file(os.path.join(CODE, 'tokenizer.json'))
emas = glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True)
ckpt = sorted(emas, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]
ck = torch.load(ckpt, map_location='cpu', weights_only=False)
cfg = LMConfig(**ck['config'])
model = CausalLM(cfg).eval()
model.load_state_dict(ck['model'])
print('checkpoint', os.path.basename(ckpt), 'step', ck.get('step'), 'val', ck.get('val_loss'), flush=True)

VAL_NEG = ['awful','terrible','horrible','bad','nasty','poor']
VAL_POS = ['wonderful','great','excellent','good','lovely','fantastic']
ABS_NEG = ['concrete','physical','tangible','material','solid','visible']
ABS_POS = ['abstract','conceptual','theoretical','intangible','mental','ideal']
TEMPLATES = ['The word {}', 'This is {}', 'Consider {}']

def hidden(text):
    ids = tok.encode(text).ids
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        h, _ = model.trunk(x)
    return h[0, -1].float().numpy()

def direction(neg, pos):
    words = neg + pos
    H = np.stack([np.mean([hidden(t.format(w)) for t in TEMPLATES], axis=0) for w in words])
    d = H[6:].mean(0) - H[:6].mean(0)
    return d / (np.linalg.norm(d) + 1e-9)

dv = direction(VAL_NEG, VAL_POS)
da = direction(ABS_NEG, ABS_POS)
ids = tok.encode('The word good is a common thing').ids
with torch.no_grad():
    h, _ = model.trunk(torch.tensor([ids], dtype=torch.long))
mean_norm = float(h[0].norm(dim=-1).mean())
print('mean norm', round(mean_norm, 2), flush=True)

class Steer:
    def __init__(self): self.vec = None
    def __call__(self, module, inp, out):
        if self.vec is None: return out
        h = out.clone(); h[:, -1, :] += self.vec; return h
steer = Steer()
model.ln.register_forward_hook(steer)

def logits_at(prompt, vec):
    steer.vec = vec
    x = torch.tensor([tok.encode(prompt).ids], dtype=torch.long)
    with torch.no_grad():
        out = model(x)
    steer.vec = None
    return out[0, -1].float()

POS_WORDS = ['good','great','best','love','happy','nice','wonderful','amazing','excellent','beautiful']
NEG_WORDS = ['bad','worst','hate','sad','awful','terrible','poor','wrong','horrible','boring']
ABS_WORDS = ['idea','concept','theory','meaning','thought','mind','abstract','logic','reason','truth']
CON_WORDS = ['table','chair','car','tree','hand','water','street','door','window','stone']
PROMPTS = ['The movie was', 'The experience was', 'The food was', 'The book was',
           'The idea is', 'The plan is', 'The concept is', 'The story is',
           'The result was', 'The answer is']
BETAS = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]

def ids_of(words):
    out = []
    for w in words:
        t = tok.encode(' ' + w).ids
        if t:
            out.append(t[0])
    return list(dict.fromkeys(out))

def eval_axis(d, pos_words, neg_words, name):
    pid, nid = ids_of(pos_words), ids_of(neg_words)
    print(f'==== {name} ====', flush=True)
    for beta in BETAS:
        vec = torch.tensor(beta * mean_norm * d, dtype=torch.float32)
        diffs, masses = [], []
        for p in PROMPTS:
            lg = logits_at(p, vec)
            probs = lg.softmax(-1)
            diffs.append(float(lg[pid].mean() - lg[nid].mean()))
            masses.append(float(probs[pid].sum() - probs[nid].sum()))
        print(f'beta={beta:+.2f} logit_diff={np.mean(diffs):+.3f} mass_diff={np.mean(masses):+.4f}', flush=True)

eval_axis(dv, POS_WORDS, NEG_WORDS, 'VALENCE')
eval_axis(da, ABS_WORDS, CON_WORDS, 'ABSTRACTION')
print('DONE', flush=True)
