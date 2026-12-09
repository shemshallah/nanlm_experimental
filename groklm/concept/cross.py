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
print('checkpoint', os.path.basename(ckpt), 'step', ck.get('step'), flush=True)

VAL_NEG = ['awful','terrible','horrible','bad','nasty','poor']
VAL_POS = ['wonderful','great','excellent','good','lovely','fantastic']
ABS_NEG = ['concrete','physical','tangible','material','solid','visible']
ABS_POS = ['abstract','conceptual','theoretical','intangible','mental','ideal']
TEMPLATES = ['The word {}', 'This is {}', 'Consider {}']

def hidden(text):
    x = torch.tensor([tok.encode(text).ids], dtype=torch.long)
    with torch.no_grad():
        h, _ = model.trunk(x)
    return h[0, -1].float().numpy()

def direction(neg, pos):
    H = np.stack([np.mean([hidden(t.format(w)) for t in TEMPLATES], axis=0) for w in neg + pos])
    d = H[6:].mean(0) - H[:6].mean(0)
    return d / (np.linalg.norm(d) + 1e-9)

dv, da = direction(VAL_NEG, VAL_POS), direction(ABS_NEG, ABS_POS)
with torch.no_grad():
    h, _ = model.trunk(torch.tensor([tok.encode('The word good is a common thing').ids], dtype=torch.long))
mean_norm = float(h[0].norm(dim=-1).mean())

class Steer:
    def __init__(self): self.vec = None
    def __call__(self, module, inp, out):
        if self.vec is None: return out
        h = out.clone(); h[:, -1, :] += self.vec; return h
steer = Steer(); model.ln.register_forward_hook(steer)

POS = ['good','great','best','love','happy','nice','wonderful','amazing','excellent','beautiful']
NEG = ['bad','worst','hate','sad','awful','terrible','poor','wrong','horrible','boring']
ABS = ['idea','concept','theory','meaning','thought','mind','abstract','logic','reason','truth']
CON = ['table','chair','car','tree','hand','water','street','door','window','stone']
PROMPTS = ['The movie was', 'The experience was', 'The food was', 'The book was',
           'The idea is', 'The plan is', 'The concept is', 'The story is', 'The result was', 'The answer is']
BETA = 0.5

def ids_of(words):
    out = [tok.encode(' ' + w).ids[0] for w in words if tok.encode(' ' + w).ids]
    return list(dict.fromkeys(out))
pid, nid = ids_of(POS), ids_of(NEG)
aid, cid = ids_of(ABS), ids_of(CON)

def diffs(vec):
    steer.vec = vec
    v, a = [], []
    for p in PROMPTS:
        x = torch.tensor([tok.encode(p).ids], dtype=torch.long)
        with torch.no_grad():
            out = model(x)
        lg = out[0, -1].float()
        v.append(float(lg[pid].mean() - lg[nid].mean()))
        a.append(float(lg[aid].mean() - lg[cid].mean()))
    steer.vec = None
    return np.mean(v), np.mean(a)

base_v, base_a = diffs(torch.zeros(cfg.d))
rng = np.random.default_rng(0)
rows = []
for name, d in [('valence', dv), ('abstraction', da)] + [(f'rand{i}', rng.normal(size=cfg.d)) for i in range(10)]:
    d = d / (np.linalg.norm(d) + 1e-9)
    vec = torch.tensor(BETA * mean_norm * d, dtype=torch.float32)
    v, a = diffs(vec)
    rows.append((name, (v - base_v) / BETA, (a - base_a) / BETA))
    print(f'{name:12s} slope_val={rows[-1][1]:+6.2f} slope_abs={rows[-1][2]:+6.2f}', flush=True)

json.dump(rows, open('/kaggle/working/cross_results.json', 'w'), indent=1)
print('DONE', flush=True)
