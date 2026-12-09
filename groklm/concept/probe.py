import os, sys, glob, re, json, math
import torch
import numpy as np

CODE = None
for root, dirs, files in os.walk('/kaggle/input'):
    if 'lm_model.py' in files:
        CODE = root
        break
sys.path.insert(0, CODE)
from lm_model import LMConfig, CausalLM
from tokenizers import Tokenizer

tok = Tokenizer.from_file(os.path.join(CODE, 'tokenizer.json'))
emas = [p for p in glob.glob('/kaggle/input/**/*ema_step*.pt', recursive=True)]
best = [p for p in emas if 'best_ema' in os.path.basename(p)] or emas
ckpt = sorted(best, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]
print('checkpoint', ckpt, flush=True)
ck = torch.load(ckpt, map_location='cuda', weights_only=False)
cfg = LMConfig(**ck['config'])
model = CausalLM(cfg).cuda().eval()
model.load_state_dict(ck['model'])
print('step', ck.get('step'), 'val', ck.get('val_loss'), flush=True)

DIMS = {
    'size': (['tiny','small','little','miniature','short','narrow'],
             ['huge','large','enormous','giant','massive','wide']),
    'valence': (['awful','terrible','horrible','bad','nasty','poor'],
                ['wonderful','great','excellent','good','lovely','fantastic']),
    'temperature': (['freezing','cold','icy','chilly','frozen','cool'],
                    ['boiling','hot','scorching','warm','burning','heated']),
    'speed': (['slow','sluggish','gradual','unhurried','leisurely','crawling'],
              ['fast','quick','rapid','swift','speedy','hurried']),
    'time': (['ancient','old','antique','medieval','historic','past'],
             ['modern','new','future','recent','contemporary','current']),
    'abstraction': (['concrete','physical','tangible','material','solid','visible'],
                    ['abstract','conceptual','theoretical','intangible','mental','ideal']),
    'animacy': (['rock','stone','table','chair','metal','water'],
                ['person','dog','bird','child','woman','animal']),
    'difficulty': (['easy','simple','basic','trivial','effortless','light'],
                   ['hard','difficult','complex','tough','challenging','heavy']),
    'brightness': (['dark','dim','gloomy','shadowy','black','murky'],
                   ['bright','light','sunny','luminous','brilliant','glowing']),
    'arousal': (['calm','peaceful','relaxed','quiet','still','serene'],
                ['excited','agitated','angry','tense','energetic','wild']),
    'frequency_control': (['the','and','of','to','a','in'],
                          ['obfuscate','perspicacious','defenestrate','susurrus','petrichor','quixotic']),
    'length_control': (['cat','dog','sun','run','big','red'],
                       ['elephant','university','information','understand','beautiful','temperature']),
}
TEMPLATES = ['The word {}', 'This is {}', 'Consider {}']

def hidden(text):
    ids = tok.encode(text).ids
    x = torch.tensor([ids], device='cuda')
    with torch.no_grad():
        h, _ = model.trunk(x)
    return h[0, -1].float().cpu().numpy()

def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    n1 = labels.sum(); n0 = len(labels) - n1
    return (ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def loo_acc(H, labels):
    n = len(labels); correct = 0
    for i in range(n):
        tr = np.arange(n) != i
        pos = H[tr & (labels == 1)]; neg = H[tr & (labels == 0)]
        d = pos.mean(0) - neg.mean(0); d /= (np.linalg.norm(d) + 1e-9)
        mid = 0.5 * (pos.mean(0) + neg.mean(0))
        pred = 1 if (H[i] - mid) @ d > 0 else 0
        correct += int(pred == labels[i])
    return correct / n

results = {}
dirs = {}
for name, (neg, pos) in DIMS.items():
    words = neg + pos
    labels = np.array([0] * len(neg) + [1] * len(pos))
    H = []
    for w in words:
        vs = [hidden(t.format(w)) for t in TEMPLATES]
        H.append(np.mean(vs, axis=0))
    H = np.stack(H)
    acc = loo_acc(H, labels)
    # per-template direction consistency
    ds = []
    for t in TEMPLATES:
        Ht = np.stack([hidden(t.format(w)) for w in words])
        d = Ht[labels == 1].mean(0) - Ht[labels == 0].mean(0)
        ds.append(d / (np.linalg.norm(d) + 1e-9))
    cons = float(np.mean([ds[i] @ ds[j] for i in range(3) for j in range(i + 1, 3)]))
    # shuffle baseline
    rng = np.random.default_rng(0); accs = []
    for _ in range(100):
        perm = rng.permutation(labels)
        accs.append(loo_acc(H, perm))
    d = H[labels == 1].mean(0) - H[labels == 0].mean(0)
    dirs[name] = (d / (np.linalg.norm(d) + 1e-9)).astype(float)
    results[name] = {'loo_acc': float(acc), 'shuffle_acc': float(np.mean(accs)),
                     'consistency': cons, 'scale': float(np.linalg.norm(d))}
    print(f'{name:20s} loo={acc:.3f} shuffle={np.mean(accs):.3f} consist={cons:.3f} |d|={np.linalg.norm(d):.2f}', flush=True)

names = list(results)
print('--- angles (cosine between dimension directions) ---', flush=True)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        c = float(dirs[names[i]] @ dirs[names[j]])
        if abs(c) > 0.45:
            print(f'{names[i]} vs {names[j]}: {c:.2f}', flush=True)

json.dump(results, open('/kaggle/working/probe_results.json', 'w'), indent=1)
print('DONE', flush=True)
