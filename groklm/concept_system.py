"""Concept-space system for the groklm 110M dense BPE model.

Builds linear concept directions from antonym word pairs, measures their
effect on next-token logits, and steers generation by adding
`beta * mean_hidden_norm * direction` to the final hidden state.

Usage:
    python concept_system.py --selftest --checkpoint <dir-or-file> --tokenizer <json>
    python concept_system.py --prompt "Be more positive: The movie was"   # auto
    python concept_system.py --prompt "The movie was" --concept valence --beta 0.5
    python concept_system.py --list
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from lm_model import LMConfig, CausalLM

# Dimensions: (negative pole, positive pole). 6 words per pole.
LEXICON = {
    'size': (['tiny', 'small', 'little', 'miniature', 'short', 'narrow'],
             ['huge', 'large', 'enormous', 'giant', 'massive', 'wide']),
    'valence': (['awful', 'terrible', 'horrible', 'bad', 'nasty', 'poor'],
                ['wonderful', 'great', 'excellent', 'good', 'lovely', 'fantastic']),
    'temperature': (['freezing', 'cold', 'icy', 'chilly', 'frozen', 'cool'],
                    ['boiling', 'hot', 'scorching', 'warm', 'burning', 'heated']),
    'speed': (['slow', 'sluggish', 'gradual', 'unhurried', 'leisurely', 'crawling'],
              ['fast', 'quick', 'rapid', 'swift', 'speedy', 'hurried']),
    'time': (['ancient', 'old', 'antique', 'medieval', 'historic', 'past'],
             ['modern', 'new', 'future', 'recent', 'contemporary', 'current']),
    'abstraction': (['concrete', 'physical', 'tangible', 'material', 'solid', 'visible'],
                    ['abstract', 'conceptual', 'theoretical', 'intangible', 'mental', 'ideal']),
    'animacy': (['rock', 'stone', 'table', 'chair', 'metal', 'water'],
                ['person', 'dog', 'bird', 'child', 'woman', 'animal']),
    'difficulty': (['easy', 'simple', 'basic', 'trivial', 'effortless', 'light'],
                   ['hard', 'difficult', 'complex', 'tough', 'challenging', 'heavy']),
    'brightness': (['dark', 'dim', 'gloomy', 'shadowy', 'black', 'murky'],
                   ['bright', 'light', 'sunny', 'luminous', 'brilliant', 'glowing']),
    'arousal': (['calm', 'peaceful', 'relaxed', 'quiet', 'still', 'serene'],
                ['excited', 'agitated', 'angry', 'tense', 'energetic', 'wild']),
}

# Next-token vocabularies used to measure an axis (kept separate from LEXICON).
EVAL = {
    'valence': (['good', 'great', 'best', 'love', 'happy', 'nice',
                 'wonderful', 'amazing', 'excellent', 'beautiful'],
                ['bad', 'worst', 'hate', 'sad', 'awful', 'terrible',
                 'poor', 'wrong', 'horrible', 'boring']),
    'abstraction': (['idea', 'concept', 'theory', 'meaning', 'thought',
                     'mind', 'abstract', 'logic', 'reason', 'truth'],
                    ['table', 'chair', 'car', 'tree', 'hand', 'water',
                     'street', 'door', 'window', 'stone']),
}

TEMPLATES = ['The word {}', 'This is {}', 'Consider {}']

# Instruction cues -> (concept, sign). Matched in the user prompt; the first hit wins.
DIRECTIVES = [
    ('valence', +1, ['be more positive', 'make it more positive', 'more positive tone',
                     'be happier', 'uplifting tone', 'cheerful tone']),
    ('valence', -1, ['be more negative', 'make it more negative', 'more negative tone',
                     'be sadder', 'darker tone', 'depressing tone']),
    ('abstraction', +1, ['be more abstract', 'make it more abstract', 'conceptual terms',
                         'theoretical terms', 'philosophical terms']),
    ('abstraction', -1, ['be more concrete', 'make it more concrete', 'more specific',
                         'practical terms', 'tangible terms', 'hands-on']),
    ('difficulty', -1, ['explain simply', 'in plain language', 'for a child',
                        'be simpler', 'make it easier', 'simple terms']),
    ('difficulty', +1, ['go in depth', 'be more technical', 'more detailed',
                        'advanced explanation', 'technical terms']),
    ('speed', +1, ['make it faster', 'faster pace', 'quickly']),
    ('speed', -1, ['make it slower', 'slower pace', 'gradually']),
    ('size', +1, ['make it bigger', 'make it larger', 'bigger scale']),
    ('size', -1, ['make it smaller', 'make it tiny', 'smaller scale']),
    ('temperature', +1, ['make it hotter', 'make it warmer', 'warmer tone']),
    ('temperature', -1, ['make it colder', 'make it cooler', 'colder tone']),
    ('brightness', +1, ['make it brighter', 'brighter tone']),
    ('brightness', -1, ['make it darker', 'darker scene', 'dimmer']),
    ('arousal', +1, ['more excited', 'more energetic', 'more intense']),
    ('arousal', -1, ['calmer tone', 'more peaceful', 'more relaxed']),
    ('time', +1, ['more modern', 'futuristic tone']),
    ('time', -1, ['more ancient', 'more historical']),
    ('animacy', +1, ['more alive', 'more living']),
    ('animacy', -1, ['more inanimate', 'more object-like']),
]
PROMPTS = ['The movie was', 'The experience was', 'The food was', 'The book was',
           'The idea is', 'The plan is', 'The concept is', 'The story is',
           'The result was', 'The answer is']


def find_checkpoint(path):
    if path and os.path.isfile(path):
        return path
    pattern = os.path.join(path or '/kaggle/input', '**', '*ema_step*.pt')
    cands = glob.glob(pattern, recursive=True)
    if not cands:
        cands = glob.glob(os.path.join(path or '/kaggle/input', '**', '*step*.pt'),
                          recursive=True)
    if not cands:
        raise SystemExit('no checkpoint found')
    return sorted(cands, key=lambda p: int(re.search(r'step(\d+)', p).group(1)))[-1]


class ConceptSpace:
    def __init__(self, checkpoint, tokenizer, device='cpu', templates=TEMPLATES):
        self.device = device
        ck = torch.load(find_checkpoint(checkpoint), map_location=device,
                        weights_only=False)
        self.checkpoint_step = ck.get('step')
        self.cfg = LMConfig(**ck['config'])
        self.model = CausalLM(self.cfg).to(device).eval()
        self.model.load_state_dict(ck['model'])
        self.tok = Tokenizer.from_file(tokenizer)
        self.templates = templates
        self.dirs = {}
        self.vec = None
        self.model.ln.register_forward_hook(self._hook)
        with torch.no_grad():
            h, _ = self.model.trunk(torch.tensor(
                [self.tok.encode('The word good is a common thing').ids],
                dtype=torch.long, device=device))
        self.mean_norm = float(h[0].norm(dim=-1).mean())

    # ---- directions ----
    def _hidden(self, text):
        x = torch.tensor([self.tok.encode(text).ids], dtype=torch.long,
                         device=self.device)
        with torch.no_grad():
            h, _ = self.model.trunk(x)
        return h[0, -1].float().cpu().numpy()

    def _mean_dir(self, neg, pos):
        H = np.stack([np.mean([self._hidden(t.format(w)) for t in self.templates],
                              axis=0) for w in neg + pos])
        d = H[len(neg):].mean(0) - H[:len(neg)].mean(0)
        return d / (np.linalg.norm(d) + 1e-9)

    def build(self, dims=None):
        for name in (dims or LEXICON):
            self.dirs[name] = self._mean_dir(*LEXICON[name])
        return self.dirs

    def ensure(self, concept):
        if concept not in self.dirs:
            self.dirs[concept] = self._mean_dir(*LEXICON[concept])
        return self.dirs[concept]

    # ---- steering ----
    def _hook(self, module, inp, out):
        if self.vec is None:
            return out
        h = out.clone()
        h[:, -1, :] += self.vec
        return h

    def set_steer(self, concept, beta):
        d = self.ensure(concept)
        self.vec = torch.tensor(beta * self.mean_norm * d, dtype=torch.float32,
                                device=self.device)

    def set_steer_vector(self, vec, beta):
        v = np.asarray(vec, dtype=np.float64)
        v = v / (np.linalg.norm(v) + 1e-9)
        self.vec = torch.tensor(beta * self.mean_norm * v, dtype=torch.float32,
                                device=self.device)

    def clear(self):
        self.vec = None

    # ---- measurement ----
    def _logits(self, prompt):
        x = torch.tensor([self.tok.encode(prompt).ids], dtype=torch.long,
                         device=self.device)
        with torch.no_grad():
            out = self.model(x)
        return out[0, -1].float()

    def _word_ids(self, words):
        ids = [self.tok.encode(' ' + w).ids[0] for w in words
               if self.tok.encode(' ' + w).ids]
        return list(dict.fromkeys(ids))

    def effect_for(self, dir_concept, eval_concept, beta, prompts=None):
        pos, neg = EVAL[eval_concept]
        pid, nid = self._word_ids(pos), self._word_ids(neg)
        self.set_steer(dir_concept, beta)
        vals = []
        for p in (prompts or PROMPTS):
            lg = self._logits(p)
            vals.append(float(lg[pid].mean() - lg[nid].mean()))
        self.clear()
        return float(np.mean(vals))

    def dose(self, concept, betas, prompts=None):
        return {b: self.effect_for(concept, concept, b, prompts) for b in betas}

    # ---- generation ----
    def generate(self, prompt, concept=None, beta=0.0, steps=60):
        if concept is not None:
            self.set_steer(concept, beta)
        ids = self.tok.encode(prompt).ids
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model.generate(x, steps=steps, greedy=True,
                                      repetition_penalty=1.2, no_repeat_ngram=4)
        self.clear()
        return self.tok.decode(out[0].tolist()[len(ids):])

    # ---- validation ----
    def selftest(self, verbose=True):
        self.build(['valence', 'abstraction'])
        ok = True

        def report(name, value, threshold, cmp='>'):
            nonlocal ok
            good = (value > threshold) if cmp == '>' else (value < threshold)
            ok = ok and good
            if verbose:
                print(f'[{"PASS" if good else "FAIL"}] {name}: {value:.3f} '
                      f'(need {cmp} {threshold})', flush=True)

        betas = [-1.0, -0.5, 0.0, 0.5, 1.0]
        val = self.dose('valence', betas)
        abs_ = self.dose('abstraction', betas)
        if verbose:
            print('valence dose:', {b: round(v, 2) for b, v in val.items()}, flush=True)
            print('abstraction dose:', {b: round(v, 2) for b, v in abs_.items()}, flush=True)
        val_slope = (val[1.0] - val[-1.0]) / 2.0
        abs_slope = (abs_[1.0] - abs_[-1.0]) / 2.0
        report('valence slope', val_slope, 2.0)
        report('abstraction slope', abs_slope, 1.0)

        def delta(dir_concept, eval_concept):
            return (self.effect_for(dir_concept, eval_concept, 0.5)
                    - self.effect_for(dir_concept, eval_concept, 0.0))
        vv = delta('valence', 'valence')
        va = delta('valence', 'abstraction')
        av = delta('abstraction', 'valence')
        aa = delta('abstraction', 'abstraction')
        if verbose:
            print(f'specificity: val->val {vv:.2f} val->abs {va:.2f} '
                  f'abs->val {av:.2f} abs->abs {aa:.2f}', flush=True)
        report('valence specificity ratio', vv / (abs(va) + 1e-6), 3.0)
        report('abstraction specificity ratio', aa / (abs(av) + 1e-6), 3.0)

        rng = np.random.default_rng(0)
        r = rng.normal(size=self.cfg.d)
        base = self.effect_for('valence', 'valence', 0.0)
        self.set_steer_vector(r, 0.5)
        pid, nid = self._word_ids(EVAL['valence'][0]), self._word_ids(EVAL['valence'][1])
        vals = []
        for p in PROMPTS:
            lg = self._logits(p)
            vals.append(float(lg[pid].mean() - lg[nid].mean()))
        self.clear()
        rand_slope = (float(np.mean(vals)) - base) / 0.5
        report('random direction |slope|', abs(rand_slope), 1.5, '<')

        if verbose:
            for concept, sample_prompt in [('valence', PROMPTS[0]),
                                           ('abstraction', PROMPTS[4])]:
                for beta in (-0.75, 0.75):
                    text = self.generate(sample_prompt, concept, beta, steps=30)
                    print(f'SAMPLE {concept} beta={beta:+.2f}: '
                          f'{text[:200].replace(chr(10), " | ")}', flush=True)
        if verbose:
            print('SELFTEST', 'PASS' if ok else 'FAIL', flush=True)
        return ok


class ConceptController:
    """Default inference policy: parse an instruction cue and steer automatically.

    No flags are needed in normal use. The experimental CLI still exposes
    --concept/--beta for controlled tests.
    """

    def __init__(self, space, default_beta=0.6):
        self.space = space
        self.default_beta = default_beta

    def parse(self, prompt):
        p = ' ' + prompt.lower() + ' '
        for concept, sign, phrases in DIRECTIVES:
            if any(ph in p for ph in phrases):
                return concept, sign * self.default_beta
        return None

    def respond(self, prompt, steps=60):
        d = self.parse(prompt)
        if d is None:
            return self.space.generate(prompt, None, 0.0, steps)
        return self.space.generate(prompt, d[0], d[1], steps)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', default='/kaggle/input')
    ap.add_argument('--tokenizer', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--prompt', default=None)
    ap.add_argument('--concept', default='auto')
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--steps', type=int, default=60)
    a = ap.parse_args()

    if a.list:
        print(json.dumps({k: {'negative': v[0], 'positive': v[1]}
                          for k, v in LEXICON.items()}, indent=1))
        return

    tok = a.tokenizer
    if tok is None:
        for cand in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True):
            tok = cand
            break
    cs = ConceptSpace(a.checkpoint, tok, device=a.device)
    print(f'loaded step {cs.checkpoint_step} mean_norm {cs.mean_norm:.2f}', flush=True)
    cs.build()
    if a.selftest:
        sys.exit(0 if cs.selftest() else 1)
    if a.prompt:
        if a.concept == 'auto':
            ctrl = ConceptController(cs)
            print('directive', ctrl.parse(a.prompt), flush=True)
            print(ctrl.respond(a.prompt, a.steps))
        else:
            print(cs.generate(a.prompt, a.concept, a.beta, a.steps))
        return
    for name in ('valence', 'abstraction'):
        print(name, {b: round(v, 2) for b, v in cs.dose(name, [-1, 0, 1]).items()})


if __name__ == '__main__':
    main()
