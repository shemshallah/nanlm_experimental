"""Raw181: frozen trained transport gate trade-off and external transfer.
Scale the lexical prior at word boundaries, not byte posterior probabilities.
Select a single scale on book-disjoint calibration, never DEV or WikiText.
Compare Raw172 parent, matched Raw175 control, full trained transport, and
calibration-qualified scale (if any). No optimizer or checkpoint mutation.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from audit128 import fixtures
from audit129 import corpus
from audit133 import Lexicon
from audit146 import fixtures as wiki_fixtures,TEST_SHA
from audit153 import fresh
from audit156 import audit
from audit157 import parity
from audit165 import evaluate,summary,paired,generation
from audit167 import calibration_words,word_ce
from audit171 import Segment,gen_panel
from audit175 import Transport,Trie
from audit178 import CachedTransport,compare
from train115 import digest
from train126 import score

class Scaled(CachedTransport):
    def __init__(self,nwords,trie):
        super().__init__(nwords,trie)
        self.scale181=1.
        # Preserve the learned gate weights and original law at scale one.
        self.gate175.register_forward_hook(self.scale_gate)
    def scale_gate(self,module,args,out):
        if self.scale181==1.:return out
        p=(out.double().sigmoid()*self.scale181).clamp(1e-15,1.-1e-15)
        return torch.logit(p)
    def set_scale(self,s):
        assert 0.<=s<=1.
        self.scale181=s
        self.mode175='disabled' if s==0. else 'correct'

@torch.no_grad()
def cal_report(net,cal,cr):
    return dict(metrics=score(net,cal)['overall'],event_ce=word_ce(net,cr),
        cert=audit(net,cr),generation=gen_panel(net,cal))

@torch.no_grad()
def dev_report(net,rows,fr):
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in fr]
    fixed=[(r['context'],r['target'],r['book'],'dev') for r in rows]
    return dict(fresh=score(net,rr)['overall'],fixed=score(net,fixed)['overall'],
        cert=audit(net,fr),event_ce=word_ce(net,fr),generation=gen_panel(net,fixed,48))

def compact(rec):
    return dict({k:v for k,v in rec.items() if k!='generation'},
        repetition=rec['generation']['repetition'])

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(18100)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw175Diagnostic' and ck['native175']['selected']=='raw172_control'
    chunks,cal,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words'] and lex.inputs==ck['native158']['inputs']
    trie=Trie(lex.words)
    states={'raw172':ck['native172']['variants']['control'],'raw175_control':ck['native175']['variants']['control']}
    models={}
    for name,c in states.items():
        net=Segment(len(lex.words),False);net.load_state_dict(c['state'])
        models[name]=net.eval().requires_grad_(False)
    c=ck['native175']['variants']['transport']
    original=Transport(len(lex.words),trie);original.load_state_dict(c['state'])
    original.eval().requires_grad_(False)
    model=Scaled(len(lex.words),trie);model.load_state_dict(c['state']);model.eval().requires_grad_(False)
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*4)]*2)
    diff=compare(original,model,x);parity(model)
    print('RAW181_TRAINED_CACHE_PARITY '+json.dumps(dict(max_logit_diff=diff,optimizer_steps=c['optimizer_steps'])),flush=True)
    cr=calibration_words(cal)
    base=cal_report(models['raw172'],cal,cr)
    control=cal_report(models['raw175_control'],cal,cr)
    sweep={}
    for s in (0.,.125,.25,.5,.75,1.):
        model.set_scale(s)
        rec=cal_report(model,cal,cr);sweep[str(s)]=rec
        print('RAW181_CAL '+json.dumps(dict(scale=s,**compact(rec))),flush=True)
    eligible=[]
    for s,v in sweep.items():
        if float(s)==0.:continue
        if (v['metrics']['bpb']<=base['metrics']['bpb']-.01 and
            v['generation']['repetition']<=base['generation']['repetition']+.015 and
            v['cert']['top1']>=base['cert']['top1']):
            eligible.append(float(s))
    selected=min(eligible,key=lambda s:sweep[str(s)]['event_ce']) if eligible else None
    print('RAW181_SELECT '+json.dumps(dict(selected_scale=selected,base=compact(base),
        matched_control=compact(control),eligible=eligible)),flush=True)
    # Evaluate only fixed full scale and preselected calibration-qualified scale.
    fr=fresh(a.books,dm,rows);wiki=wiki_fixtures(a.wiki)
    variants=[('raw172',models['raw172'],None),('raw175_control',models['raw175_control'],None),
        ('raw175_transport',model,1.)]
    if selected is not None and selected!=1.:variants.append(('calibrated',model,selected))
    report={}
    for name,net,s in variants:
        if s is not None:net.set_scale(s);parity(net)
        dev=dev_report(net,rows,fr)
        rec=evaluate(net,wiki,256,2048);ext=summary(rec);gen=generation(net,wiki)
        report[name]=dict(dev=dev,wiki=ext,wiki_generation=gen,wiki_records=rec,scale=s)
        print('RAW181_RESULT '+json.dumps(dict(model=name,scale=s,dev=compact(dev),wiki=ext,
            wiki_repetition=gen['mean_repetition'])),flush=True)
        for r in dev['generation']['records'][:3]:
            print('RAW181_SAMPLE '+json.dumps(dict(model=name,**r)),flush=True)
        if name!='raw172':
            ci=paired(report['raw172']['wiki_records'],rec)
            report[name]['wiki_paired_ci']=ci
            print('RAW181_EXTERNAL_CI '+json.dumps(dict(model=name,**ci)),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,
        calibration=dict(base=base,control=control,sweep=sweep,selected=selected),
        trained_cache_parity=diff,reports=report,optimizer_steps=c['optimizer_steps'],
        training=False,promotion=False),indent=2,allow_nan=False))
    print('RAW181_FINAL '+json.dumps(dict(selected_scale=selected,training=False,promotion=False)),flush=True)
if __name__=='__main__':main()
