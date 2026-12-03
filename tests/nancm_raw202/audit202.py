"""Raw202 frozen oracle audit: upper limits of Raw201's mixture family.
Oracle gates read the true target ONLY for diagnostic bounds, never for
inference or model selection. No weights or optimizer states are changed."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from audit200 import extract,ci
from audit201 import MixtureTransport
from audit128 import fixtures
from audit129 import corpus
from audit133 import Lexicon
from audit146 import TEST_SHA
from audit175 import Trie
from audit176 import book_panel,external_panel,targets
from audit178 import CachedTransport
from train115 import digest

def rank_feasible(p,q,y,cap):
    # A gold word can share first place iff all linear inequalities
    # p_gold-p_j + g*((q_gold-q_j)-(p_gold-p_j)) >= 0 intersect.
    a=p.gather(1,y[:,None])-p
    b=q.gather(1,y[:,None])-q-a
    ratio=-a/torch.where(b==0,torch.ones_like(b),b)
    lo=torch.where(b>0,ratio,-torch.inf).amax(1).clamp_min(0)
    hi=torch.minimum(torch.where(b<0,ratio,torch.inf).amin(1),cap)
    impossible=((b==0)&(a<0)).any(1)
    return (lo<=hi)&~impossible

def test():
    p=torch.tensor([[.4,.35,.25],[.8,.1,.1],[.6,.3,.1]],dtype=torch.float64)
    q=torch.tensor([[.1,.8,.1],[.7,.2,.1],[.1,.8,.1]],dtype=torch.float64)
    y=torch.tensor([1,1,1])
    cap=torch.tensor([.5,.5,0.],dtype=torch.float64)
    assert rank_feasible(p,q,y,cap).tolist()==[True,False,False]
    # Feasibility must also detect an interior-only winner.
    p=torch.tensor([[.52,.43,.05]],dtype=torch.float64)
    q=torch.tensor([[.05,.43,.52]],dtype=torch.float64)
    assert rank_feasible(p,q,torch.tensor([1]),torch.tensor([1.])).item()
    print('RAW202_TEST '+json.dumps(dict(linear_rank_feasibility=True,interior_winner=True,zero_cap=True)),flush=True)

@torch.no_grad()
def score(model,data):
    h=data['h'];gold=data['gold'];records=data['records'];out=[]
    for k in range(0,len(h),128):
        s=slice(k,k+128);x=h[s];y=gold[s]
        p=data['base'][s].double().softmax(-1)
        l,f=model.residual193.decompose(x)
        q=(f if model.full201 else l).double().softmax(-1)
        mixture,g=model.mixture201(p,x)
        g=g.flatten()
        cap=.5*x[:,-2:].ne(0).any(1).double()
        row=torch.arange(len(y));pg=p[row,y];qg=q[row,y]
        # Complete-word probability is affine in mixture weight because
        # both the known mass and the spelling escape branch are fixed.
        alpha=data['known'][s].double()
        esc=data['escape'][s].double()
        def nll(v):
            return -torch.logaddexp(alpha+v.clamp_min(1e-300).log(),esc)
        native=nll(pg)
        actual=nll(mixture[row,y])
        static=nll(pg+cap*(qg-pg))
        oracle=nll(pg+cap*(qg-pg).clamp_min(0))
        assert (oracle<=actual+1e-10).all() and (oracle<=native+1e-10).all()
        possible=rank_feasible(p,q,y,cap)
        head=p.argmax(1)==y
        assert (possible|~head).all()
        out.append(torch.stack((native,actual,static,oracle,g,
            (qg>pg).double(),head.double(),(mixture.argmax(1)==y).double(),
            possible.double(),(q.argmax(1)==y).double()),1))
    return torch.cat(out).numpy()

def summary(v,rec):
    a=v.mean(0);groups=[r['group'] for r in rec]
    return dict(n=len(v),native_ce=a[0],learned_ce=a[1],fixed_half_ce=a[2],oracle_ce=a[3],
        learned_gain=a[0]-a[1],learned_ci=ci(v[:,0]-v[:,1],groups),
        oracle_gain=a[0]-a[3],oracle_ci=ci(v[:,0]-v[:,3],groups),
        mean_gate=a[4],expert_gold_mass_win=a[5],native_head1=a[6],learned_head1=a[7],
        oracle_head1_upper=a[8],expert_head1=a[9],
        head1_rescue_count=int(((v[:,6]==0)&(v[:,8]==1)).sum()))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','expert','router','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);test()
    sha,esha,rsha=map(digest,(a.parent,a.expert,a.router))
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    ep=torch.load(a.expert,map_location='cpu',weights_only=True)
    rp=torch.load(a.router,map_location='cpu',weights_only=True)
    assert ep['architecture']=='Raw199ConditionalInformation' and ep['completed_steps']==2048
    assert rp['architecture']=='Raw201BoundedMixture' and rp['completed_steps']==512
    assert ep['identity']['parent_sha256']==rp['identity']['parent_sha256']==sha
    assert rp['identity']['prior_sha256']==esha and digest(a.wiki)==TEST_SHA
    chunks,_,tm=corpus(a.books,6000000);_,dm=fixtures(a.books)
    assert not {r['sha256'] for r in tm+ep['identity']['train_manifest']}&{r['sha256'] for r in dm}
    assert ep['identity']['train_manifest']==rp['identity']['train_manifest']
    lex=Lexicon(chunks);assert lex.words==ep['identity']['words']==rp['identity']['words']==ck['native158']['words']
    trie=Trie(lex.words);state=ck['native189']['variants']['spelling']['state']
    parent=CachedTransport(len(lex.words),trie);parent.load_state_dict(state);parent.eval().requires_grad_(False)
    models={}
    for name,full in [('local',False),('full',True)]:
        m=MixtureTransport(len(lex.words),trie,full)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith(('residual193.','router201.')) for k in missing.missing_keys)
        m.residual193.load_state_dict(ep['variants']['ordered']['residual'])
        m.router201.load_state_dict(rp['variants'][name]['router'])
        m.scale191=1.;m.eval().requires_grad_(False);models[name]=m
    report={}
    for domain,rows in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        data=extract(parent,models['full'],rows,targets(rows,lex));rec=data['records']
        panel={}
        for name,m in models.items():
            v=score(m,data);r={'all':summary(v,rec)}
            for key,values in [('occurrence',['absent','recent','remote_only']),('length',['1-3','4-6','7-20'])]:
                for value in values:
                    ix=[i for i,q in enumerate(rec) if q[key]==value]
                    if ix:r[key+'_'+value]=summary(v[ix],[rec[i] for i in ix])
            panel[name]=r
            print('RAW202_ORACLE '+json.dumps(dict(domain=domain,model=name,**r),allow_nan=False),flush=True)
        report[domain]=panel
    assert (sha,esha,rsha)==tuple(map(digest,(a.parent,a.expert,a.router)))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,expert_sha256=esha,router_sha256=rsha,report=report,
        training=False,promotion=False,oracle_is_diagnostic_only=True),indent=2,allow_nan=False))
    print('RAW202_FINAL '+json.dumps(dict(training=False,promotion=False,oracle_is_diagnostic_only=True)),flush=True)
if __name__=='__main__':main()
