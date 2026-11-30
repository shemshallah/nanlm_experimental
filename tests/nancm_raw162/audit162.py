"""Raw162: isolate and train address/value representation bottlenecks.
Continue the exact Raw161 ring checkpoint with no new inference parameters.
Oracle interventions are evaluation-only, never used for reported native
generation or model selection. Direct write supervision reads only completed
past words. Null supervision teaches abstention when no literal target is
stored. Freeze every inherited Raw158 parameter; resume ring AdamW.
"""
import argparse,json,math,hashlib,re,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures,run
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import D,Signed,sample,word_panel,audit,stochastic
from audit157 import parity
from audit158 import Predictive,event_check
from audit161 import Ring,N,K,V,labels,diagnostic
from train126 import score
from train115 import digest

class SupervisedRing(Predictive):
    def __init__(self,nwords):
        super().__init__(nwords)
        self.key161=nn.Sequential(nn.Linear(D,D),nn.GELU(),nn.Linear(D,K))
        self.value161=nn.Linear(D,V)
        self.read161=nn.Linear(V,D,bias=False)
        self.signed161=Signed(D)
        self.gate161=nn.Linear(2*D,D)
        self.out161=nn.Linear(D,D,bias=False)
        self.null161=nn.Parameter(torch.tensor(0.))
        self.temp161=nn.Parameter(torch.tensor(2.5))
        nn.init.zeros_(self.out161.weight)
        self.enabled161=True
        self.mode161='correct'
        self.oracle162=None
        self.capture162=False
        self.writes162=None
    def features(self,x,state=None,remote=True):
        B,T=x.shape
        old=None if state is None else state[:8]
        if state is None:
            prev=torch.full((B,1),256,dtype=torch.long,device=x.device)
            hold=self.emb.weight.new_zeros(B,K)
            hv=torch.zeros(B,dtype=torch.bool,device=x.device)
            bk=self.emb.weight.new_zeros(B,N,K)
            bv=self.emb.weight.new_zeros(B,N,V)
            bm=torch.zeros(B,N,dtype=torch.bool,device=x.device)
        else:
            prev=state[0];hold,hv,bk,bv,bm=state[8:]
        z,old=super().encode(x,old,remote)
        non=~self.letters[x]
        prior=torch.cat((prev,x[:,:-1]),1)
        event=self.letters[prior]&non
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        address=F.normalize(self.key161(z),dim=-1,eps=1e-6)
        boundary=torch.where(non,ix,0).cummax(1).values
        before=torch.cat((torch.zeros_like(boundary[:,:1]),boundary[:,:-1]),1)
        allkeys=torch.cat((hold[:,None],address),1)
        q=allkeys.gather(1,boundary[...,None].expand(B,T,K))
        written=allkeys.gather(1,before[...,None].expand(B,T,K))
        qvalid=(boundary>0)|hv[:,None]
        wvalid=(before>0)|hv[:,None]
        # Compact event writes without target bytes or a Python time loop.
        ordered=torch.where(event,ix-1,T).sort(1).values
        safe=ordered.clamp_max(T-1)
        nk=written.gather(1,safe[...,None].expand(B,T,K))
        values_full=self.value161(z).tanh()
        if self.capture162:self.writes162=values_full
        nv=values_full.gather(1,safe[...,None].expand(B,T,V))
        nm=(ordered<T)&wvalid.gather(1,safe)
        keys=torch.cat((bk,nk),1);values=torch.cat((bv,nv),1);valid=torch.cat((bm,nm),1)
        count=event.long().cumsum(1)
        slots=count[...,None]+torch.arange(N,device=x.device)[None,None]
        batch=torch.arange(B,device=x.device)[:,None,None]
        ak=keys[batch,slots];av=values[batch,slots];am=valid[batch,slots]
        if self.mode161=='wrong':q=q.roll(1,0)
        logits=torch.einsum('btk,btnk->btn',q,ak)*self.temp161.exp().clamp(1.,50.)
        logits=logits.masked_fill(~(am&qvalid[...,None]),-1e9)
        logp=torch.cat((logits,self.null161.expand(B,T,1)),2).log_softmax(-1)
        weight=logp[...,:N].exp()
        if self.mode161=='zero':weight=torch.zeros_like(weight)
        if self.oracle162 is not None:
            positive=self.oracle162
            assert positive.shape==weight.shape
            assert not (positive & ~am).any(), 'oracle label points at invalid memory slot'
            weight=torch.where(positive.any(-1,keepdim=True),positive.to(weight.dtype)/positive.sum(-1,keepdim=True).clamp_min(1),weight)
        read=torch.einsum('btn,btnv->btv',weight,av)
        r=self.signed161(self.read161(read))
        g=self.gate161(torch.cat((z,r),-1)).sigmoid()
        out=z+self.out161(g*r) if self.enabled161 else z
        last=slots[:,-1];bi=torch.arange(B,device=x.device)[:,None]
        st=(*old,allkeys.gather(1,boundary[:,-1:,None].expand(B,1,K))[:,0],
            qvalid[:,-1],keys[bi,last],values[bi,last],valid[bi,last])
        return out,st,r,logp
    def encode(self,x,state=None,remote=True):
        z,st,_,_=self.features(x,state,remote)
        return z,st


def targets(x,y,lex):
    B,T=x.shape
    written=torch.full((B,T),-100,dtype=torch.long)
    absent=torch.zeros(B,T,dtype=torch.bool)
    for i in range(B):
        raw=bytes(x[i].tolist()+[int(y[i,-1])]);seq=list(WORD.finditer(raw))
        for j,m in enumerate(seq):
            word=m.group();ident=lex.ids.get(word,0)
            if 0<m.start() and m.end()<T and ident:written[i,m.end()]=ident
            at=m.start()-1
            if 0<=at<T and m.end()<len(raw) and j>=2:
                absent[i,at]=not any(v.group()==word for v in seq[max(0,j-N):j])
    return written,absent

def objective(net,x,y,w,lex):
    net.capture162=True
    z,_,r,lp=net.features(x)
    writes=net.writes162;net.writes162=None;net.capture162=False
    bc=F.cross_entropy(net.byte(z).transpose(1,2),y)
    m=w>=0;wc=F.cross_entropy(net.wordhead(z[m]),w[m])
    pos,gold=labels(x,y,lex);active=gold>=0
    if active.any():
        addr=-torch.logsumexp(lp[active][:,:N].masked_fill(~pos[active],-1e9),-1).mean()
        retrieval=F.cross_entropy(net.wordhead(r[active]),gold[active])
    else:addr=lp.sum()*0.;retrieval=r.sum()*0.
    written,absent=targets(x,y,lex);wm=written>=0
    # Reconstruct completed words from the vector actually stored in memory.
    # Train every stored value rather than only rare successful retrievals.
    vr=net.signed161(net.read161(writes[wm]))
    value=F.cross_entropy(net.wordhead(vr),written[wm]) if wm.any() else writes.sum()*0.
    null=-lp[absent][:,-1].mean() if absent.any() else lp.sum()*0.
    loss=bc+.35*wc+.35*addr+.15*retrieval+.25*value+.04*null
    return loss,dict(byte=float(bc.detach()),word=float(wc.detach()),address=float(addr.detach()),
        retrieved=float(retrieval.detach()),stored_value=float(value.detach()),null=float(null.detach()),
        events=int(active.sum()),writes=int(wm.sum()))

@torch.no_grad()
def oracle_panel(net,root,dm,lex):
    names={v['book']:v for v in dm};seq=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        r=names.pop(f.stem);raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==r['sha256']
        raw=re.sub(rb'\s+',b' ',raw)
        if len(raw)<1537:continue
        rng=np.random.default_rng(int(r['sha256'][16:24],16)^16203)
        for _ in range(6):
            at=int(rng.integers(0,len(raw)-1537+1));seq.append(raw[at:at+1537])
    assert not names and len(seq)>100
    x=torch.tensor([list(v) for v in seq]);out={}
    for mode in ('native','wrong','zero','oracle'):
        n=addr1=addr5=rv1=rv5=full1=full5=byte1=0;rn=fn=bn=0.;wn=w1=w5=0;wce=0.
        for b in x.split(4):
            a=b[:,:-1];y=b[:,1:];p,g=labels(a,y,lex);active=g>=0
            net.mode161=mode if mode in ('wrong','zero') else 'correct'
            net.oracle162=p if mode=='oracle' else None
            net.capture162=True
            try:
                z,_,r,lp=net.features(a)
                writes=net.writes162
            finally:
                net.oracle162=None;net.capture162=False;net.writes162=None
            written,_=targets(a,y,lex);wm=written>=0
            if wm.any():
                pred=net.wordhead(net.signed161(net.read161(writes[wm])))
                gwrite=written[wm];rk=pred[:,1:].topk(5).indices+1
                wn+=len(gwrite);w1+=int((rk[:,0]==gwrite).sum());w5+=int((rk==gwrite[:,None]).any(-1).sum())
                wce+=float(F.cross_entropy(pred,gwrite,reduction='sum'))
            if not active.any():continue
            g=g[active];n+=len(g)
            ix=lp[active].topk(5).indices
            hits=F.pad(p[active],(0,1),value=False).gather(1,ix)
            addr1+=int(hits[:,0].sum());addr5+=int(hits.any(-1).sum())
            for v,is_read in ((net.wordhead(r[active]),True),(net.wordhead(z[active]),False)):
                ranks=v[:,1:].topk(5).indices+1
                one=int((ranks[:,0]==g).sum());five=int((ranks==g[:,None]).any(-1).sum())
                ce=float(F.cross_entropy(v,g,reduction='sum'))
                if is_read:rv1+=one;rv5+=five;rn+=ce
                else:full1+=one;full5+=five;fn+=ce
            by=net.byte(z[active]);gy=y[active]
            byte1+=int((by.argmax(-1)==gy).sum());bn+=float(F.cross_entropy(by,gy,reduction='sum'))
        out[mode]=dict(events=n,address_top1=addr1,address_top5=addr5,read_top1=rv1,read_top5=rv5,
            read_ce=rn/max(1,n),integrated_top1=full1,integrated_top5=full5,integrated_ce=fn/max(1,n),
            first_byte_top1=byte1,first_byte_bpb=bn/max(1,n)/math.log(2),
            stored_events=wn,stored_top1=w1,stored_top5=w5,stored_ce=wce/max(1,wn))
        print('RAW162_ORACLE '+json.dumps(dict(mode=mode,**out[mode])),flush=True)
    net.mode161='correct';assert out['native']['events']>100
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16200);rng=np.random.default_rng(16202)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw161Candidate'
    nc=ck['native158'];rc=ck['ring161']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    full=dict(nc['state'],**rc['state'])
    original=Ring(len(lex.words)).eval().requires_grad_(False);original.load_state_dict(full)
    net=SupervisedRing(len(lex.words));net.load_state_dict(full)
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():assert torch.equal(net(x),original(x))
    parity(net)
    for name,p in net.named_parameters():p.requires_grad_('161' in name)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.001);opt.load_state_dict(rc['optimizer'])
    assert all(int(opt.state[p]['step'])==rc['steps'] for p in params)
    opt.param_groups[0]['lr']=.0006
    source=[c for c in more if len(c)>2305];assert source
    # Report the inherited oracle decomposition before changing any weights.
    before=oracle_panel(net,a.books,dm,lex)
    trace=[];tokens=hits=writes=0;t0=time.perf_counter()
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,1024 if i%4==0 else 512)
        loss,r=objective(net,x,y,w,lex)
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        hits+=r['events'];writes+=r['writes'];tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            r.update(step=i+1,tokens=tokens,address_events=hits,stored_events=writes,
                bytes_per_second=tokens/(time.perf_counter()-t0))
            trace.append(r);print('RAW162_TRACE '+json.dumps(r),flush=True)
    assert all(int(opt.state[p]['step'])==rc['steps']+a.steps for p in params)
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in nc['state'].items())
    net.eval().requires_grad_(False);parity(net);event_check(net,source,lex,rng)
    after=oracle_panel(net,a.books,dm,lex)
    fr=fresh(a.books,dm,rows);results={}
    for name,m in [('raw161',original),('supervised162',net)]:
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        samples=stochastic(m,rows)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,samples=samples)
        print('RAW162_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte)),flush=True)
        for v in samples[:3]:print('RAW162_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw162Candidate',parent_sha256=sha,promotion=False,
        ring162=dict(state={k:v for k,v in net.state_dict().items() if '161' in k},
            optimizer=opt.state_dict(),steps=rc['steps']+a.steps))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,before=before,after=after,trace=trace,results=results,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        frozen_parent_exact=True,promotion=False),indent=2,allow_nan=False))
    print('RAW162_FINAL '+json.dumps(dict(steps=a.steps,optimizer_steps=rc['steps']+a.steps,
        address_events=hits,stored_events=writes,tokens=tokens,promotion=False)),flush=True)
if __name__=='__main__':main()
