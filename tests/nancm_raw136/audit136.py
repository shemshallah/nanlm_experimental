"""Raw136: read-only chat transport audit against the verified Raw134 package.
Does not branch the training lineage. Calibrate word feedback on Dolly TRAIN
and separate synthetic TRAIN pairs. No DEV fitting. Preserve EOT probability
and attenuate feedback when inherited confidence is high. Raw law is unchanged.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from field96 import EOT,batch,load_data
from field127 import Chat127
from audit128 import fixtures
from audit129 import corpus,Suffix
from audit130 import Gate,Unified
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix
from audit134 import Field134
from train115 import digest,values
from train118 import recover_pairs
from train119 import natural,evaluate
from train126 import sample,score,generations
from curriculum125 import curriculum125
from curriculum124 import train_words124

class ChatTransport(NeuralMix):
    def __init__(self,base,expert,gate,words,w131,learned,weight,strength=0.,power=2):
        super().__init__(base,expert,gate,words,w131,learned,weight)
        self.strength=strength;self.power=power
    def proposal(self,p,raw):
        w,ok=self.words.law(raw,p)
        if not ok:w=p
        w=(1-self.weight)*p+self.weight*w
        n=self.learned.law(raw,w)
        q=(1-self.neural_weight)*w+self.neural_weight*n
        # Preserve the termination hazard exactly; distribute remaining mass
        # proportionally across the non-EOT symbols.
        q=q.copy();q[EOT]=0.
        q*= (1.-p[EOT])/max(q.sum(),1e-300);q[EOT]=p[EOT]
        return q
    def law(self,q0,q1,prompt,history):
        if not prompt.startswith(b'User: '):
            return super().law(q0,q1,prompt,history)
        p=Unified.law(self,q0,q1,prompt,history)
        if not self.enabled or self.strength==0.:return p
        q=self.proposal(p,prompt+history)
        w=self.strength*(1.-p.max())**self.power
        return (1-w)*p+w*q

@torch.no_grad()
def calibration_arrays(model,rows):
    ps=[];qs=[];ys=[]
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,n=batch(rr)
        _,q0,q1=model.distributions(x,n)
        for k,(p,t,*_) in enumerate(rr):
            for j,b in enumerate(t):
                h=t[:j];v=Unified.law(model,q0[k,len(p)-1+j],q1[k,len(p)-1+j],p,h)
                w=model.proposal(v,p+h)
                assert abs(v.sum()-1)<1e-6 and abs(w.sum()-1)<1e-6
                assert abs(v[EOT]-w[EOT])<1e-12
                ps.append(v);qs.append(w);ys.append(b)
    return np.asarray(ps),np.asarray(qs),np.asarray(ys,dtype=np.int64)

def calibration(model,human,replay):
    hp,hq,hy=calibration_arrays(model,human)
    rp,rq,ry=calibration_arrays(model,replay)
    grid=[]
    for power in (0,1,2,4):
        for strength in (0.,.1,.2,.35,.5,.75,1.):
            def metrics(p,q,y):
                w=strength*(1-p.max(-1,keepdims=True))**power
                z=(1-w)*p+w*q
                nll=-np.log2(z[np.arange(len(y)),y].clip(1e-300)).mean()
                kl=np.sum(p*np.log((p.clip(1e-300)/z.clip(1e-300))),axis=-1).mean()
                return float(nll),float(kl),int((z.argmax(-1)==y).sum())
            hb,hkl,ht=metrics(hp,hq,hy);rb,rkl,rt=metrics(rp,rq,ry)
            grid.append(dict(power=power,strength=strength,human_bpb=hb,replay_bpb=rb,
                replay_kl=rkl,human_top1=ht,replay_top1=rt))
    base=grid[0]
    valid=[r for r in grid if r['replay_top1']>=base['replay_top1'] and r['replay_bpb']<=base['replay_bpb']+.002]
    best=min(valid,key=lambda r:(r['human_bpb']+2*r['replay_kl'],r['strength'],r['power']))
    print('RAW136_CAL '+json.dumps(dict(human_bytes=len(hy),replay_bytes=len(ry),baseline=base,selected=best,grid=grid)),flush=True)
    return best,grid

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','replay-report','data','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    wc=ck['word_checkpoint'];assert ck['architecture'] in ('Raw134','Raw135')
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    expert=Suffix(chunks);words=ContextWords(chunks);lex=Lexicon(chunks)
    assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    field=Field134(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
    field.load_state_dict(wc['field134']);field.scale134=1.
    learn=NeuralWords(lex,field)
    base=NeuralMix(net,expert,gate,words,wc['weight131'],learn,wc['weight134'])
    model=ChatTransport(net,expert,gate,words,wc['weight131'],learn,wc['weight134'])
    train,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['chat_checkpoint']['data_sha256']
    report=json.loads(a.replay_report.read_text())
    panels={k:recover_pairs(v['final']) for k,v in report['relational'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    replay=curriculum125(13611,128,False,heldout,train_words124(train))
    assert not values(replay)&heldout
    human=sample(train,13621,96)+natural(train,13622,48)
    selected,grid=calibration(model,human,[r for pair in replay for r in pair])
    model.strength=selected['strength'];model.power=selected['power']
    general=sample(dev,12623,256);nd=natural(dev,12622,128);gen=sample(dev,12624,24)
    with torch.no_grad():
        for p,t,*_ in general[:8]:
            x,y,n=batch([(p,t[:24],'','')])
            model.strength=0.;assert torch.equal(model(x,n),base(x,n));model.strength=selected['strength']
            law=model(x,n).double().softmax(-1);parent=base(x,n).double().softmax(-1)
            st,an,q=model.prefill(p)
            for j,b in enumerate(t[:24]):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert abs(q.sum()-1)<1e-6 and abs(q[EOT]-float(parent[0,len(p)-1+j,EOT]))<3e-6
                st,q=model.advance(st,an,b)
        for r in rows[:8]:
            x,y,n=batch([(r['context'],r['target'][:24],'','')]);assert torch.equal(model(x,n),base(x,n))
    print('RAW136_PARITY '+json.dumps(dict(rollback=True,raw_exact=True,chat_rollout=True,eot_preserved=True)),flush=True)
    results={}
    for label,m in [('inherited',base),('chat136',model)]:
        result=dict(single=score(m,general),multi=score(m,nd),generation=generations(m,gen))
        results[label]=result
        g=result['generation']
        print('RAW136_HUMAN '+json.dumps(dict(label=label,single=result['single']['overall'],multi=result['multi']['overall'],
            eot=sum(r['eot'] for r in g),exact=sum(r['exact'] for r in g),
            repeat=float(np.mean([r['repeated_4gram'] for r in g])))),flush=True)
        for r in g[:8]:print('RAW136_GENERATION '+json.dumps(dict(label=label,**r)),flush=True)
    rel={}
    for name,pairs in panels.items():
        b=evaluate(base,pairs);f=evaluate(model,pairs)
        rel[name]=dict(baseline=b,final=f)
        print('RAW136_REPLAY '+json.dumps(dict(panel=name,baseline=b['overall'],final=f['overall'])),flush=True)
    checks=dict(single=results['chat136']['single']['overall']['bpb']<=results['inherited']['single']['overall']['bpb'],
        multi=results['chat136']['multi']['overall']['bpb']<=results['inherited']['multi']['overall']['bpb'],
        relational=all(v['final']['overall']['exact']>=v['baseline']['overall']['exact'] for v in rel.values()),
        repetition=np.mean([r['repeated_4gram'] for r in results['chat136']['generation']])<=np.mean([r['repeated_4gram'] for r in results['inherited']['generation']]),
        nonzero=selected['strength']>0)
    checks={k:bool(v) for k,v in checks.items()}
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,selected=selected,grid=grid,results=results,relational=rel,
        checks=checks,raw_exact=True,chat_rollout=True,eot_preserved=True,promotion=False),indent=2,allow_nan=False))
    print('RAW136_FINAL '+json.dumps(checks),flush=True)
if __name__=='__main__':main()
