"""Train a causal response field on real instructions, contiguous book text,
and train-only self-generated repetition negatives. Retain all v126 tensors
and optimizer moments, and compare exact rollback and actual raw generation.
"""
import argparse,copy,hashlib,json,re,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field125 import Chat125
from field127 import Chat127
from train115 import digest,values
from train118 import recover_pairs
from train119 import natural,evaluate,generate
from train125 import extractive,extract_eval
from train126 import sample,score,generations,TAGS
from curriculum125 import curriculum125
from curriculum124 import train_words124

def books(root):
    train=[];dev=[];seen=set();sources=[]
    for file in sorted(root.rglob('*.txt')):
        raw=file.read_bytes();sha=hashlib.sha256(raw).hexdigest()
        if sha in seen:continue
        seen.add(sha)
        text=re.sub(r'\s+',' ',raw.decode('utf-8',errors='replace')).strip()
        if len(text)<500 or EOT in text.encode():continue
        identity=file.stem
        key=hashlib.sha256(identity.encode()).hexdigest()
        split='dev' if int(key[:8],16)%10==0 else 'train'
        rr=dev if split=='dev' else train
        count=0
        for m in re.finditer(r'(?<=[.!?])\s+([^.!?]{30,180}[.!?])(?=\s|$)',text):
            if m.start()<180:continue
            before=text[max(0,m.start()-180):m.start()].split(' ',1)[-1].strip()
            p=b'User: Continue this passage.\nContext: '+before.encode()+b'\nAssistant: '
            y=m.group(1).strip().encode()+bytes([EOT])
            if not 40<=len(p)<=320 or len(y)>220 or len(p)+len(y)>512:continue
            rr.append((p,y,identity,'book_continuation'));count+=1
            if count==4:break
        if count:sources.append(dict(book=identity,sha256=sha,split=split,examples=count))
    assert len(train)>500 and len(dev)>50
    assert not {r[2] for r in train}&{r[2] for r in dev}
    return train,dev,sources

def negmask(rows,y,plen):
    # The only supervision on sampled trajectories is rejection of an
    # actually repeated four-byte continuation; no fabricated gold answer.
    mask=torch.zeros_like(y,dtype=torch.bool)
    for i,(_,target,*_) in enumerate(rows):
        seen=set()
        for j in range(3,len(target)):
            gram=target[j-3:j+1]
            if gram in seen:mask[i,int(plen[i])-1+j]=True
            seen.add(gram)
    return mask

@torch.no_grad()
def repetition_probe(net,rows):
    rec=generations(net,rows)
    return dict(n=len(rec),eot=sum(r['eot'] for r in rec),exact=sum(r['exact'] for r in rec),
        mean_repeat=float(np.mean([r['repeated_4gram'] for r in rec])),responses=rec)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=768);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(12701);rng=np.random.default_rng(12702)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    report=json.loads(a.parent_metrics.read_text())
    assert report['report_stage']=='final' and report['parent_sha256']==ck['parent_sha256']
    parent=Chat125().eval().requires_grad_(False);parent.scale125=1.;parent.load_state_dict(ck['chat126'])
    model=Chat127().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat126'],strict=False)
    assert not missing.unexpected_keys and all('127' in n for n in missing.missing_keys)
    params=dict(model.named_parameters())
    groups=[[n for n in params if not any(t in n for t in TAGS+('127',))]]
    groups.extend([[n for n in params if t in n] for t in TAGS])
    opt=torch.optim.AdamW([params[n] for n in groups[0]],lr=.0001)
    for names in groups[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer126']);old=copy.deepcopy(opt.state_dict())
    expected=[ck['core_steps']]+list(ck['inherited_steps'][1:])
    for names,step in zip(groups,expected):
        assert all(int(opt.state[params[n]]['step'])==step for n in names)
    fresh=[p for n,p in params.items() if '127' in n]
    opt.add_param_group({'params':fresh,'lr':.0007,'weight_decay':.01})
    for p in fresh:p.requires_grad_(True)
    train,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['data_sha256']
    bt,bd,sources=books(a.books)
    bookdev=sample(bd,12723,128)
    general=sample(dev,12623,256);nd=natural(dev,12622,128);gen=sample(dev,12624,24)
    nt=natural(train,12721,256)
    panels={k:recover_pairs(v['final']) for k,v in report['reports'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    replay=curriculum125(12711,512,False,heldout,train_words124(train))
    panels['fresh127']=curriculum125(12707,64,True,heldout|values(replay))
    assert not values(replay)&(heldout|values(panels['fresh127']))
    with torch.no_grad():
        x,y,p=batch(general[:4]+list(replay[0]))
        assert torch.equal(model(x,p),parent(x,p))
    model.scale127=1.
    before={'single':score(parent,general),'multi':score(parent,nd),'books':score(parent,bookdev)}
    print('GENERAL127_DATA '+json.dumps(dict(human_train=len(train),book_train=len(bt),book_dev=len(bd),
        train_books=len({r[2] for r in bt}),dev_books=len({r[2] for r in bd}),replay_pairs=len(replay))),flush=True)
    print('GENERAL127_BASE '+json.dumps(before),flush=True)
    bad=[]
    with torch.no_grad():
        for p,y,key,cat in sample(train,12725,96):
            raw,_=generate(parent,p,96)
            raw=raw.removesuffix(bytes([EOT]))
            grams=[raw[j:j+4] for j in range(max(0,len(raw)-3))]
            if grams and len(grams)>len(set(grams)):bad.append((p,raw,key,cat))
    assert bad
    print('GENERAL127_ONPOLICY '+json.dumps(dict(negative_sequences=len(bad))),flush=True)
    trace=[]
    for i in range(a.steps):
        rr=[train[j] for j in rng.integers(len(train),size=4)]
        rr += [nt[int(rng.integers(len(nt)))]]
        rr += [bt[j] for j in rng.integers(len(bt),size=3)]
        rr += list(replay[int(rng.integers(len(replay)))])
        x,y,p=batch(rr)
        with torch.no_grad():base=parent(x,p)
        z=model.residual127(x,base)
        mask=y>=0;replaymask=mask.clone();replaymask[:-2]=False
        ce=F.cross_entropy(z[mask],y[mask])
        retain=F.kl_div(z[replaymask].double().log_softmax(-1),base[replaymask].double().softmax(-1),reduction='batchmean')
        br=[bad[j] for j in rng.integers(len(bad),size=2)]
        bx,by,bp=batch(br);bm=negmask(br,by,bp)
        with torch.no_grad():bb=parent(bx,bp)
        bz=model.residual127(bx,bb)
        repeat=bz[bm].softmax(-1).gather(-1,by[bm][:,None]).clamp(max=1-1e-6)
        ul=-torch.log1p(-repeat).mean()
        loss=ce+1.5*retain+.25*ul
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh,1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%64==0 or i+1==a.steps:
            rec=dict(step=i+1,ce=float(ce.detach()),retain=float(retain.detach()),unlikelihood=float(ul.detach()))
            trace.append(rec);print('GENERAL127_TRACE '+json.dumps(rec),flush=True)
    model.eval().requires_grad_(False);final=opt.state_dict()
    assert final['param_groups'][:17]==old['param_groups']
    for n,w in parent.state_dict().items():assert torch.equal(w,model.state_dict()[n])
    for pid,st in old['state'].items():
        for k,v in st.items():
            w=final['state'][pid][k];assert torch.equal(v,w) if torch.is_tensor(v) else v==w
    assert all(int(opt.state[p]['step'])==a.steps for p in fresh)
    with torch.no_grad():
        for row in general[:4]+nd[:4]+bookdev[:4]+list(replay[0]):
            x,y,p=batch([row]);z=model(x,p);law=z.double().softmax(-1)
            st,an,q=model.prefill(row[0])
            for j,b in enumerate(row[1]):
                np.testing.assert_allclose(q,law[0,len(row[0])-1+j].numpy(),rtol=2e-4,atol=2e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
            changed=x.clone();cut=min(x.shape[1],len(row[0])+2);changed[:,cut:]=201
            torch.testing.assert_close(model(changed,p)[:,:cut],z[:,:cut],rtol=2e-4,atol=2e-5)
            model.scale127=0.;assert torch.equal(model(x,p),parent(x,p));model.scale127=1.
    after={'single':score(model,general),'multi':score(model,nd),'books':score(model,bookdev)}
    print('GENERAL127_DEV '+json.dumps(after),flush=True)
    reports={}
    for label,rr in panels.items():
        b=report['reports'][label]['final'] if label in report['reports'] else evaluate(parent,rr)
        f=evaluate(model,rr);reports[label]=dict(baseline=b,final=f)
        print('GENERAL127_REPLAY '+json.dumps(dict(panel=label,baseline=b['overall'],final=f['overall'])),flush=True)
    raw={k:dict(baseline=repetition_probe(parent,rr),final=repetition_probe(model,rr)) for k,rr in
        [('human',gen),('book',sample(bd,12724,24))]}
    for k,v in raw.items():
        print('GENERAL127_GENERATION_SUMMARY '+json.dumps(dict(panel=k,**{j:{n:x for n,x in d.items() if n!='responses'} for j,d in v.items()})),flush=True)
        for i,(b,f) in enumerate(zip(v['baseline']['responses'],v['final']['responses'])):
            print('GENERAL127_GENERATION '+json.dumps(dict(panel=k,i=i,prompt=f['prompt'],reference=f['reference'],baseline=b['response'],final=f['response'],eot=f['eot'])),flush=True)
    ext={'baseline':extract_eval(parent,extractive(dev)[:64]),'final':extract_eval(model,extractive(dev)[:64])}
    checks={k:after[k]['overall']['bpb']<=before[k]['overall']['bpb']+1e-5 for k in before}
    checks.update({k:v['final']['overall']['exact']>=max(v['baseline']['overall']['exact'],report['reports'].get(k,{}).get('baseline',{}).get('overall',{}).get('exact',0)) for k,v in reports.items()})
    checks.update({k+'_repetition':v['final']['mean_repeat']<=v['baseline']['mean_repeat'] for k,v in raw.items()})
    checks.update(extractive=ext['final']['exact']>=ext['baseline']['exact'],causal_rollout=True,optimizer_history=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(ck);payload.update(chat127=model.state_dict(),optimizer127=final,architecture='Chat127',
        parent_sha256=sha,additional_steps=a.steps,inherited_steps=expected,scale127=1.)
    del payload['chat126'],payload['optimizer126']
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(report_stage='final',parent_sha256=sha,manifest=manifest,books=sources,
        trace=trace,general=dict(baseline=before,final=after),reports=reports,extractive=ext,
        raw_generation=raw,checks=checks,optimizer_groups=len(opt.param_groups),promotion=False),indent=2,allow_nan=False))
    print('GENERAL127_FINAL '+json.dumps(dict(checks=checks,groups=len(opt.param_groups),params=sum(p.numel() for p in fresh))),flush=True)
if __name__=='__main__':main()
