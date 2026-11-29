"""Train v118 lexical-relational coupling from exact v117. Source address,
first-byte and continuation losses share one position posterior. All ten
inherited optimizer groups and parameter tensors remain frozen."""
import argparse,copy,json,hashlib,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import batch,EOT,load_data
from field116 import Chat116
from field117 import Chat117
from field118 import Chat118,lexical118
from field116 import question_mask116
from train117 import vary
from train115 import digest,values
from curriculum116 import pairs116
from query112 import query_pairs
from memory111 import inspect,build_pairs

def recover_pairs(panel):
    rows=[]
    for r in panel['responses']:
        p=r['prompt'].encode();y=r['target'].encode()+bytes([EOT])
        rows.append((p,y,hashlib.sha256(p).hexdigest(),r.get('category','memory')))
    return list(zip(rows[::2],rows[1::2]))

@torch.no_grad()
def first_cache(parent,pairs):
    rows=[(r,o) for a,b in pairs for r,o in ((a,b),(b,a))]
    maxp=max(len(r[0]) for r,_ in rows)
    accum={k:[] for k in ('keys','valid','mask','ids','addr','base','b','src','g','corr','target','wrong','pos','negpos')}
    for i in range(0,len(rows),8):
        part=rows[i:i+8];rr=[r for r,o in part]
        x,y,p=batch(rr);h,_=parent.gru(parent.embed(x));ix=torch.arange(len(rr));anchor=h[ix,p-1];step=anchor[:,None]
        mem=parent.memory(h,x,p);mask=question_mask116(mem)
        assert len(mem)==7 and (mem[5][2]==1).all()
        assert torch.equal(mask,mem[6])
        consumed=x[ix,p-1][:,None]
        base,b,src,g,_=parent.components106(step,step,consumed,anchor,mem,torch.zeros_like(consumed,dtype=torch.bool))
        addr=parent.address103(step,anchor,mem[:6]).squeeze(1)
        corr=parent.correction100((.25*parent.initial100(anchor)).transpose(0,1),anchor)
        n=mem[4].shape[1];pad=maxp-n
        pack={'keys':F.pad(mem[4],(0,0,0,pad)), 'valid':F.pad(mem[3],(0,pad),value=False),
              'mask':F.pad(mask,(0,pad),value=False),'ids':F.pad(mem[2],(0,pad)),
              'addr':torch.cat((F.pad(addr[:,:-1],(0,pad),value=-torch.inf),addr[:,-1:]),-1),
              'base':base.squeeze(1),'b':b.squeeze(1),'src':src.squeeze(1),'g':g.squeeze(1),'corr':corr.squeeze(1),
              'target':torch.tensor([r[1][0] for r,o in part]),'wrong':torch.tensor([o[1][0] for r,o in part]),
              'pos':torch.tensor([r[0].find(r[1][:-1]) for r,o in part]),
              'negpos':torch.tensor([r[0].find(o[1][:-1]) for r,o in part])}
        assert (pack['pos']>=0).all() and (pack['negpos']>=0).all()
        for k,v in pack.items():accum[k].append(v.detach())
    return {k:torch.cat(v,0) for k,v in accum.items()}

@torch.no_grad()
def cache(parent,pairs):
    pack=first_cache(parent,pairs)
    olddelta=[];lex=[]
    for i in range(0,len(pack['ids']),8):
        s=slice(i,i+8)
        olddelta.append(parent.delta116(pack['keys'][s],pack['valid'][s],pack['mask'][s]))
        lex.append(lexical118(pack['ids'][s],pack['valid'][s],pack['mask'][s]))
    pack['olddelta']=torch.cat(olddelta)
    pack['lex']=torch.cat(lex)
    rows=[r for pair in pairs for r in pair]
    horizon=max(len(r[1])-1 for r in rows)
    result={k:[] for k in ('next_h','next_q','next_y','consumed')}
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,p=batch(rr);h,_=parent.gru(parent.embed(x))
        # The inherited pre-trajectory law, not a second application of v117.
        law=Chat116.forward(parent,x,p).double().softmax(-1)
        at=p[:,None]+torch.arange(horizon)[None]
        ok=at<x.shape[1];at=at.clamp_max(x.shape[1]-1)
        ix=torch.arange(len(rr))[:,None]
        target=y[ix,at].masked_fill(~ok,-100)
        for k,v in [('next_h',h[ix,at]),('next_q',law[ix,at]),('next_y',target),('consumed',x[ix,at])]:
            result[k].append(v)
    pack.update({k:torch.cat(v,0) for k,v in result.items()})
    return pack

def prediction(model,pack,ix,continuation=True):
    v={k:t[ix] for k,t in pack.items()}
    delta=model.residual118(v['keys'],v['ids'],v['valid'],v['mask'],v['lex'])
    addr=v['addr'];z=addr[:,:-1]+v['olddelta']+delta
    logaddr=F.log_softmax(z,-1)
    path=model.posterior118(addr,v['olddelta']+delta)
    src=torch.zeros_like(v['b']).scatter_add(-1,v['ids'],path)+addr.softmax(-1)[:,-1:]*v['b']
    mix=(1-v['g'])*v['b']+v['g']*src
    q=F.log_softmax(v['base']+(mix.clamp_min(1e-30).log()-v['b'].clamp_min(1e-30).log())+v['corr'],-1)
    def get(x,key):return x.gather(-1,v[key][:,None]).squeeze(-1)
    if not continuation:return q,logaddr,path
    good,wrong=get(q,'target'),get(q,'wrong')
    ar,aw=get(logaddr,'pos'),get(logaddr,'negpos')
    losses=[];masks=[]
    for j in range(v['next_y'].shape[1]):
        target=v['next_y'][:,j];valid=target>=0
        nxt=model.move117(path,v['ids'],v['valid'],v['consumed'][:,j])
        path=torch.where(valid[:,None],nxt,path)
        oldq=v['next_q'][:,j]
        c,f,m=model.read117(path,v['ids'],oldq,v['next_h'][:,j])
        mixed=model.mix117(oldq,c,f,m)
        score=mixed.gather(-1,target.clamp_min(0)[:,None]).squeeze(-1)
        losses.append(-score.clamp_min(1e-30).log()*valid)
        masks.append(valid)
    tail=torch.stack(losses,1).sum(1)/torch.stack(masks,1).sum(1).clamp_min(1)
    return -good.mean(),-ar.mean(),F.softplus(1.-(ar-aw).reshape(-1,2).min(-1).values).mean(),F.softplus(.5+wrong-good).mean(),tail.mean(),delta.square().mean()

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(11801)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.parent_metrics.read_text())
    assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    assert ck['scale115']==ck['scale116']==ck['scale117']==1.
    parent=Chat117().eval().requires_grad_(False);parent.scale117=1.;parent.load_state_dict(ck['chat117'])
    model=Chat118().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat117'],strict=False)
    assert not missing.unexpected_keys and all('118' in n for n in missing.missing_keys)
    params=dict(model.named_parameters());tags=('97','99','100','103','106','112','115','116','117')
    groups=[[n for n in params if not any(k in n for k in tags+('118',))]]
    groups.extend([[n for n in params if k in n] for k in tags])
    opt=torch.optim.AdamW([params[n] for n in groups[0]],lr=.0001)
    for names in groups[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer117'])
    expected=[5888,5120,3584,3072,2560,1792,384,256,384,512]
    for names,s in zip(groups,expected):
        assert all(int(opt.state[params[n]]['step'])==s for n in names)
        for n in names:
            for k in ('exp_avg','exp_avg_sq'):assert opt.state[params[n]][k].shape==params[n].shape
    old=copy.deepcopy(opt.state_dict());fresh=[p for n,p in params.items() if '118' in n]
    opt.add_param_group({'params':fresh,'lr':.001,'weight_decay':.01})
    panels={k:recover_pairs(v['final']) for k,v in m['reports'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    train=vary(pairs116(11811,64,False)+query_pairs(11812,32,False)+build_pairs(11813,16,False),11814,heldout,False)
    panels['fresh_lexical']=vary(pairs116(11807,8,True),11808,heldout|values(train),True)
    assert not values(train)&(heldout|values(panels['fresh_lexical']))
    _,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['data_sha256']
    human=[r for r in dev if b'\nUser: ' not in r[0]][:128];assert len(human)==128
    def parity():
        with torch.no_grad():
            for i in range(0,len(human),8):
                x,y,p=batch(human[i:i+8]);assert torch.equal(model(x,p),parent(x,p))
    parity()
    pack=cache(parent,train)
    # Count the actual cached targets, never overwrite this count in parity.
    cached_continuation=int((pack['next_y']>=0).sum())
    cached_eot=int((pack['next_y']==EOT).sum())
    assert cached_continuation>len(train) and cached_eot==2*len(train)
    for p in fresh:p.requires_grad_(True)
    model.scale118=1.
    rng=np.random.default_rng(11815);trace=[]
    for i in range(a.steps):
        ids=rng.integers(0,len(train),size=8)
        ix=torch.tensor(np.stack((2*ids,2*ids+1),-1).reshape(-1))
        ce,source,opposed,first,tail,reg=prediction(model,pack,ix)
        loss=ce+.7*source+.6*opposed+.3*first+.7*tail+.002*reg
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh,1.,error_if_nonfinite=True);opt.step()
        if i in (0,a.steps-1) or (i+1)%128==0:
            t=dict(step=i+1,ce=float(ce.detach()),source=float(source.detach()),opposed=float(opposed.detach()),
                   first=float(first.detach()),tail=float(tail.detach()))
            trace.append(t);print('LEXICAL118_TRACE '+json.dumps(t),flush=True)
    model.eval().requires_grad_(False);parity()
    with torch.no_grad():
        for i in range(12):
            r=train[i//2][i%2]
            q,_,path=prediction(model,pack,torch.tensor([i]),False)
            state,anchor,runtime=model.prefill(r[0])
            np.testing.assert_allclose(q[0].double().exp().numpy(),runtime,rtol=8e-5,atol=1e-6)
            torch.testing.assert_close(path[0,:len(r[0])],state[1][0],rtol=1e-4,atol=2e-6)
            x,y,p=batch([r]);law=model(x,p).double().softmax(-1)
            for j,b in enumerate(r[1]):
                np.testing.assert_allclose(runtime,law[0,len(r[0])-1+j].numpy(),rtol=8e-5,atol=1e-6)
                state,runtime=model.advance(state,anchor,b)
    final=opt.state_dict();assert final['param_groups'][:10]==old['param_groups']
    for pid,st in old['state'].items():
        for k,v in st.items():
            vv=final['state'][pid][k];assert torch.equal(v,vv) if torch.is_tensor(v) else v==vv
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in parent.state_dict().items())
    assert all(int(opt.state[p]['step'])==a.steps for p in fresh)
    def evaluate(net,pairs):
        rows=[]
        with torch.no_grad():
            for pair in pairs:
                for r,o in ((pair[0],pair[1]),(pair[1],pair[0])):
                    prompt,target,_,cat=r
                    state,anchor,q=net.prefill(prompt);first=int(q.argmax());raw=bytearray()
                    for _ in range(40):
                        b=int(q.argmax());raw.append(b)
                        if b==EOT:break
                        state,q=net.advance(state,anchor,b)
                    raw=bytes(raw)
                    rows.append(dict(prompt=prompt.decode(),target=target[:-1].decode(),alternative=o[1][:-1].decode(),category=cat,
                        response_hex=raw.hex(),response=raw.removesuffix(bytes([EOT])).decode(errors='replace'),
                        exact=raw==target,eot=raw.endswith(bytes([EOT])),first_correct=first==target[0],target_present=target[:-1] in raw))
        stats={k:sum(r[k] for r in rows) for k in ('exact','eot','first_correct','target_present')}
        stats.update(n=len(rows),both_pair_exact=sum(a['exact'] and b['exact'] for a,b in zip(rows[::2],rows[1::2])))
        return {'overall':stats,'responses':rows}
    reports={}
    for label,rr in panels.items():
        before=evaluate(parent,rr);after=evaluate(model,rr)
        if label!='fresh_lexical':assert [r['response_hex'] for r in before['responses']]==[r['response_hex'] for r in m['reports'][label]['final']['responses']]
        model.scale118=0.;disabled=evaluate(model,rr);model.scale118=1.;assert disabled==before
        reports[label]={'baseline':before,'final':after}
        print('LEXICAL118_PANEL '+json.dumps({'panel':label,'baseline':before['overall'],'final':after['overall']},allow_nan=False),flush=True)
    assert digest(a.parent)==sha
    checks={k:v['final']['overall']['exact']>=v['baseline']['overall']['exact'] for k,v in reports.items()}
    checks.update(fresh_pair_improved=reports['fresh_lexical']['final']['overall']['both_pair_exact']>reports['fresh_lexical']['baseline']['overall']['both_pair_exact'],human_parity=True,optimizer_history_exact=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'chat118':model.state_dict(),'optimizer118':final,'parent_sha256':sha,'additional_steps':a.steps,
        'data_sha256':manifest['sha256'],'selected_chat_gain':ck['selected_chat_gain'],'scale115':1.,'scale116':1.,'scale117':1.,'scale118':1.,'inherited_steps':expected},a.out.with_suffix('.pt'))
    out=dict(report_stage='final',parent_sha256=sha,train_pairs=len(train),cached_continuation=cached_continuation,cached_eot=cached_eot,
             trace=trace,reports=reports,checks=checks,optimizer_groups=len(opt.param_groups),promotion=False,
             scope='synthetic memory training; fresh values on existing heldout templates; human single-turn exact regression; no production promotion')
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('LEXICAL118_FINAL '+json.dumps(dict(checks=checks,train_pairs=len(train),cached_continuation=cached_continuation,cached_eot=cached_eot,groups=len(opt.param_groups))),flush=True)
if __name__=='__main__':main()
