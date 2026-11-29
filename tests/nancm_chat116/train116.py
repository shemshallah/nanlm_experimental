"""Train v116 cross-interaction only; exact lineage and cached/runtime parity.
Training references supervise addresses; inference receives only the prompt.
"""
import argparse,copy,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import batch,EOT,load_data
from field115 import Chat115
from field116 import Chat116,question_mask116
from train115 import archived,digest,values
from memory111 import build_pairs,inspect
from query112 import query_pairs
from curriculum116 import pairs116

@torch.no_grad()
def cache(parent,pairs):
    rows=[(r,o) for a,b in pairs for r,o in ((a,b),(b,a))]
    maxp=max(len(r[0]) for r,_ in rows)
    accum={k:[] for k in ('keys','valid','mask','ids','addr','base','b','src','g','corr','target','wrong','pos','negpos')}
    for i in range(0,len(rows),8):
        part=rows[i:i+8];rr=[r for r,o in part]
        x,y,p=batch(rr);h,_=parent.gru(parent.embed(x));ix=torch.arange(len(rr));anchor=h[ix,p-1];step=anchor[:,None]
        mem=parent.memory(h,x,p);mask=question_mask116(mem)
        assert len(mem)==6 and (mem[5][2]==1).all()
        consumed=x[ix,p-1][:,None]
        base,b,src,g,_=parent.components106(step,step,consumed,anchor,mem,torch.zeros_like(consumed,dtype=torch.bool))
        addr=parent.address103(step,anchor,mem).squeeze(1)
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

def prediction(model,pack,ix):
    v={k:t[ix] for k,t in pack.items()}
    delta=model.delta116(v['keys'],v['valid'],v['mask'])
    addr=v['addr']
    src=model.corrected116(v['base'],v['b'],v['src'],v['g'],addr,v['ids'],delta)
    mixed=(1-v['g'])*v['b']+v['g']*src
    q=F.log_softmax(v['base']+(mixed.clamp_min(1e-30).log()-v['b'].clamp_min(1e-30).log())+v['corr'],-1)
    old=F.log_softmax(v['base']+(((1-v['g'])*v['b']+v['g']*v['src']).clamp_min(1e-30).log()-v['b'].clamp_min(1e-30).log())+v['corr'],-1)
    scores=addr[:,:-1]+delta
    address=F.log_softmax(scores,-1)
    def get(z,key):return z.gather(-1,v[key][:,None]).squeeze(-1)
    return q,old,address,get(q,'target'),get(q,'wrong'),get(address,'pos'),get(address,'negpos'),delta

@torch.no_grad()
def source_stats(model,pack):
    totals={'n':0,'address_top1':0,'address_top5':0,'prefers_correct':0,'both_addresses_correct':0,'first_correct':0,'both_first_correct':0}
    margins=[]
    for i in range(0,len(pack['target']),16):
        ix=torch.arange(i,min(i+16,len(pack['target'])))
        q,old,address,good,wrong,ar,aw,d=prediction(model,pack,ix)
        pos=pack['pos'][ix];target=pack['target'][ix];correct=address.argmax(-1)==pos;first=q.argmax(-1)==target
        totals['n']+=len(ix)
        totals['address_top1']+=int(correct.sum())
        totals['address_top5']+=int((address.topk(5,dim=-1).indices==pos[:,None]).any(-1).sum())
        totals['prefers_correct']+=int((ar>aw).sum())
        totals['both_addresses_correct']+=int(correct.reshape(-1,2).all(-1).sum())
        totals['first_correct']+=int(first.sum())
        totals['both_first_correct']+=int(first.reshape(-1,2).all(-1).sum())
        margins.extend(((ar-aw)/math.log(2.)).tolist())
    totals['address_margin_bits']=float(np.mean(margins))
    return totals

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=384);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(11601)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.parent_metrics.read_text())
    assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    assert ck['scale115']==1.
    parent=Chat115().eval().requires_grad_(False);parent.scale115=ck['scale115'];parent.load_state_dict(ck['chat115'])
    model=Chat116().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat115'],strict=False)
    assert not missing.unexpected_keys and all('116' in n for n in missing.missing_keys)
    params=dict(model.named_parameters())
    inherited=[[n for n in params if not any(k in n for k in ('97','99','100','103','106','112','115','116'))]]
    inherited.extend([[n for n in params if k in n] for k in ('97','99','100','103','106','112','115')])
    opt=torch.optim.AdamW([params[n] for n in inherited[0]],lr=.0001)
    for names in inherited[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer115'])
    expected=[5888,5120,3584,3072,2560,1792,384,256]
    for names,s in zip(inherited,expected):
        assert all(int(opt.state[params[n]]['step'])==s for n in names)
        for n in names:
            for k in ('exp_avg','exp_avg_sq'):assert opt.state[params[n]][k].shape==params[n].shape
    oldopt=copy.deepcopy(opt.state_dict())
    fresh=[params[n] for n in missing.missing_keys]
    opt.add_param_group({'params':fresh,'lr':.002,'weight_decay':.01})
    for p in fresh:p.requires_grad_(True)
    memory=archived(m['reports']['memory']['final']['responses'])
    query=archived(m['reports']['query']['final']['responses'])
    fresh_values=archived(m['reports']['fresh_values']['final']['responses'])
    heldout=values(memory+query+fresh_values)
    train=pairs116(11611,32,False)
    train+=query_pairs(11612,24,False,values(train))
    train+=[p for p in build_pairs(11613,16,False) if not values([p])&values(train)]
    independent=pairs116(11607,8,True,heldout)
    assert not values(train)&(heldout|values(independent))
    assert not heldout&values(independent)
    real_train,real_dev,manifest=load_data(a.data);assert manifest['sha256']==ck['data_sha256']
    human=[r for r in real_dev if b'\nUser: ' not in r[0]][:128]
    assert len(human)==128
    def parity():
        with torch.no_grad():
            for i in range(0,len(human),8):
                x,y,p=batch(human[i:i+8]);assert torch.equal(model(x,p),parent(x,p))
    parity()
    for panel in (memory,query):
        with torch.no_grad():
            x,y,p=batch(list(panel[0]));assert torch.equal(model(x,p),parent(x,p))
    pack=cache(parent,train)
    model.scale116=1.
    rng=np.random.default_rng(11615);trace=[]
    for i in range(a.steps):
        ids=rng.integers(0,len(train),size=8)
        ix=torch.tensor(np.stack((2*ids,2*ids+1),-1).reshape(-1))
        opt.zero_grad(set_to_none=True)
        q,old,addr,good,wrong,ar,aw,delta=prediction(model,pack,ix)
        ce=-good.mean()
        source=-ar.mean()
        margins=(ar-aw).reshape(-1,2)
        # The worst member of a same-history pair must improve, not just the
        # average of two opposite queries.
        opposed=F.softplus(1.-margins.min(-1).values).mean()
        first=F.softplus(.5+wrong-good).mean()
        kl=(old.exp()*(old-q)).sum(-1).mean()
        loss=ce+.7*source+.6*opposed+.3*first+.03*kl+.002*delta.square().mean()
        assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh,1.,error_if_nonfinite=True);opt.step()
        if i in (0,a.steps-1) or (i+1)%64==0:
            t=dict(step=i+1,ce=float(ce.detach()),source=float(source.detach()),opposed=float(opposed.detach()),
                   first=float(first.detach()),kl=float(kl.detach()))
            trace.append(t);print('INTERACT116_TRACE '+json.dumps(t),flush=True)
    model.eval().requires_grad_(False)
    parity()
    with torch.no_grad():
        for i in range(12):
            row=train[i//2][i%2]
            q,*_=prediction(model,pack,torch.tensor([i]))
            _,_,actual=model.prefill(row[0])
            np.testing.assert_allclose(q[0].double().exp().numpy(),actual,rtol=4e-5,atol=8e-7)
    finalopt=opt.state_dict()
    assert finalopt['param_groups'][:8]==oldopt['param_groups']
    for pid,state in oldopt['state'].items():
        for k,v in state.items():
            vv=finalopt['state'][pid][k];assert torch.equal(v,vv) if torch.is_tensor(v) else v==vv
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in parent.state_dict().items())
    assert all(int(opt.state[p]['step'])==a.steps for p in fresh)
    reports={}
    for label,rr in [('memory',memory),('query',query),('fresh_values',fresh_values),('new_wording',independent)]:
        before=inspect(parent,rr);after=inspect(model,rr)
        if label!='new_wording':
            assert [r['response_hex'] for r in before['responses']]==[r['response_hex'] for r in m['reports'][label]['final']['responses']]
        scores=source_stats(model,cache(parent,rr))
        model.scale116=0.;disabled=inspect(model,rr);model.scale116=1.
        assert disabled==before
        reports[label]={'baseline':before,'final':after,'corrected_address':scores}
        print('INTERACT116_PANEL '+json.dumps({'panel':label,'baseline':before['overall'],'final':after['overall'],
                  'corrected_address':scores,'by_category':after['by_category']},allow_nan=False),flush=True)
    assert digest(a.parent)==sha
    checks={'memory_exact':reports['memory']['final']['overall']['exact']>=reports['memory']['baseline']['overall']['exact'],
            'query_exact':reports['query']['final']['overall']['exact']>reports['query']['baseline']['overall']['exact'],
            'fresh_both_exact':reports['fresh_values']['final']['overall']['both_pair_exact']>reports['fresh_values']['baseline']['overall']['both_pair_exact'],
            'new_wording_both_exact':reports['new_wording']['final']['overall']['both_pair_exact']>reports['new_wording']['baseline']['overall']['both_pair_exact'],
            'human_single_turn_exact_parity':True,'optimizer_history_exact':True}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'chat116':model.state_dict(),'optimizer116':finalopt,'parent_sha256':sha,'additional_steps':a.steps,
               'data_sha256':manifest['sha256'],'selected_chat_gain':ck['selected_chat_gain'],'scale115':1.,'scale116':1.,
               'inherited_steps':expected},a.out.with_suffix('.pt'))
    out={'report_stage':'final','parent_sha256':sha,'train_pairs':len(train),'trace':trace,'reports':reports,'checks':checks,
         'optimizer_groups':len(opt.param_groups),'inherited_parameters_unchanged':True,'human_single_turn_records':len(human),
         'scope':'synthetic train-only cross-interaction; old panels and separate unseen wording/keys/values; corrected_address metrics evaluate new conditional non-null law; no production promotion'}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('INTERACT116_FINAL '+json.dumps({'checks':checks,'train_pairs':len(train),'groups':len(opt.param_groups)},allow_nan=False),flush=True)
if __name__=='__main__':main()
