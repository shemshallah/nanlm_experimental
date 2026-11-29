"""Frozen source/intention decomposition and first-decision evidence transport.
No trained weights are altered or saved. References score outputs only.
Scalar sweeps are diagnostics, not a deployment selection procedure.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from field96 import EOT,batch
from field106 import Chat106
from field112 import Chat112
from train99 import generate

def evaluate(model,rows):
    records=[]
    with torch.no_grad():
        for r in rows:
            p=r['prompt'].encode();target=r['target'].encode()+bytes([EOT]);other=r['alternative'].encode()+bytes([EOT])
            x,y,plen=batch([(p,target,'',''),(p,other,'','')])
            law=model(x,plen).double().log_softmax(-1);mask=y!=-100
            score=(law.gather(-1,y.clamp_min(0)[...,None]).squeeze(-1)*mask).sum(-1)/math.log(2)
            _,_,q=model.prefill(p);raw=generate(model,p,32)
            records.append(dict(category=r['category'],prompt=r['prompt'],target=r['target'],alternative=r['alternative'],
                response_hex=raw.hex(),response=raw.removesuffix(bytes([EOT])).decode(errors='replace'),
                exact=raw==target,wrong=raw==other,eot=raw.endswith(bytes([EOT])),target_present=target[:-1] in raw,
                first_correct=int(q.argmax())==target[0],margin_bits=float(score[0]-score[1]),
                first_margin_bits=float(np.log2(max(q[target[0]],1e-300)/max(q[other[0]],1e-300)))))
    def stats(rr):
        return dict(n=len(rr),exact=sum(r['exact'] for r in rr),wrong=sum(r['wrong'] for r in rr),
            eot=sum(r['eot'] for r in rr),target_present=sum(r['target_present'] for r in rr),
            first_correct=sum(r['first_correct'] for r in rr),positive_margin=sum(r['margin_bits']>0 for r in rr),
            mean_margin_bits=float(np.mean([r['margin_bits'] for r in rr])),
            mean_first_margin_bits=float(np.mean([r['first_margin_bits'] for r in rr])),
            both_pair_exact=sum(a['exact'] and b['exact'] for a,b in zip(rr[::2],rr[1::2])))
    return {'summary':stats(records),'by_category':{k:stats([r for r in records if r['category']==k]) for k in sorted({r['category'] for r in records})},
            'responses':records}

def transport(model,original,gamma):
    def components(h,previous,consumed,anchor,memory,eligible):
        base,b,src,g,logit=original(h,previous,consumed,anchor,memory,eligible)
        if gamma==0.:return base,b,src,g,logit
        address=model.address103(h,anchor,memory);a=address.softmax(-1)
        ids=memory[2][:,None].expand(-1,h.shape[1],-1)
        posterior=(address[...,:-1]+gamma*b.clamp_min(1e-30).log().gather(-1,ids)).softmax(-1)
        corrected=torch.zeros_like(b).scatter_add(-1,ids,posterior*(1-a[...,-1:]))+a[...,-1:]*b
        # eligible is false before the first accepted response byte.
        src=torch.where(eligible[...,None],src,corrected)
        return base,b,src,g,logit
    return components

def run(model,rows,label):
    initial=model.correction100;original=model.components106
    result={}
    for name,s,e in [('full',1.,True),('no_contextual_source',0.,True),('no_intention_energy',1.,False),('neither',0.,False)]:
        model.scale103=s
        model.correction100=initial if e else lambda progress,anchor:torch.zeros((*progress.shape[:-1],256),dtype=progress.dtype,device=progress.device)
        report=evaluate(model,rows)
        if name=='full':
            assert all(a['response_hex']==b['response_hex'] for a,b in zip(report['responses'],rows))
        result[name]=report
        print('SOURCE114_ARM '+json.dumps({'panel':label,'arm':name,'summary':report['summary'],'by_category':report['by_category']},allow_nan=False),flush=True)
    model.scale103=1.;model.correction100=initial
    for gamma in (0.,.5,1.,2.,4.):
        model.components106=transport(model,original,gamma)
        report=evaluate(model,rows)
        if gamma==0.:assert report==result['full']
        result['transport_'+str(gamma)]=report
        print('SOURCE114_ARM '+json.dumps({'panel':label,'arm':'transport_'+str(gamma),'summary':report['summary'],'by_category':report['by_category']},allow_nan=False),flush=True)
    model.components106=original
    assert evaluate(model,rows)==result['full']
    return result

def main():
    p=argparse.ArgumentParser()
    for k in ('v111','v111-metrics','v112','v112-metrics','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    hashes={k:sha(getattr(a,k)) for k in ('v111','v112')}
    c111=torch.load(a.v111,map_location='cpu',weights_only=True);c112=torch.load(a.v112,map_location='cpu',weights_only=True)
    r111=json.loads(a.v111_metrics.read_text());r112=json.loads(a.v112_metrics.read_text())
    assert r111['report_stage']==r112['report_stage']=='final'
    assert c112['parent_sha256']==r112['parent_sha256']==hashes['v111']
    old=Chat106().eval().requires_grad_(False);old.load_state_dict(c111['chat106'])
    new=Chat112().eval().requires_grad_(False);new.load_state_dict(c112['chat112'])
    results={}
    for label,model,rows in [('v111_memory',old,r111['memory_final']['responses']),
                              ('v112_memory',new,r112['memory_final']['responses']),
                              ('v112_query',new,r112['query_final']['responses'])]:
        results[label]=run(model,rows,label)
    assert all(sha(getattr(a,k))==v for k,v in hashes.items())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({'report_stage':'final','checkpoint_hashes':hashes,'results':results,
        'scope':'frozen reused panels; intervention is diagnostic, no parameter or coefficient promotion'},indent=2,allow_nan=False))
if __name__=='__main__':main()
