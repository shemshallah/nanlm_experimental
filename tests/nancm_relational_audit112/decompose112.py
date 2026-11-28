"""Post-training v112 counterfactual decomposition. No model fitting.
For the same history with two distinct queries, mA and mB are signed
correct-vs-distractor log odds. (mA+mB)/2 measures query-conditioned
interaction; (mA-mB)/2 measures preference for source A regardless of query.
A large interaction can still coexist with an overwhelming source bias.
"""
import argparse,hashlib,json,math,statistics
from pathlib import Path

def stats(rows):
    pairs=[]
    assert len(rows)%2==0 and rows
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['category']==b['category']
        assert a['target']==b['alternative'] and a['alternative']==b['target']
        assert a['prompt']!=b['prompt']
        history_a=a['prompt'].rsplit('\nUser:',1)[0]
        history_b=b['prompt'].rsplit('\nUser:',1)[0]
        assert history_a==history_b
        def address(r):
            return math.log2(max(r['address_correct'],1e-300)/max(r['address_wrong'],1e-300))
        m={}
        for k,fn in [('address',address),('initial_byte',lambda r:r['first_margin_bits']),('sequence',lambda r:r['sequence_margin_bits'])]:
            u,v=fn(a),fn(b)
            m[k]={'interaction_bits':(u+v)/2,'source_bias_bits':(u-v)/2,
                  'both_positive':u>0 and v>0,
                  'interaction_exceeds_abs_bias':(u+v)/2>abs((u-v)/2)}
        pairs.append({'category':a['category'],'queries':[a['prompt'],b['prompt']],
                      'targets':[a['target'],b['target']],'outputs':[a['response'],b['response']],
                      'both_exact':a['exact'] and b['exact'],'both_eot':a['eot'] and b['eot'],**m})
    def summarize(p):
        result={'pairs':len(p),'both_exact':sum(x['both_exact'] for x in p),'both_eot':sum(x['both_eot'] for x in p)}
        for k in ('address','initial_byte','sequence'):
            r=[x[k] for x in p]
            result[k]={'mean_interaction_bits':statistics.mean(x['interaction_bits'] for x in r),
                       'mean_abs_source_bias_bits':statistics.mean(abs(x['source_bias_bits']) for x in r),
                       'both_positive':sum(x['both_positive'] for x in r)}
            assert all(x['both_positive']==x['interaction_exceeds_abs_bias'] for x in r)
        return result
    return {'overall':summarize(pairs),'by_category':{k:summarize([x for x in pairs if x['category']==k]) for k in sorted({x['category'] for x in pairs})},'pairs':pairs}

def selftest():
    def row(target,other,query,p,q,m):
        return dict(category='test',prompt='User: a b\nAssistant: OK.\nUser: '+query+'\nAssistant: ',
                    target=target,alternative=other,response=target,exact=True,eot=True,address_correct=p,address_wrong=q,
                    first_margin_bits=m,sequence_margin_bits=m)
    a=row('a','b','first',.8,.2,2.);b=row('b','a','second',.8,.2,2.)
    r=stats([a,b])['overall'];assert r['address']['mean_interaction_bits']==2. and r['address']['mean_abs_source_bias_bits']==0.
    b.update(address_correct=.2,address_wrong=.8,first_margin_bits=-2.,sequence_margin_bits=-2.)
    r=stats([a,b])['overall'];assert r['address']['mean_interaction_bits']==0. and r['address']['mean_abs_source_bias_bits']==2. and r['address']['both_positive']==0
    print('paired query decomposition: genuine query sensitivity and fixed source bias distinguished',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path);p.add_argument('--out',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args()
    selftest()
    if a.selftest:return
    raw=a.report.read_bytes();report=json.loads(raw)
    assert report['report_stage']=='final'
    arms={k:stats(report['query_'+k]['responses']) for k in ('baseline','final','disabled')}
    reference=[(x['queries'],x['targets']) for x in arms['baseline']['pairs']]
    for arm in arms.values():assert [(x['queries'],x['targets']) for x in arm['pairs']]==reference
    result={'report_stage':'final','input_sha256':hashlib.sha256(raw).hexdigest(),'arms':arms,
            'scope':'diagnostic on v112 matched heldout query pairs, not an independent semantic benchmark'}
    print('RELATIONAL112_FINAL '+json.dumps({k:{'overall':v['overall'],'by_category':v['by_category']} for k,v in arms.items()},allow_nan=False),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
