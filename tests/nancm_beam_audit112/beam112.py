"""Frozen autonomous beam audit. No answer injection, length correction or
new probability law. Reference answers enter only after decoding.
Widths 1,4,8 diagnose whether the answer is missing or merely misranked.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from field96 import EOT
from field106 import Chat106
from field112 import Chat112

@torch.no_grad()
def beam(model,prompt,width=4,budget=32):
    s,a,q=model.prefill(prompt);active=[(0.,b'',s,q,False)]
    for _ in range(budget):
        candidates=[]
        for score,seq,state,prob,done in active:
            if done:
                candidates.append((score,seq,state,prob,done,None))
                continue
            for byte in np.argsort(-prob,kind='stable')[:width]:
                b=int(byte)
                candidates.append((score+math.log(max(prob[b],1e-300)),seq+bytes([b]),state,prob,b==EOT,b))
        candidates.sort(key=lambda c:(-c[0],c[1]));active=[]
        for score,seq,state,q,done,b in candidates[:width]:
            if not done:state,q=model.advance(state,a,b)
            active.append((score,seq,state,q,done))
        if all(x[4] for x in active):break
    return [(x[1],x[0],x[4]) for x in active]

def audit(model,rows):
    out=[]
    for row in rows:
        prompt=row['prompt'].encode()
        beams={}
        # No reference answers passed to beam().
        for width in (1,4,8):
            candidates=beam(model,prompt,width)
            target=row['target'].encode()+bytes([EOT])
            other=row['alternative'].encode()+bytes([EOT])
            scores={b:s for b,s,e in candidates if e}
            beams[str(width)]={'top_hex':candidates[0][0].hex(),
                'exact':candidates[0][0]==target,
                'candidate_hit':target in scores,
                'wrong':candidates[0][0]==other,
                'eot':candidates[0][2],
                'target_rank':next((i+1 for i,(b,s,e) in enumerate(candidates) if b==target),None),
                'target_gap_bits':(candidates[0][1]-scores[target])/math.log(2) if target in scores else None,
                'candidates':[{'hex':b.hex(),'score':s,'eot':e} for b,s,e in candidates]}
        assert beams['1']['top_hex']==row['response_hex'],'greedy archive replay mismatch'
        out.append(dict(category=row['category'],prompt=row['prompt'],target=row['target'],
                        alternative=row['alternative'],beams=beams))
    def summarize(rr):
        result={}
        for w in ('1','4','8'):
            q=[r['beams'][w] for r in rr]
            result[w]={k:sum(x[k] for x in q) for k in ('exact','candidate_hit','wrong','eot')}
            gaps=[x['target_gap_bits'] for x in q if x['target_gap_bits'] is not None]
            result[w].update(n=len(q),mean_target_gap_bits=float(np.mean(gaps)) if gaps else None,
                 both_pair_exact=sum(a['beams'][w]['exact'] and b['beams'][w]['exact'] for a,b in zip(rr[::2],rr[1::2])))
        return result
    return {'summary':summarize(out),'by_category':{k:summarize([r for r in out if r['category']==k]) for k in sorted({r['category'] for r in out})},'responses':out}

def main():
    p=argparse.ArgumentParser()
    for k in ('v111','v111-metrics','v112','v112-metrics','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    hashes={k:h(getattr(a,k)) for k in ('v111','v112')}
    old=torch.load(a.v111,map_location='cpu',weights_only=True)
    new=torch.load(a.v112,map_location='cpu',weights_only=True)
    r111=json.loads(a.v111_metrics.read_text());r112=json.loads(a.v112_metrics.read_text())
    assert r111['report_stage']==r112['report_stage']=='final'
    assert new['parent_sha256']==r112['parent_sha256']==hashes['v111']
    assert old['data_sha256']==new['data_sha256']
    m111=Chat106().eval().requires_grad_(False);m111.load_state_dict(old['chat106'])
    m112=Chat112().eval().requires_grad_(False);m112.load_state_dict(new['chat112'])
    arms={}
    for label,model,rows in [('v111_memory',m111,r111['memory_final']['responses']),
                             ('v112_memory',m112,r112['memory_final']['responses']),
                             ('v111_query',m111,r112['query_baseline']['responses']),
                             ('v112_query',m112,r112['query_final']['responses'])]:
        arms[label]=audit(model,rows)
        print('BEAM112_ARM '+json.dumps({'arm':label,'summary':arms[label]['summary'],'by_category':arms[label]['by_category']},allow_nan=False),flush=True)
    for x,y in [('v111_memory','v112_memory'),('v111_query','v112_query')]:
        assert [(r['prompt'],r['target']) for r in arms[x]['responses']]==[(r['prompt'],r['target']) for r in arms[y]['responses']]
    assert all(h(getattr(a,k))==v for k,v in hashes.items())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({'report_stage':'final','checkpoint_hashes':hashes,'arms':arms,'scope':'reused heldout panels, probability-ranking diagnostic only; no promotion'},indent=2,allow_nan=False))
if __name__=='__main__':main()
