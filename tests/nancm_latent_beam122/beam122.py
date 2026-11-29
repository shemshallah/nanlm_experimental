"""Frozen v119 generation audit. Exact latent probability beam search.
No reference answers enter the candidate search; no reranking or length bonus.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from field96 import EOT
from field119 import Chat119
from beam112 import beam
from train115 import digest

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','metrics','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.metrics.read_text())
    assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    model=Chat119().eval().requires_grad_(False);model.scale119=1.;model.load_state_dict(ck['chat119'])
    results={}
    for label in ('memory','query','fresh_values','fresh_lexical'):
        rows=m['reports'][label]['final']['responses'];report=[]
        for r in rows:
            p=r['prompt'].encode()
            # Generate candidates autonomously before scoring against the reference.
            beams={str(w):beam(model,p,w,40) for w in (1,4,8)}
            assert beams['1'][0][0].hex()==r['response_hex']
            target=r['target'].encode()+bytes([EOT]);alternative=r['alternative'].encode()+bytes([EOT])
            stats={}
            for w,candidates in beams.items():
                scores={b:s for b,s,e in candidates if e}
                top=candidates[0]
                stats[w]=dict(exact=top[0]==target,hit=target in scores,wrong=top[0]==alternative,
                    eot=top[2],target_rank=next((i+1 for i,(b,s,e) in enumerate(candidates) if b==target),None),
                    gap_bits=(top[1]-scores[target])/math.log(2.) if target in scores else None,
                    candidates=[dict(hex=b.hex(),score=s,eot=e) for b,s,e in candidates])
            report.append(dict(prompt=r['prompt'],target=r['target'],alternative=r['alternative'],category=r['category'],beams=stats))
        summary={}
        for w in ('1','4','8'):
            q=[r['beams'][w] for r in report];gaps=[r['gap_bits'] for r in q if r['gap_bits'] is not None]
            summary[w]={k:sum(r[k] for r in q) for k in ('exact','hit','wrong','eot')}
            summary[w].update(n=len(q),mean_target_gap_bits=float(np.mean(gaps)) if gaps else None,
                both_pair_exact=sum(a['exact'] and b['exact'] for a,b in zip(q[::2],q[1::2])))
        results[label]=dict(summary=summary,responses=report)
        print('LATENTBEAM122_PANEL '+json.dumps(dict(panel=label,summary=summary),allow_nan=False),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(report_stage='final',parent_sha256=sha,panels=results,scope='frozen v119; existing heldout panels; no production promotion'),indent=2,allow_nan=False))
if __name__=='__main__':main()
