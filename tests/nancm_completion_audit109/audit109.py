"""Frozen v106/v107/v109 conversational audit.
Compare exact archived trajectories, reused short-answer regression panel,
and a new category-balanced panel. No decoding intervention or model fitting.
Lexical metrics do not establish semantic correctness.
"""
import argparse,collections,hashlib,json,re
from pathlib import Path
import numpy as np
import torch
from field96 import EOT,load_data
from field106 import Chat106
from audit106 import generate,metrics,summarize,words,selftest as prior_selftest

def completion_metrics(raw,reference,ended):
    result=metrics(raw,reference,ended)
    output=words(raw.decode(errors='replace')); target=words(reference)
    common=sum((collections.Counter(output)&collections.Counter(target)).values())
    result.update(reference_recall=common/max(1,len(target)),
                  length_ratio=len(output)/max(1,len(target)),
                  premature=bool(ended and len(target)>=4 and len(output)<.25*len(target)),
                  blank=not raw.strip(),bytes=len(raw),reference_bytes=len(reference.encode()))
    return result

def aggregate(rows):
    result=summarize(rows)
    for k in ('reference_recall','premature','blank','bytes'):
        result[k]=float(np.mean([r[k] for r in rows]))
    result['median_length_ratio']=float(np.median([r['length_ratio'] for r in rows]))
    result['reference_exceeds_budget']=sum(r['reference_bytes']>256 for r in rows)
    return result

def category_balanced(dev,exclude,seed=10977,per_bucket=4):
    """Stratify by corpus category and reference length, without model outputs."""
    groups=collections.defaultdict(list)
    for i in np.random.default_rng(seed).permutation(len(dev)):
        p,y,identity,category=dev[i]
        if identity in exclude:continue
        n=len(words(y[:-1].decode(errors='replace')))
        if n==0:continue
        bucket='short' if n<=8 else 'medium' if n<=24 else 'long'
        key=(category,bucket)
        if len(groups[key])<per_bucket:
            groups[key].append((p,y,identity,category,bucket))
    rows=[r for key in sorted(groups) for r in groups[key]]
    assert len(rows)>=24 and len({r[2] for r in rows})==len(rows)
    return rows

def selftest():
    prior_selftest()
    ref='One two three four five six seven eight'
    q=completion_metrics(b'One',ref,True)
    assert q['premature'] and q['reference_recall']==.125
    assert not completion_metrics(b'One',ref,False)['premature']
    assert completion_metrics(b' '*20,ref,False)['blank']
    assert completion_metrics(ref.encode(),ref,True)['exact_and_eot']
    print('v109 completion audit: lexical recall, premature-stop proxy, blank detection and exact completion passed',flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('v106','v107','v109','v107-metrics','v109-metrics','natural106','data','out'):
        ap.add_argument('--'+k,type=Path)
    ap.add_argument('--selftest',action='store_true');a=ap.parse_args()
    selftest()
    if a.selftest:return
    torch.set_num_threads(4)
    paths={k:getattr(a,k) for k in ('v106','v107','v109')}
    hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
    ck={k:torch.load(p,map_location='cpu',weights_only=True) for k,p in paths.items()}
    m107=json.loads(a.v107_metrics.read_text());m109=json.loads(a.v109_metrics.read_text())
    old=json.loads(a.natural106.read_text())
    assert m107['report_stage']==m109['report_stage']==old['report_stage']=='final'
    assert ck['v107']['parent_sha256']==m107['parent_sha256']==hashes['v106']==old['parent_hashes']['v106']
    assert ck['v109']['parent_sha256']==m109['parent_sha256']==hashes['v107']
    assert m109['teacher_sha256']==hashes['v106']
    train,dev,manifest=load_data(a.data)
    assert all(c['data_sha256']==manifest['sha256'] for c in ck.values())
    arms={}
    for k,c in ck.items():
        model=Chat106().eval().requires_grad_(False);model.load_state_dict(c['chat106']);arms[k]=model
    lookup={p.decode():r for r in dev for p in (r[0],)}
    archive=[r for r in m107['final_generation']['responses']]
    regression=[r for r in old['responses'] if r['panel']=='fresh_short' and r['arm']=='v106']
    assert len(archive)==48 and len(regression)==64
    seen={r['prompt'] for r in archive+regression}
    exclude={lookup[p][2] for p in seen}
    # Exclude known earlier instruction probes, and retain exact training split.
    from pilot96 import PROMPTS
    fixed={hashlib.sha256(' '.join(i.lower().split()).encode()).hexdigest() for _,p in PROMPTS for i in re.findall(r'(?:^|\n)User: (.*?)\nAssistant:',p)}
    dev=[r for r in dev if r[2] not in fixed]
    for seed in (9903,10003,9908):
        exclude.update(dev[i][2] for i in np.random.default_rng(seed).permutation(len(dev))[:128 if seed!=9908 else 12])
    exclude.update(dev[i][2] for i in np.random.default_rng(9703).choice(len(dev),128,replace=False))
    fresh=category_balanced(dev,exclude)
    assert not {r[2] for r in fresh}&{r[2] for r in train}
    assert not {r[2] for r in fresh}&exclude
    rows=[]
    def run(panel,prompt,reference,temp,seed,budget,category,bucket,expected=None):
        for arm,model in arms.items():
            raw,ended=generate(model,prompt.encode(),temp,seed,budget)
            if expected and arm==expected[0]:
                assert raw.hex()==expected[1] and ended==expected[2],f'{arm} archive replay mismatch'
            rows.append(dict(panel=panel,arm=arm,prompt=prompt,reference=reference,category=category,
                             bucket=bucket,temperature=temp,budget=budget,response=raw.decode(errors='replace'),
                             response_hex=raw.hex(),**completion_metrics(raw,reference,ended)))
    for r in archive:
        run('archive',r['prompt'],r['reference'],r['temperature'],10409,96,
            lookup[r['prompt']][3],'mixed',('v107',r['response_hex'],r['eot']))
    for r in regression:
        run('short_regression',r['prompt'],r['reference'],r['temperature'],10679,96,
            r['category'],'short',('v106',r['response_hex'],r['eot']))
    for p,y,identity,category,bucket in fresh:
        for temp in (0.,.8):
            run('fresh_balanced',p.decode(),y[:-1].decode(),temp,10979,256,category,bucket)
    summary={}
    for panel in ('archive','short_regression','fresh_balanced'):
        summary[panel]={}
        for arm in arms:
            summary[panel][arm]={}
            for temp in (0.,.8):
                rr=[r for r in rows if r['panel']==panel and r['arm']==arm and r['temperature']==temp]
                summary[panel][arm][str(temp)]=aggregate(rr)
    by_bucket={}
    for bucket in ('short','medium','long'):
        by_bucket[bucket]={arm:aggregate(rr) for arm in arms
                           if (rr:=[r for r in rows if r['panel']=='fresh_balanced' and r['arm']==arm and r['bucket']==bucket and r['temperature']==0.])}
    report={'report_stage':'final','checkpoint_hashes':hashes,'fresh_ids':[r[2] for r in fresh],
            'summary':summary,'fresh_greedy_by_length':by_bucket,'responses':rows,
            'scope':'chat-only lexical metrics; premature EOT uses length proxy; no semantic claim; no promotion'}
    print('COMPLETION109_AUDIT '+json.dumps({'summary':summary,'fresh_greedy_by_length':by_bucket},allow_nan=False),flush=True)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[k] for k,p in paths.items())
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()
