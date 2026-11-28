"""Controlled multi-turn memory probe and disjoint training curriculum.

All values are six-byte artificial labels. Evaluation uses the heldout
SHA partition and different entire surface templates. No inference parser.
"""
import hashlib,math,json,argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,batch
from field106 import Chat106
from train99 import generate

PROBE_FORMS=(
    ('User: My favorite color is {a}, and my favorite flower is {b}.\nAssistant: I will remember that.\nUser: What is my favorite color? Reply with the value only.\nAssistant: ','preferences'),
    ('User: The project name is {a}.\nAssistant: Got it.\nUser: The backup name is {b}.\nAssistant: Understood.\nUser: What was the project name? Give just the name.\nAssistant: ','earlier_turn'),
    ('User: My access label is {b}.\nAssistant: Okay.\nUser: My storage label is {a}.\nAssistant: Noted.\nUser: Recall my storage label, nothing else.\nAssistant: ','later_turn'),
    ('User: Call my folder {b}.\nAssistant: Okay.\nUser: Correction: the folder is now called {a}.\nAssistant: Updated.\nUser: What is the current folder name? Answer with the name only.\nAssistant: ','correction'),
)
TRAIN_FORMS=(
    ('User: Use {a} as the team identifier and {b} as the region identifier.\nAssistant: Acknowledged.\nUser: Output only the team identifier.\nAssistant: ','two_facts'),
    ('User: Remember the office code {a}.\nAssistant: Noted.\nUser: The room code is {b}.\nAssistant: Okay.\nUser: Which code identifies the office? Only the code.\nAssistant: ','earlier_fact'),
    ('User: Record the batch tag {b}.\nAssistant: Done.\nUser: Record the shipment tag {a}.\nAssistant: Recorded.\nUser: Retrieve the shipment tag without explanation.\nAssistant: ','later_fact'),
    ('User: Our meeting code used to be {b}.\nAssistant: Understood.\nUser: Replace it with {a}.\nAssistant: Done.\nUser: Give the updated meeting code only.\nAssistant: ','replacement'),
    ('User: My pen name is {a}; my station code is {b}.\nAssistant: Got it.\nUser: Remind me of my pen name. Just the name.\nAssistant: ','two_facts'),
    ('User: The main route is named {b}.\nAssistant: Okay.\nUser: The alternate route is named {a}.\nAssistant: Noted.\nUser: State the alternate route name only.\nAssistant: ','later_fact'),
    ('User: Save {a} for the invoice.\nAssistant: Saved.\nUser: Save {b} for the receipt.\nAssistant: Saved.\nUser: Which label did I specify for the invoice? Reply with only that label.\nAssistant: ','earlier_fact'),
    ('User: The label for my device was {b}.\nAssistant: Acknowledged.\nUser: Its new label is {a}.\nAssistant: Okay.\nUser: Return the revised device label, no commentary.\nAssistant: ','replacement'),
)

def build_pairs(seed=11107,count=8,heldout=True):
    rng=np.random.default_rng(seed);used=set();alphabet=list('abcdefghjkmnpqrstuvwxyz')
    def val():
        while True:
            s=''.join(rng.choice(alphabet,6))
            if s not in used and (int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%10==0)==heldout:
                used.add(s);return s
    pairs=[]
    for fmt,category in (PROBE_FORMS if heldout else TRAIN_FORMS):
        for i in range(count):
            a,b=val(),val()
            while a[0]==b[0]:b=val()
            pair=[]
            for v,w in ((a,b),(b,a)):
                p=fmt.format(a=v,b=w).encode();y=v.encode()+bytes([EOT])
                assert p.count(v.encode())==1 and p.count(w.encode())==1 and len(p)<320
                pair.append((p,y,hashlib.sha256(p).hexdigest(),category))
            pairs.append(tuple(pair))
    return pairs

def source_contrast(model,pairs,margin=1.):
    """At the actual first response decision, distinguish the two complete
    stored-value start addresses. The alternative is another valid source
    span, not a random byte or a fabricated negative."""
    rows=[];positions=[]
    for left,right in pairs:
        for row,other in ((left,right),(right,left)):
            p,y,*_=row
            correct=p.find(y[:-1]);wrong=p.find(other[1][:-1])
            assert correct>=0 and wrong>=0 and correct!=wrong
            rows.append(row);positions.append((correct,wrong))
    x,y,p=batch(rows)
    h,_=model.gru(model.embed(x))
    i=torch.arange(len(rows),device=x.device)
    anchor=h[i,p-1]
    z=model.address103(h,anchor,model.memory(h,x,p))[i,p-1]
    target=torch.tensor(positions,device=z.device)
    delta=z.gather(-1,target[:,0:1])-z.gather(-1,target[:,1:2])
    return F.softplus(margin-delta).mean()

@torch.no_grad()
def inspect(model,pairs):
    rows=[]
    for left,right in pairs:
        for row,other in ((left,right),(right,left)):
            prompt,target,_,category=row;alt=other[1]
            x,y,p=batch([row,(prompt,alt,'',category)])
            law=model(x,p).double().log_softmax(-1);bits=[]
            for i in range(2):
                mask=y[i]!=-100
                bits.append(float(-law[i,mask].gather(-1,y[i,mask,None]).sum()/math.log(2)))
            st,an,q=model.prefill(prompt)
            h,_=model.gru(model.embed(x[:1]));anchor=h[torch.arange(1),p[:1]-1]
            addr=model.address103(h,anchor,model.memory(h,x[:1],p[:1])).softmax(-1)[0,int(p[0])-1]
            pos=prompt.find(target[:-1]);wrongpos=prompt.find(alt[:-1]);raw=generate(model,prompt,32)
            rows.append(dict(category=category,prompt=prompt.decode(),target=target[:-1].decode(),alternative=alt[:-1].decode(),
                response=raw.removesuffix(bytes([EOT])).decode(errors='replace'),response_hex=raw.hex(),exact=raw==target,
                eot=raw.endswith(bytes([EOT])),target_present=target[:-1] in raw,
                first_correct=int(q.argmax())==target[0],first_margin_bits=float(np.log2(max(q[target[0]],1e-300)/max(q[alt[0]],1e-300))),
                sequence_margin_bits=bits[1]-bits[0],address_top1=int(addr.argmax())==pos,address_top5=bool((addr.topk(5).indices==pos).any()),
                address_correct=float(addr[pos]),address_wrong=float(addr[wrongpos])))
    def summarize(rr):
        return dict(n=len(rr),exact=sum(x['exact'] for x in rr),target_present=sum(x['target_present'] for x in rr),
            eot=sum(x['eot'] for x in rr),first_correct=sum(x['first_correct'] for x in rr),
            positive_first_margin=sum(x['first_margin_bits']>0 for x in rr),mean_first_margin_bits=float(np.mean([x['first_margin_bits'] for x in rr])),
            positive_sequence_margin=sum(x['sequence_margin_bits']>0 for x in rr),mean_sequence_margin_bits=float(np.mean([x['sequence_margin_bits'] for x in rr])),
            address_top1=sum(x['address_top1'] for x in rr),address_top5=sum(x['address_top5'] for x in rr),
            address_prefers_correct=sum(x['address_correct']>x['address_wrong'] for x in rr),
            both_pair_exact=sum(rr[i]['exact'] and rr[i+1]['exact'] for i in range(0,len(rr),2)))
    return {'overall':summarize(rows),'by_category':{k:summarize([r for r in rows if r['category']==k]) for k in sorted({r['category'] for r in rows})},'responses':rows}

def selftest():
    train=build_pairs(11101,4,False);dev=build_pairs()
    vals=lambda pairs:{r[1][:-1] for p in pairs for r in p}
    assert not vals(train)&vals(dev)
    assert len(dev)==32
    for a,b in train+dev:
        assert a[1]!=b[1] and a[1][0]!=b[1][0] and a[0]!=b[0]
        assert all(v[:-1] in a[0] and v[:-1] in b[0] for v in (a[1],b[1]))
    torch.set_num_threads(2);model=Chat106()
    loss=source_contrast(model,train[:1])
    loss.backward()
    assert torch.isfinite(loss)
    for name,p in model.named_parameters():
        if name.startswith(('source103','key103','query103')):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,name
    print('memory111: disjoint lexical partitions, heldout forms, paired factual reversal, differentiable source contrast passed',flush=True)

if __name__=='__main__':
    selftest()
