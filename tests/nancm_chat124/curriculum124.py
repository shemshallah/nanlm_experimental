"""Compositional training pairs: independently vary the fact expression,
question, narrative ordering, number of distractors, and stored values.
Train and heldout vocabulary and grammar partitions are distinct."""
import hashlib,re
import numpy as np
from field96 import EOT

TRAIN_FACT=('{k} has label {v}.','I assigned {v} to {k}.','For {k}, record {v}.','Use {v} as the code for {k}.','The designation for {k} is {v}.','Store {k} under {v}.')
TRAIN_ASK=('What is the label for {k}?','Which value belongs to {k}?','Recall the code for {k}.','Give me what I assigned to {k}.','What did I record for {k}?','Retrieve the designation of {k}.')
TEST_FACT=('My selection regarding {k} was {v}.','The identifier {v} refers to {k}.','I associate {k} with {v}.')
TEST_ASK=('Name my selection concerning {k}.','Which identifier refers to {k}?','What did I associate with {k}?')
TRAIN_TEMP=(
 ('Initially {k} was {a}; subsequently I changed it to {b}.','What was the initial value?','What is the subsequent value?'),
 ('The current {k} code is {b}. It used to be {a}.','Give the previous code.','Give the present code.'),
 ('I replaced {a} with {b} for {k}.','What was replaced?','What replaced it?'),
 ('Before the update I used {a} for {k}. After the update I use {b}.','Recall the value before the update.','Recall the value after the update.'))
TEST_TEMP=(
 ('The {k} identifier {b} supersedes {a}.','Which identifier was superseded?','Which identifier supersedes it?'),
 ('Once I called {k} {a}, but from now on I call it {b}.','What did I call it formerly?','What do I call it going forward?'))
TRAIN_KEYS=('parcel','rack','locker','motor','account','beacon','station','desk','building','vessel','office','warehouse','pump','valve','garden','outpost','sensor','branch','ticket','unit')
TEST_KEYS=('archive','chamber','terrace','courtyard','observatory','aquarium','pavilion','workshop','laboratory','dockyard')

def compositional124(seed,count,heldout=False,exclude=(),words=()):
    rng=np.random.default_rng(seed);used=set(exclude);out=[]
    def newval():
        while True:
            if words and rng.random()<.4:v=str(rng.choice(words))
            else:v=''.join(rng.choice(list('abcdefghjkmnpqrstuvwxyz'),int(rng.integers(4,11))))
            if v not in used and (int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%10==0)==heldout:
                used.add(v);return v
    keys=TEST_KEYS if heldout else TRAIN_KEYS
    facts=TEST_FACT if heldout else TRAIN_FACT
    asks=TEST_ASK if heldout else TRAIN_ASK
    times=TEST_TEMP if heldout else TRAIN_TEMP
    while len(out)<count:
        k=list(rng.choice(keys,4,replace=False));v=[newval() for _ in k]
        if len(set(x[0] for x in v))!=len(v):continue
        if len(out)%3==0:
            fact,qa,qb=times[int(rng.integers(len(times)))]
            history=fact.format(k=k[0],a=v[0],b=v[1])
            if rng.random()<.5:history=facts[int(rng.integers(len(facts)))].format(k=k[2],v=v[2])+' '+history
            questions=(qa,qb);cat='temporal124'
        else:
            sentences=[facts[int(rng.integers(len(facts)))].format(k=kk,v=vv) for kk,vv in zip(k,v)]
            history=' '.join(sentences[j] for j in rng.permutation(4))
            questions=tuple(asks[int(rng.integers(len(asks)))].format(k=kk) for kk in k[:2]);cat='binding124'
        pair=[]
        for answer,ask in zip(v,questions):
            p=('User: '+history+'\nAssistant: Noted.\nUser: '+ask+'\nAssistant: ').encode()
            if len(p)>320 or any(p.count(x.encode())!=1 for x in v[:2]):break
            pair.append((p,answer.encode()+bytes([EOT]),hashlib.sha256(p).hexdigest(),cat))
        if len(pair)==2:out.append(tuple(pair))
    return out

def train_words124(rows):
    words=set()
    for p,y,*_ in rows:
        for m in re.finditer(rb'\b[a-z]{5,10}\b',y):
            w=m.group().decode()
            if int(hashlib.sha256(m.group()).hexdigest()[:8],16)%10!=0:words.add(w)
    return sorted(words)
