"""Same-history counterfactual query curriculum for v112.
Each pair retains the complete history; the requested fact changes.
Random value swaps and history order are independent of the question.
Old/current questions require temporal relation rather than always using recency.
"""
import hashlib
import numpy as np
from field96 import EOT
from memory111 import build_pairs

TRAIN=(
 ("User: The {k} identifier is {a}.\nAssistant: Noted.\nUser: The {l} identifier is {b}.\nAssistant: Saved.\n",("What is the {k} identifier? Only the value.","What is the {l} identifier? Only the value."),"two_facts"),
 ("User: For the {k}, remember {a}; for the {l}, remember {b}.\nAssistant: Understood.\n",("Return the label associated with the {k}.","Return the label associated with the {l}."),"two_facts"),
 ("User: The {k} code was {a}.\nAssistant: Okay.\nUser: Change that code to {b}.\nAssistant: Changed.\n",("Give the original {k} code only.","Give the revised {k} code only."),"temporal"),
 ("User: Save {a} as the {k} name.\nAssistant: Saved.\nUser: I now use {b} instead for the {k}.\nAssistant: Got it.\n",("What was the former {k} name?","What is the new {k} name?"),"temporal"),
 ("User: Store {a} for the {k}.\nAssistant: Done.\nUser: Store {b} for the {l}.\nAssistant: Done.\n",("Retrieve only the {k} record.","Retrieve only the {l} record."),"two_facts"),
 ("User: Initially my {k} tag was {a}.\nAssistant: I have it.\nUser: Update the tag to {b}.\nAssistant: Updated.\n",("Report the tag before the update.","Report the tag after the update."),"temporal"),
)
TEST=(
 ("User: Please note that {a} refers to the {k}, whereas {b} refers to the {l}.\nAssistant: Noted.\n",("Which string belongs to the {k}?","Which string belongs to the {l}?"),"two_facts"),
 ("User: We assigned {a} to the {k}.\nAssistant: Right.\nUser: We assigned {b} to the {l}.\nAssistant: Right.\n",("Remind me what was assigned to the {k}. Just the string.","Remind me what was assigned to the {l}. Just the string."),"two_facts"),
 ("User: Call the {k} {a} for now.\nAssistant: Okay.\nUser: Actually, rename it {b}.\nAssistant: Sure.\n",("Which name did we start with?","Which name is in effect?"),"temporal"),
 ("User: The {k} is known as {a}.\nAssistant: Got it.\nUser: That designation is obsolete; use {b}.\nAssistant: Understood.\n",("What is its superseded designation?","What is its replacement designation?"),"temporal"),
)
TRAIN_KEYS=("office","station","team","device","parcel","account","meeting","invoice","route","archive","room","batch")
TEST_KEYS=("harbor","garden","studio","shelter","library","warehouse","vessel","gallery")
def query_pairs(seed,count,heldout=False,exclude=()):
    rng=np.random.default_rng(seed);used=set(exclude)
    forms=TEST if heldout else TRAIN
    keys=TEST_KEYS if heldout else TRAIN_KEYS
    def value():
        while True:
            v=''.join(rng.choice(list('abcdefghjkmnpqrstuvwxyz'),6))
            if v not in used and (int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%10==0)==heldout:
                used.add(v);return v
    pairs=[]
    for fmt,questions,category in forms:
        for j in range(count):
            a,b=value(),value()
            while a[0]==b[0]:b=value()
            k,l=rng.permutation(keys)[:2]
            history=fmt.format(a=a,b=b,k=k,l=l)
            pair=[]
            for target,q in zip((a,b),questions):
                p=(history+'User: '+q.format(k=k,l=l)+'\nAssistant: ').encode()
                y=target.encode()+bytes([EOT])
                assert len(p)<320 and p.count(a.encode())==p.count(b.encode())==1
                pair.append((p,y,hashlib.sha256(p).hexdigest(),category))
            assert pair[0][0].rsplit(b'\nUser:',1)[0]==pair[1][0].rsplit(b'\nUser:',1)[0]
            pairs.append(tuple(pair))
    return pairs

def selftest():
    old={r[1][:-1].decode() for pp in build_pairs() for r in pp}
    train=query_pairs(11201,4);test=query_pairs(11207,8,True,old)
    a={r[1][:-1] for pp in train for r in pp}
    b={r[1][:-1] for pp in test for r in pp}
    assert not a&b and not {v.decode() for v in b}&old
    assert len(test)==32
    for p,q in train+test:
        assert p[0]!=q[0] and p[1]!=q[1]
        assert all(v[1][:-1] in w[0] for v in (p,q) for w in (p,q))
    print('v112 query pairs: identical factual history, different queries, disjoint heldout words/keys/forms and temporal opposition passed',flush=True)
if __name__=='__main__':selftest()
