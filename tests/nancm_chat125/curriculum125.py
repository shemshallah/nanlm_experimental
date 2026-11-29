"""v125 independent multi-turn grammar generation. The history expression,
question expression, mention order, turn boundary, and value identity vary
independently. No copied evaluation templates or held-out value reuse."""
import hashlib
import numpy as np
from field96 import EOT
from curriculum124 import TRAIN_KEYS,TEST_KEYS

FACTS=(
    'For the {k}, the stored identifier is {v}.',
    'Put {v} against the {k} in my records.',
    'Please associate {v} with the {k}.',
    'My {k} goes by {v}.',
    'We use the designation {v} for the {k}.',
    'Enter {v} in the field for {k}.',
    'The reference I chose for the {k} is {v}.',
    'Mark the {k} with the string {v}.',
    'A note about the {k}: its value should be {v}.',
)
ASKS=(
    'Which identifier did I specify for the {k}?',
    'Read back the stored value corresponding to the {k}.',
    'Give the designation associated with the {k}.',
    'Tell me what I entered for the {k}.',
    'Retrieve the reference for the {k}.',
    'Which value did I associate with the {k}?',
    'What does the record say about the {k}?',
    'State the string that identifies the {k}.',
)
OLD=('At first I gave the {k} the value {a}.','The initial identifier of the {k} was {a}.','I had chosen {a} for the {k}.','The {k} originally went by {a}.')
NEW=('I have since switched it to {b}.','Instead, it should be {b}.','The latest value is {b}.','I have revised that record to {b}.')
REVERSE=('The {k} now goes by {b}, although it once went by {a}.','Use {b} as the updated value of the {k}; {a} is the historical value.','The revised designation of the {k} is {b}, not its original {a}.')
OLDASK=('Which value was recorded prior to the change?','Give the initial identifier.','What was the earlier designation?','Read back the historical value.')
NEWASK=('Which value was recorded following the change?','Give the revised identifier.','What is the latest designation?','Read back the updated value.')
TEST_FACTS=('I filed {v} as the reference for {k}.','Under {k} you will find {v}.','My chosen marker for {k} reads {v}.')
TEST_ASKS=('What marker corresponds to {k}?','Read the reference I filed for {k}.','Identify the entry under {k}.')
TEST_OLD=('Back then I had registered {k} as {a}.','My earlier choice for {k} was {a}.')
TEST_NEW=('Going forward, register it as {b}.','That choice has been changed to {b}.')
TEST_REVERSE=('The entry {b} is the replacement for the preceding {a} on {k}.',)
TEST_OLDASK=('Tell me the pre-change entry.','Identify the preceding choice.')
TEST_NEWASK=('Tell me the post-change entry.','Identify the replacement choice.')
ACK=('Noted.','I have recorded that.','Understood.','Okay.','Saved.')
SUFFIX=('',' Just the value.',' Nothing else.',' No explanation.',' Reply briefly.')

def curriculum125(seed,count,heldout=False,exclude=(),words=()):
    rng=np.random.default_rng(seed);used=set(exclude);out=[]
    def val():
        while True:
            if words and rng.random()<.20:v=str(rng.choice(words))
            else:v=''.join(rng.choice(list('abcdefghjkmnpqrstuvwxyz'),int(rng.integers(4,13))))
            if v not in used and (int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%10==0)==heldout:
                used.add(v);return v
    keys=TEST_KEYS if heldout else TRAIN_KEYS
    fact,ask,old,new,rev,oa,na=(TEST_FACTS,TEST_ASKS,TEST_OLD,TEST_NEW,TEST_REVERSE,TEST_OLDASK,TEST_NEWASK) if heldout else (FACTS,ASKS,OLD,NEW,REVERSE,OLDASK,NEWASK)
    pick=lambda seq:str(rng.choice(seq))
    while len(out)<count:
        n=int(rng.integers(2,5));ks=list(rng.choice(keys,n,replace=False))
        # Introduce unfamiliar key names on TRAIN as well as held-out.
        if rng.random()<.35:
            ks=[k+str(int(rng.integers(100,999))) for k in ks]
        vs=[val() for _ in ks]
        if len({v[0] for v in vs})!=len(vs):continue
        if len(out)%3==0:
            a,b=vs[:2];k=ks[0]
            if rng.random()<.4:
                blocks=[pick(rev).format(k=k,a=a,b=b)]
            else:
                blocks=[pick(old).format(k=k,a=a),pick(new).format(b=b)]
            if n>2:
                d=pick(fact).format(k=ks[2],v=vs[2])
                blocks.insert(0 if rng.random()<.5 else len(blocks),d)
            questions=(pick(oa),pick(na));cat='temporal125'
        else:
            blocks=[pick(fact).format(k=ks[j],v=vs[j]) for j in rng.permutation(n)]
            questions=tuple(pick(ask).format(k=k) for k in ks[:2]);cat='binding125'
        history='User: '+blocks[0]
        for block in blocks[1:]:
            history+= ('\nAssistant: '+pick(ACK)+'\nUser: ' if rng.random()<.6 else ' ')+block
        history+='\nAssistant: '+pick(ACK)+'\n'
        pair=[]
        for target,q in zip(vs,questions):
            p=(history+'User: '+q+pick(SUFFIX)+'\nAssistant: ').encode()
            if len(p)>320 or any(p.count(v.encode())!=1 for v in vs[:2]):break
            pair.append((p,target.encode()+bytes([EOT]),hashlib.sha256(p).hexdigest(),cat))
        if len(pair)==2:out.append(tuple(pair))
    return out
