"""v116 compositional paired questions with disjoint training/test wording.
Only the prompt protocol is parsed at inference, never the stored values.
"""
import hashlib
import numpy as np
from field96 import EOT

TRAIN=(
 ("User: Keep {k} under the name {a} and {l} under the name {b}.\nAssistant: Saved.\n",("Which name belongs to {k}? Just the name.","Which name belongs to {l}? Just the name."),"two_facts"),
 ("User: {a} is the label for {k}.\nAssistant: Understood.\nUser: {b} is the label for {l}.\nAssistant: Okay.\n",("State the label of {k}, nothing more.","State the label of {l}, nothing more."),"two_facts"),
 ("User: Set the value of {l} to {b}.\nAssistant: Done.\nUser: Set the value of {k} to {a}.\nAssistant: Done.\n",("What value did I set for {k}?","What value did I set for {l}?"),"two_facts"),
 ("User: Use {a} for {k}. Use {b} for {l}.\nAssistant: I will.\n",("Remind me of the value for {k}.","Remind me of the value for {l}."),"two_facts"),
 ("User: My {k} was named {a}.\nAssistant: Noted.\nUser: Actually, the correct name is {b}.\nAssistant: Corrected.\n",("What name had I given earlier?","What name should I use now?"),"temporal"),
 ("User: I currently call {k} {b}; before the change I called it {a}.\nAssistant: Understood.\n",("Return the old name.","Return the current name."),"temporal"),
 ("User: Record {a} as the initial {k} label.\nAssistant: Recorded.\nUser: Overwrite it with {b}.\nAssistant: Updated.\n",("Give the label from before the overwrite.","Give the label from after the overwrite."),"temporal"),
 ("User: The new label for {k} is {b}. The old label was {a}.\nAssistant: Got it.\n",("Which label is no longer used?","Which label is used now?"),"temporal"),
 ("User: Previously {a} identified {k}; today {b} identifies it.\nAssistant: Noted.\n",("What identifier applied previously?","What identifier applies today?"),"temporal"),
 ("User: Replace the former {k} name {a} with {b}.\nAssistant: Done.\n",("What did you replace?","What did you replace it with?"),"temporal"),
)
TEST=(
 ("User: For {l} I chose {b}. For {k} my selection was {a}.\nAssistant: Noted.\n",("Tell me my selection regarding {k}.","Tell me my selection regarding {l}."),"two_facts"),
 ("User: Put {a} on {k}.\nAssistant: All right.\nUser: Put {b} on {l}.\nAssistant: All right.\n",("Retrieve what I put on {k}.","Retrieve what I put on {l}."),"two_facts"),
 ("User: The {k} designation {b} supersedes the earlier designation {a}.\nAssistant: Okay.\n",("Give the superseded designation.","Give the designation that supersedes it."),"temporal"),
 ("User: I once used {a} to refer to {k}.\nAssistant: Got it.\nUser: From this point onward I refer to it as {b}.\nAssistant: Understood.\n",("How did I refer to it formerly?","How do I refer to it going forward?"),"temporal"),
)
TRAIN_KEYS=('package','desk','unit','branch','cabin','ticket','engine','district','platform','gate','bridge','notebook','ship','vendor','module','sensor','port','channel')
TEST_KEYS=('atrium','annex','cabinet','beacon','orchard','terminal','quay','pavilion')
def pairs116(seed,count,heldout=False,exclude=()):
    rng=np.random.default_rng(seed);used=set(exclude);out=[]
    def value():
        while True:
            v=''.join(rng.choice(list('abcdefghjkmnpqrstuvwxyz'),6))
            if v not in used and (int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%10==0)==heldout:
                used.add(v);return v
    for fmt,questions,cat in (TEST if heldout else TRAIN):
        for _ in range(count):
            a,b=value(),value()
            while a[0]==b[0]:b=value()
            k,l=rng.permutation(TEST_KEYS if heldout else TRAIN_KEYS)[:2]
            history=fmt.format(a=a,b=b,k=k,l=l)
            pair=[]
            for y,q in zip((a,b),questions):
                prompt=(history+'User: '+q.format(k=k,l=l)+'\nAssistant: ').encode()
                assert len(prompt)<=320 and prompt.count(a.encode())==prompt.count(b.encode())==1
                pair.append((prompt,y.encode()+bytes([EOT]),hashlib.sha256(prompt).hexdigest(),cat))
            assert pair[0][0].rsplit(b'\nUser:',1)[0]==pair[1][0].rsplit(b'\nUser:',1)[0]
            out.append(tuple(pair))
    return out
if __name__=='__main__':
    a,b=pairs116(11601,4),pairs116(11607,8,True)
    assert not {r[1] for p in a for r in p}&{r[1] for p in b for r in p}
    assert len(b)==32
    print('v116 disjoint paired-query curriculum, reversed narrative ordering and fresh templates passed',flush=True)
