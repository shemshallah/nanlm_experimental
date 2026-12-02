"""Raw179: frozen native CPU operator profiling.
No fitting, architecture change, or selection on held-out data.
Profile identical observed bytes; report wall-time separately from profiler
operator costs, which include instrumentation overhead.
"""
import argparse,json,statistics,time
from pathlib import Path
import torch
from torch.profiler import profile,ProfilerActivity
from audit128 import fixtures
from audit129 import corpus
from audit133 import Lexicon
from audit171 import Segment
from audit175 import Trie,Transport
from audit178 import CachedTransport
from train115 import digest

@torch.no_grad()
def consume(net,seq,st,start,end):
    for i in range(start,end):
        _,st,_,_,_=net.core(seq[:,i:i+1],st)
    return st

@torch.no_grad()
def audit(net,seq):
    _,st,_,_,_=net.core(seq[:,:128])
    st=consume(net,seq,st,128,160)
    durations=[]
    for _ in range(3):
        t=time.perf_counter()
        consume(net,seq,st,160,256)
        durations.append(time.perf_counter()-t)
    wall=statistics.median(durations)
    with profile(activities=[ProfilerActivity.CPU],record_shapes=False,profile_memory=True) as prof:
        consume(net,seq,st,160,256)
    av=prof.key_averages()
    total=sum(v.self_cpu_time_total for v in av)
    ops=[dict(op=v.key,calls=v.count,self_cpu_us=v.self_cpu_time_total,
        self_cpu_share=v.self_cpu_time_total/max(total,1),
        self_cpu_memory_bytes=v.self_cpu_memory_usage)
        for v in sorted(av,key=lambda v:-v.self_cpu_time_total)[:24]]
    # Count actual boundary events, which govern which recurrent writes can
    # possibly be skipped by an inference-only event cache.
    x=seq[:,160:256];prior=seq[:,159:255]
    non=~net.letters[x]
    complete=net.letters[prior]&non
    return dict(batch=len(seq),steps=96,wall_ms_per_step=wall*1000/96,
        bytes_per_second=96*len(seq)/wall,profile_self_cpu_us=total,
        delimiters=int(non.sum()),word_completions=int(complete.sum()),
        all_letter_steps=int((~non).all(0).sum()),operators=ops)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(17900)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw172Diagnostic'
    chunks,_,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words']
    state=ck['native172']['variants']['control']['state'];trie=Trie(lex.words)
    base=Segment(len(lex.words),False);base.load_state_dict(state)
    old=Transport(len(lex.words),trie);missing=old.load_state_dict(state,strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={'gate175.weight','gate175.bias'}
    with torch.no_grad():old.gate175.bias.fill_(-.7);old.gate175.weight.normal_(0,.015)
    new=CachedTransport(len(lex.words),trie);new.load_state_dict(old.state_dict())
    seq=torch.tensor([list((r['context']+r['target'])[:384]) for r in rows[:8]])
    assert seq.shape==(8,384)
    for m in (base,old,new):m.eval().requires_grad_(False)
    with torch.no_grad():
        torch.testing.assert_close(old(seq),new(seq),rtol=2e-5,atol=5e-6)
    report={}
    for name,m in [('native',base),('transport',old),('cached',new)]:
        report[name]={}
        for B in (1,8):
            rec=audit(m,seq[:B]);report[name][str(B)]=rec
            print('RAW179_PROFILE '+json.dumps(dict(model=name,**rec)),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,report=report,threads=2,
        synthetic_transport_gate=True,training=False,promotion=False),indent=2,allow_nan=False))
    print('RAW179_FINAL '+json.dumps(dict(training=False,promotion=False,checkpoint_unchanged=True)),flush=True)
if __name__=='__main__':main()
