"""v3.38: sealed cross-corpus audit, true bit sampling, weights replay.
No optimization, calibration fitting, or architecture selection on test.
All online states are reset at the beginning of each scored segment.
"""
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from model import detach
from relative_context298 import context_stats
from complement305 import Adaptive
from train295 import gaps

WIKI_SHA="173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
LOG2=math.log(2)

def wiki_bits(path):
    raw=Path(path).read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    assert len(raw)==1290590 and sha==WIKI_SHA,(len(raw),sha)
    return np.unpackbits(np.frombuffer(raw,np.uint8))

@torch.no_grad()
def cross_audit(model,data,chunk,length,noisy=False):
    model.eval()
    assert length%chunk==0 and chunk%8==0
    rows=[]
    # Fixed byte-aligned disjoint excerpts, chosen before training.
    for j,frac in enumerate((0,1,2,3)):
        off=((len(data)-length)*frac//3)//8*8
        assert off+length<=len(data)
        stream=gaps(data,off,length,np.random.default_rng(33800+j)) if noisy else data[off:off+length]
        x=torch.tensor(stream,dtype=torch.long)[None]
        c=context_stats(x.numpy())
        state=None
        fusion=Adaptive("base",128,.5)
        context=Adaptive("base",128,.5)
        sums={name:0. for name in ("native","integrated","context_only")}
        hits=sums.copy(); all8=sums.copy()
        for i in range(0,length,chunk):
            b=x[:,i:i+chunk]
            n,state,e,k,_=model(b,state)
            ctx=c[:,i:i+chunk]
            f=fusion.forward(n,b,ctx,k)
            pure=context.forward(torch.full_like(n,-LOG2),b,ctx,k)
            for name,law in (("native",n),("integrated",f),("context_only",pure)):
                sums[name]+=float(-law.gather(-1,b[...,None]).sum()/LOG2)
                right=law.argmax(-1)==b
                hits[name]+=int(right.sum())
                all8[name]+=int(right.reshape(-1,8).all(-1).sum())
        metrics={name:dict(bits_per_bit=sums[name]/length,
                     bits_per_8bits=8*sums[name]/length,
                     bit_accuracy=hits[name]/length,
                     all_8_bits_correct=8*all8[name]/length)
                 for name in sums}
        rows.append(dict(offset=off,bits=length,metrics=metrics))
    return dict(rows=rows,bits=4*length,
        metrics={name:{key:float(np.mean([r["metrics"][name][key] for r in rows]))
            for key in rows[0]["metrics"][name]} for name in rows[0]["metrics"]},
        alignment="raw byte boundaries" if not noisy else "eight-bit groups in noise-transformed stream")

def clone_state(s):
    if torch.is_tensor(s):return s.detach().clone()
    if isinstance(s,tuple):return tuple(clone_state(v) for v in s)
    if isinstance(s,list):return [clone_state(v) for v in s]
    if isinstance(s,dict):return {k:clone_state(v) for k,v in s.items()}
    return s

@torch.no_grad()
def sample(model,prompt,seed,bytes_out=16,temperature=1.):
    """Sample each bit; never commit a padded or speculative observation.
    Recompute an eight-bit block from the same incoming state until complete.
    """
    model.eval()
    assert temperature>0 and bytes_out>0
    raw=prompt.encode("utf-8")
    assert raw
    bits=torch.tensor(np.unpackbits(np.frombuffer(raw,np.uint8)),dtype=torch.long)[None]
    state=None
    for start in range(0,bits.shape[1],256):
        _,state,*_=model(bits[:,start:start+256],state)
        state=detach(state)
    rng=torch.Generator(device="cpu").manual_seed(seed)
    generated=[]
    nll=0.
    for _ in range(bytes_out):
        block=torch.zeros((1,8),dtype=torch.long)
        forecasts=[]
        for t in range(8):
            law=model(block,clone_state(state))[0][0,t].float()
            p=(law/temperature).softmax(-1).cpu()
            bit=int(torch.multinomial(p,1,generator=rng))
            forecasts.append(law.detach().cpu())
            nll-=float(law[bit])/LOG2
            block[0,t]=bit
            generated.append(bit)
        # The final fully observed block alone advances persistent state.
        law,state,*_=model(block,state)
        delta=float((law[0].cpu()-torch.stack(forecasts)).abs().max())
        assert delta<5e-4,("sampling prefix parity",delta)
        state=detach(state)
    out=np.packbits(np.asarray(generated,dtype=np.uint8)).tobytes()
    try:
        text=out.decode("utf-8")
        valid=True
    except UnicodeDecodeError:
        text=out.decode("utf-8",errors="replace")
        valid=False
    return dict(prompt=prompt,seed=seed,temperature=temperature,
                generated_hex=out.hex(),decoded_utf8=text,valid_utf8=valid,
                generated_bits=len(generated),sample_nll_bits_per_bit=nll/len(generated))

@torch.no_grad()
def checkpoint_replay(model,model_class,scale,mode,path,bits,metadata):
    model.eval()
    reference=model(bits,None)[0].detach().cpu()
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(),metadata=metadata),path)
    recovered=model_class(scale,mode)
    payload=torch.load(path,map_location="cpu",weights_only=True)
    recovered.load_state_dict(payload["state_dict"],strict=True)
    recovered.eval()
    actual=recovered(bits,None)[0].detach().cpu()
    delta=float((actual-reference).abs().max())
    assert delta<5e-5,delta
    del recovered,payload
    # Stream hash; no second whole-model copy in RAM.
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):digest.update(buf)
    return dict(bytes=path.stat().st_size,sha256=digest.hexdigest(),max_logp_delta=delta,
                kind="weights-only; no optimizer or recurrent state")
