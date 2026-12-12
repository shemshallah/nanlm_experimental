"""Promoted CPU v3.63: three-law domain-adaptive evidence selection.
128M control has best clean WikiText BPB; 50M recovery is default
for affordable inference. v3.62 remains the generation fallback.
"""
import torch
from promoted361 import load as load_parent
from promoted362 import acquire64,load_calibrator,HASHES
from large362 import acquire_bits,Calibration,SLOTS
from evaluate362 import span,dict_hash,CAL_OFFSET,CAL_BITS,OFFSET
from evaluate358 import TRAIN
from extended363 import ExtendedEvidence

VERSION="3.63"
SMALL=67108864
LARGE=536870912
EXT_OFFSET=160000000
CHUNK=8388608
DICTIONARY_HASHES=(HASHES[1],"3a3de033f694e6434cbc9859813a2405d7a5164e76b699bcadaeee549043a5a0")

def dictionaries(train):
    small=acquire64(train);large=tuple(v.copy() for v in small)
    code=clock=0
    for i in range(0,LARGE-SMALL,CHUNK):
        n=min(CHUNK,LARGE-SMALL-i)
        code,clock=acquire_bits(span(train,EXT_OFFSET+i,n),*large,code,clock)
        if (i+n)%(8*CHUNK)==0 or i+n==LARGE-SMALL:
            print("ACQUIRED",SMALL+i+n,flush=True)
    assert clock==LARGE-SMALL
    assert (dict_hash(small),dict_hash(large))==DICTIONARY_HASHES
    return small,large

def load_extended(path,scale,lineage):
    q=torch.load(path,map_location="cpu",weights_only=True)
    assert q["metadata"]==dict(scale=scale,lineage=lineage,source_sha256=TRAIN,
        offset=OFFSET,small_bits=SMALL,large_bits=LARGE,extension_offset=EXT_OFFSET,
        calibration_offset=CAL_OFFSET,calibration_bits=CAL_BITS,slots=SLOTS,
        dictionary_hashes=DICTIONARY_HASHES)
    m=Calibration();m.load_state_dict(q["large"],strict=True)
    assert all(torch.isfinite(v).all() for v in m.parameters())
    m.eval();m.requires_grad_(False);return m

def load(parent_path,residual,posterior,prime_path,delta62,delta63,train,scale=50,lineage="recovery"):
    parent=load_parent(parent_path,residual,posterior,prime_path,scale,lineage)
    small,large=dictionaries(train)
    m=ExtendedEvidence(parent,small,large,(load_calibrator(delta62,scale,lineage),load_extended(delta63,scale,lineage)))
    m.eval();m.mode="contextual3";return m
