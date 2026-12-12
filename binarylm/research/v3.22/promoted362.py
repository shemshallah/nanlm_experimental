"""Promoted CPU v3.62 WikiText-specialized predictor.
v3.61 remains general-domain fallback. Default 128M recovery has
8/8 entirely printable generation samples; 128M control holds BPB record.
"""
import torch
from torch import nn
from promoted361 import load as load_parent
from large362 import initialize,acquire_bits,read,Calibration,SLOTS
from evaluate362 import span,dict_hash,SMALL,LARGE,OFFSET,CAL_OFFSET,CAL_BITS
from evaluate358 import TRAIN
from train341_native import sha

VERSION="3.62"
HASHES=("fbb80bcdd0c2bd025e4c6be21757373cacdfc8383a88edbfe32c1eaa3b9d8433",
        "36c391f6d475138a7bbefd16d75ebb7b4d47661b309aac343dccafe36b621d99")

def load_calibrator(path,scale,lineage):
    q=torch.load(path,map_location="cpu",weights_only=True)
    meta=q["metadata"]
    assert meta==dict(scale=scale,lineage=lineage,source_sha256=TRAIN,offset=OFFSET,
        small_bits=SMALL,large_bits=LARGE,calibration_offset=CAL_OFFSET,
        calibration_bits=CAL_BITS,slots=SLOTS,dictionary_hashes=HASHES)
    model=Calibration();model.load_state_dict(q["large"],strict=True)
    assert all(torch.isfinite(v).all() for v in model.parameters())
    model.eval();model.requires_grad_(False)
    return model

def acquire64(path):
    assert sha(path)==TRAIN
    tables=initialize()
    code,clock=acquire_bits(span(path,OFFSET,LARGE),*tables)
    assert clock==LARGE and dict_hash(tables)==HASHES[1]
    return tables

class Promoted362(nn.Module):
    def __init__(self,parent,tables,calibrator):
        super().__init__();self.parent=parent;self.tables=tables
        self.calibrator=calibrator;self.generated=False
        self.mode="calibrated_large";self.last_laws=None
    @torch.no_grad()
    def forward(self,x,s=None):
        st,q=(None,None) if s is None else s
        self.parent.generated=self.generated;self.parent.mode="contextual5"
        p,st=self.parent(x,st);f,v,q=read(x,self.tables,q)
        n=self.calibrator(f,p)
        self.last_laws=dict(native=self.parent.last_laws["native"],contextual5=p,
            dictionary_large=torch.stack((torch.log1p(-v),v.log()),-1),calibrated_large=n)
        return self.last_laws[self.mode],(st,q)

def load(parent_path,residual,posterior,prime_path,delta_path,train_path,scale=128,lineage="recovery"):
    parent=load_parent(parent_path,residual,posterior,prime_path,scale,lineage)
    model=Promoted362(parent,acquire64(train_path),load_calibrator(delta_path,scale,lineage))
    model.eval();return model
