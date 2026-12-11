"""Promoted NaNGenesis v3.41 development entry point.
The implementation and checkpoint keys are inherited unchanged from v3.37.
No external predictor is part of forward(). Categorical-only is an ablation.
"""
from episodic337 import EpisodicField

VERSION="3.41"
PARAMETERS={50:50220918,128:128020134}

class NaNGenesis(EpisodicField):
    def __init__(self,scale=50,mode="episodic"):
        super().__init__(scale,mode)
        assert sum(p.numel() for p in self.parameters())==PARAMETERS[scale]
