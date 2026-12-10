"""Shared chronological neural field with multi-resolution temporal operators."""
from shared_phase299 import SharedPhaseLattice
MODES=('base','lag1','lag2','lag4','multi','reverse','deep','stagger','blend','adaptive')
class MultiResolution(SharedPhaseLattice):
    def __init__(self,width=48,mode='base',rank=4,window=128):
        super().__init__(width,'phase1',rank,window)
        assert mode in MODES
        for i,b in enumerate(self.core.banks):
            if mode=='base' or (mode=='deep' and i<4): continue
            b.relation_lags={'lag1':(1,1,1,1),'lag2':(2,2,2,2),'lag4':(4,4,4,4),'multi':(1,2,4,8),'reverse':(8,4,2,1),'deep':(1,2,4,8),'blend':(8,4,2,1),'adaptive':(8,4,2,1),'stagger':(1,1,1,1) if i<2 else (1,2,2,4) if i<4 else (2,4,8,16)}[mode]
            if mode in ('blend','adaptive'): b.relation_blend=.5 if mode=='blend' else 'adaptive'
