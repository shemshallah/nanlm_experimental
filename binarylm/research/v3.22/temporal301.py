"""Adaptive temporal address selection without extra learned weights."""
from shared_phase299 import SharedPhaseLattice
MODES=('base','uniform','fixed','content','anti','single','dense_uniform','dense_content','split','splitdup','uniform_fast')
class Temporal(SharedPhaseLattice):
    def __init__(self,width=48,mode='base',rank=4,window=128):
        super().__init__(width,'phase1',rank,window)
        assert mode in MODES
        if mode!='base':
            for b in self.core.banks:
                b.temporal_policy='content' if mode=='single' else mode.removeprefix('dense_')
                b.temporal_lags=(1,) if mode=='single' else tuple(range(1,33)) if mode.startswith('dense_') else (1,2,4,8,16,32)
