"""Ridge-regression transition operators inside all six banks.
Block Cholesky factorization of the strictly causal observation kernel.
"""
import torch
import torch.nn.functional as F
from model import Bank
from symbiotic293 import SymbioticLattice

def ridge_block(q,k,v,S,P,decay):
    # prior is S and P from the preceding block. Discounted least squares,
    # transformed to a non-decaying system by scaling observation rows.
    T=k.shape[-2];dev=k.device
    logd=decay.log()[None,:,None];t=torch.arange(1,T+1,device=dev,dtype=k.dtype)
    scale=(-.5*logd*t).exp();phi=k*scale[...,None]
    U=P@phi.transpose(-1,-2)
    G=phi@U;G=(G+G.transpose(-1,-2))*.5+torch.eye(T,device=dev,dtype=k.dtype)
    L=torch.linalg.cholesky(G)
    residual=(v-k@S)*scale[...,None]
    innovation=torch.linalg.solve_triangular(L,residual,upper=False)
    V=torch.linalg.solve_triangular(L,U.transpose(-1,-2),upper=False).transpose(-1,-2)
    # Row t uses only innovation indices <= t. The kth observation is a
    # transition from the previous completed group to the current observed group.
    weights=q@V
    read=q@S+weights.tril()@innovation
    endS=S+V@innovation
    endP=(P-V@V.transpose(-1,-2))*scale[:,:,-1,None,None].square()
    endP=(endP+endP.transpose(-1,-2))*.5
    return read,endS,endP

class RidgeBank(Bank):
    ridge_kind='ridge'
    def forward(self,x,s,mode):
        B,T,D=x.shape;H,K=4,D//4;a=self.norm(x)
        q,k,v=self.qkv(a).reshape(B,T,3,H,K).permute(2,0,3,1,4).unbind(0)
        pk,pv,S,P=(None,)*4 if s is None else s
        q=F.normalize(q.float(),dim=-1);k=k.float();v=v.float()
        wk=F.normalize(torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2),dim=-1)
        if S is None:S=q.new_zeros(B,H,K,K);P=torch.eye(K,device=x.device,dtype=q.dtype).expand(B,H,K,K).clone()
        if self.ridge_kind=='ridge_local':wk=F.normalize(k,dim=-1)
        if self.ridge_kind=='ridge_diagonal':P=torch.diag_embed(P.diagonal(dim1=-2,dim2=-1)) # chunk-boundary control, not split invariant
        decay=q.new_tensor([.999,.9999,1.,1.]) if self.ridge_kind=='ridge_decay' else q.new_ones(H)
        r,S,P=ridge_block(q,wk,v,S,P,decay)
        y=x+torch.sigmoid(self.g(a))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype));return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],S,P)
class RidgeLattice(SymbioticLattice):
    def __init__(self,width=48,rank=8,mode='ridge'):
        super().__init__(width,rank)
        # In-place class specialization preserves identical registered parameters
        # and their exact initial values. No extra neural weights.
        for i,b in enumerate(self.core.banks):
            selected=(i<2 if mode=='ridge_first' else i>=4 if mode.startswith('ridge_last') else i%2==1 if mode=='ridge_alternate' else True)
            if selected:
                b.__class__=RidgeBank;b.ridge_kind='ridge' if mode in ('ridge_first','ridge_last','ridge_last_full','ridge_alternate') else mode
