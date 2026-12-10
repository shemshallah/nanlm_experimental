"""Boundary-free sensory field. Continuous learned event accumulation, no byte inputs."""
import torch
from torch import nn
import torch.nn.functional as F
from model import Model

def affine_scan(x,g,initial):
    # s_t=(1-g_t)s_{t-1}+g_t*x_t, parallel inclusive affine prefix scan.
    a=1-g;b=g*x;stride=1
    while stride<x.shape[1]:
        aa=a[:,stride:]*a[:,:-stride];bb=b[:,stride:]+a[:,stride:]*b[:,:-stride]
        a=torch.cat((a[:,:stride],aa),1);b=torch.cat((b[:,:stride],bb),1);stride*=2
    return b+a*initial[:,None]

class EventBits(nn.Module):
    def __init__(self,width=32,mode='events_learned',window=128):
        super().__init__();self.core=Model(width,'tied');self.mode=mode
    def forward(self,x,s=None,oracle=None):
        B,T=x.shape;d=self.core.inp.out_features
        last,acc0,old,bs,accs=(None,None,None,[None]*6,[None]*6) if s is None else s
        # At t only previously observed bit enters computation; no rolling byte code.
        last=x.new_zeros(B,1) if last is None else last
        prev=torch.cat((last,x[:,:-1]),1)
        b=prev.float()*2-1
        if self.mode=='events_raw':f=b[...,None].expand(-1,-1,8)
        else:
            f=b[...,None].expand(-1,-1,8);g=f.new_tensor([1.,.5,.25,.125,.0625,.03125,.015625,.0078125])[None,None,:].expand_as(f)
            acc0=f.new_zeros(B,8) if acc0 is None else acc0
            f=affine_scan(f,g,acc0);acc0=f[:,-1]
        z=self.core.inp(f)+F.embedding(prev*255,self.core.out[1].weight)*d**.5
        old=z.new_zeros(B,4,d) if old is None else old;cat=torch.cat((old,z),1);h=z+self.core.local(cat.transpose(1,2)).transpose(1,2)
        nextbs=[];nextacc=[]
        for bank,state,acc in zip(self.core.banks,bs,accs):
            h,state=bank(h,state,'corrective');nextbs.append(state)
            if self.mode in ('events_fixed','events_learned'):
                a=bank.norm(h);g=torch.sigmoid(bank.g(a)) if self.mode=='events_learned' else torch.full_like(a,.25)
                acc=a.new_zeros(B,d) if acc is None else acc
                r=affine_scan(a,g,acc);h=h+.5*r;acc=r[:,-1]
            nextacc.append(acc)
        logits=self.core.out(h);lp=F.log_softmax(logits.reshape(B,T,2,128).logsumexp(-1),-1)
        return lp,(x[:,-1:],acc0,cat[:,-4:],nextbs,nextacc),None
