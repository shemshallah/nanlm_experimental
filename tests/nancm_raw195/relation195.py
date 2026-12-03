"""Position-shared causal lexical relation field. Input is completed word IDs,
left padded with zero; output is a known-vocabulary log odds correction.
No native hidden state is supplied to this branch."""
import torch
from torch import nn

class RelativeField(nn.Module):
    def __init__(self,n,ordered=True,width=64):
        super().__init__()
        self.ordered=ordered
        self.embed=nn.Embedding(n+1,width,padding_idx=0)
        self.left=nn.Linear(width,width,bias=False)
        self.center=nn.Linear(width,width,bias=False)
        self.right=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width*3,width,bias=False)
        self.value=nn.Linear(width*3,width,bias=False)
        self.query=nn.Linear(width,width,bias=False)
        self.role=nn.Linear(width,2*width,bias=False)
        self.out=nn.Sequential(nn.Linear(2*width,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,n))
        nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)
    def forward(self,h):
        if not self.ordered:
            h=torch.cat((h[:,:-1].sort(-1).values,h[:,-1:]),1)
        v=self.embed(h);query=v[:,-1]
        a,b,c=v[:,:-3],v[:,1:-2],v[:,2:-1]
        l=self.left(a).tanh();r=self.right(c).tanh();mid=self.center(b).tanh()
        tri=torch.cat((l,mid,r),-1)
        k=self.key(tri).tanh();val=self.value(tri).tanh()
        mask=(h[:,:-3]!=0)&(h[:,1:-2]!=0)&(h[:,2:-1]!=0)
        logits=(k*self.query(query)[:,None]).sum(-1)/(k.shape[-1]**.5)
        logits=logits.masked_fill(~mask,-1e4)
        weight=logits.softmax(-1)*mask
        weight=weight/weight.sum(-1,keepdim=True).clamp_min(1e-8)
        rl,rr=self.role(query).tanh().chunk(2,-1)
        bound=l*rl[:,None]+r*rr[:,None]
        pooled=(weight[...,None]*torch.cat((val,bound),-1)).sum(1)
        return self.out(pooled)*mask.any(-1,keepdim=True)
