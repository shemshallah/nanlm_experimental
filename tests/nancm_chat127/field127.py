"""v127: signed causal response residual on the exact v126 probability law.
No hard decoding rules. All byte probabilities remain normalized. The new
field reads only the observed prefix and the inherited current distribution.
"""
import torch
from torch import nn
from torch.nn import functional as F
from field125 import Chat125

class Chat127(Chat125):
    def __init__(self):
        super().__init__()
        self.scale125=1.
        self.scale127=0.
        self.embed127=nn.Embedding(256,64)
        self.gru127=nn.GRU(64,192,batch_first=True)
        self.exchange127=nn.Linear(192,192,bias=False)
        self.norm127=nn.LayerNorm(192)
        self.read127=nn.Sequential(nn.Linear(448,192),nn.GELU(),nn.Linear(192,256))
        nn.init.normal_(self.read127[-1].weight,std=.001)
        nn.init.zeros_(self.read127[-1].bias)
    def revise127(self,h,logits):
        w=self.exchange127.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(h+.5*F.linear(h.tanh(),w)).chunk(2,-1)
        signed=self.norm127(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
        q=logits.double().softmax(-1).float()
        # A small change is allowed even for confident inherited predictions;
        # replay distillation protects the actual probability distribution.
        delta=4.*self.read127(torch.cat((signed,q),-1)).tanh()
        return logits+self.scale127*delta.to(logits.dtype)
    def residual127(self,x,base):
        h,_=self.gru127(self.embed127(x))
        return self.revise127(h,base)
    def forward(self,x,plen):
        base=super().forward(x,plen)
        return base if self.scale127==0. else self.residual127(x,base)
    def prefill(self,prompt):
        state,anchor,q=super().prefill(prompt)
        if self.scale127==0.:return state,anchor,q
        x=torch.tensor(list(prompt),dtype=torch.long,device=self.embed127.weight.device)[None]
        h,s=self.gru127(self.embed127(x))
        z=torch.as_tensor(q,device=x.device)[None].clamp_min(1e-300).log()
        out=self.revise127(h[:,-1],z).softmax(-1)
        return (state,s),anchor,out[0].detach().cpu().numpy()
    def advance(self,state,anchor,b):
        if self.scale127==0.:return super().advance(state,anchor,b)
        inherited,s=state
        inherited,q=super().advance(inherited,anchor,b)
        x=torch.tensor([[b]],dtype=torch.long,device=self.embed127.weight.device)
        h,s=self.gru127(self.embed127(x),s)
        z=torch.as_tensor(q,device=x.device)[None].clamp_min(1e-300).log()
        out=self.revise127(h[:,-1],z).softmax(-1)
        return (inherited,s),out[0].detach().cpu().numpy()
