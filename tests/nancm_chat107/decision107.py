"""Decision-local contrast and natural short-answer objectives.
The two competing continuations share their exact causal prefix up to the
first differing byte. The prompt, not the observed answer prefix, must
determine which byte wins. All alternative targets are training-only.
"""
import torch
from torch.nn import functional as F
from field96 import batch,EOT

def decision_loss(model,pairs,margin=1.):
    rows=[];indices=[];targets=[]
    for left,right in pairs:
        a,b=left[1],right[1]
        j=next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),None)
        if j is None:continue
        assert a[:j]==b[:j]
        for r,u,v in ((left,a[j],b[j]),(right,b[j],a[j])):
            rows.append(r);indices.append(len(r[0])-1+j);targets.append((u,v))
    if not rows:return next(model.parameters()).sum()*0.
    x,y,p=batch(rows);z=model(x,p)
    device=z.device
    ii=torch.arange(len(rows),device=device)
    t=torch.tensor(targets,device=device)
    at=z[ii,torch.tensor(indices,device=device)]
    odds=at.gather(-1,t[:,0:1])-at.gather(-1,t[:,1:2])
    return F.softplus(margin-odds).mean()

def short_answer_loss(model,rows):
    """Equal contribution per natural answer, emphasizing first byte and EOT."""
    x,y,p=batch(rows);z=model(x,p)
    v=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='none')
    mask=y!=-100
    counts=mask.sum(-1)
    i=torch.arange(len(rows),device=z.device)
    return ((v*mask).sum(-1)/counts+.5*v[i,p-1]+.5*v[i,p-1+counts-1]).mean()

def selftest():
    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__();self.bias=torch.nn.Parameter(torch.zeros(2,256))
        def forward(self,x,p):
            i=(x[:,0]==ord('B')).long()
            return self.bias[i,None,:].expand(-1,x.shape[1],-1)
    model=Stub()
    rows=[(b'A prompt',b'xy'+bytes([EOT]),'',''),(b'B prompt',b'xz'+bytes([EOT]),'','')]
    loss=decision_loss(model,[tuple(rows)]);loss.backward()
    assert model.bias.grad[0,ord('y')]<0 and model.bias.grad[0,ord('z')]>0
    assert model.bias.grad[1,ord('z')]<0 and model.bias.grad[1,ord('y')]>0
    assert model.bias.grad[:,ord('x')].abs().sum()==0
    model.zero_grad();l=short_answer_loss(model,rows);l.backward()
    assert model.bias.grad[:,EOT].max()<0
    assert torch.isfinite(l)
    print('decision-local contrast: shared-prefix discrimination, opposite gradient directions, and natural EOT supervision passed',flush=True)
if __name__=='__main__':selftest()
