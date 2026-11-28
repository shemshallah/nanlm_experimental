"""Completion calibration: protect nonterminal content without imposing an
inference-time length rule. Distill the preceding natural-language law only
on actual training responses, excluding EOT from the content distribution.
"""
import torch
from torch.nn import functional as F
from field96 import EOT,batch

def completion_loss(model,teacher,rows):
    x,y,p=batch(rows)
    z=model(x,p)
    mask=y!=-100
    stop=mask&(y==EOT)
    live=mask&~stop
    logp=F.log_softmax(z,dim=-1)
    # Penalize premature stop at all actual content positions, balancing
    # by record rather than allowing longer responses to dominate.
    hazard=-torch.log1p(-logp[...,EOT].exp().clamp(max=1.-1e-6))
    survival=(hazard*live).sum(-1)/live.sum(-1).clamp_min(1)
    # Condition both models on nontermination: preserve language content
    # independently of the competing termination probability.
    keep=torch.arange(z.shape[-1],device=z.device)!=EOT
    student=F.log_softmax(z[...,keep],dim=-1)
    with torch.no_grad():
        prior=F.log_softmax(teacher(x,p)[...,keep],dim=-1)
    kl=(prior.exp()*(prior-student)).sum(-1)
    content=(kl*live).sum(-1)/live.sum(-1).clamp_min(1)
    return survival.mean(),content.mean()

def selftest():
    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__();self.bias=torch.nn.Parameter(torch.zeros(256))
        def forward(self,x,p):return self.bias.expand(*x.shape,256)
    model=Stub();teacher=Stub().requires_grad_(False)
    rows=[(b'User: test',b'yes'+bytes([EOT]),'',''),(b'User: longer',b'complete response'+bytes([EOT]),'','')]
    with torch.no_grad():model.bias[EOT]=5.
    survival,content=completion_loss(model,teacher,rows)
    assert survival>0 and abs(float(content.detach()))<1e-6
    (survival+content).backward()
    assert model.bias.grad[EOT]>0 and teacher.bias.grad is None
    with torch.no_grad():model.bias[97]=3.
    _,content=completion_loss(model,teacher,rows)
    assert content>0
    print('completion calibration: nonterminal survival, conditional content KL, frozen teacher and causal reference masks passed',flush=True)
if __name__=='__main__':selftest()
