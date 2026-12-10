"""v3.28: causal predictive-depth evidence routing.

Each bank's previous next-group law is scored against the newly completed
group, before predicting the subsequent group. No future bits participate.
The depth evidence is a bounded causal signal, not an external predictor.
"""
import torch
import torch.nn.functional as F
from depth326 import DepthField
from field320 import GrowthField

class EvidenceDepthField(DepthField):
    def forward(self,x,s=None):
        base,depth=(None,None) if s is None else s
        self.last_evidence=None
        if self.depth_mode=="parent":
            self.last_routing=None
            n,base,e,k,ob=GrowthField.forward(self,x,base)
            return n,(base,None),e,k,ob
        levels=[]
        groups=[]
        carried=[]
        def input_hook(m,args):
            groups.append(args[0])
        def capture(m,args,out):
            levels.append(out[0])
        def emit(m,args,out):
            assert len(levels)==6 and len(groups)==1
            assert groups[0].shape==out.shape[:-1]
            laws=torch.stack([F.log_softmax(m[1](m[0](h)).float(),-1)
                              for h in levels[:-1]]+
                             [F.log_softmax(out.float(),-1)],-2)
            B,T,D,V=laws.shape
            assert D==6 and V==256
            h=F.layer_norm(levels[-1].float(),(levels[-1].shape[-1],))
            scores=self.depth_prior+self.router(h).float()
            if self.depth_mode in ("evidence","scrambled"):
                # Score the distribution produced at group j-1 with the
                # observation at group j. Group j is already completed.
                if depth is None:
                    prev=laws.new_full((B,1,D,V),-5.545177444479562)
                    hist=laws.new_zeros(B,128,D)
                else:
                    prev,hist=depth
                prior=torch.cat((prev,laws.detach()[:,:-1]),1)
                observed=prior.gather(-1,groups[0][...,None,None].expand(B,T,D,1)).squeeze(-1)
                observed=(observed-observed.mean(-1,keepdim=True)).clamp(-6.,6.)
                all_evidence=torch.cat((hist,observed),1)
                cs=F.pad(all_evidence.cumsum(1),(0,0,1,0))
                # Inclusive windows ending at the just-completed observation.
                end=cs[:,129:129+T]
                fast=(end-cs[:,113:113+T])/16.
                slow=(end-cs[:,1:1+T])/128.
                evidence=(2.*fast+2.*slow).clamp(-4.,4.)
                if self.depth_mode=="scrambled":evidence=evidence.roll(1,-1)
                scores=scores+evidence
                carried.append((laws.detach()[:,-1:].clone(),all_evidence[:,-128:].clone()))
                self.last_evidence=evidence.detach().abs().mean()
            weights=F.log_softmax(scores,-1)
            self.last_routing=weights.detach().exp().mean((0,1))
            return torch.logsumexp(laws+weights[...,None],-2)
        handles=[self.core.register_forward_pre_hook(input_hook)]
        handles.extend(b.register_forward_hook(capture) for b in self.core.banks)
        handles.append(self.core.out.register_forward_hook(emit))
        try:
            n,base,e,k,ob=GrowthField.forward(self,x,base)
        finally:
            for handle in handles:handle.remove()
        return n,(base,carried[0] if carried else None),e,k,ob
