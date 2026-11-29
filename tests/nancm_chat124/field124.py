"""v124: independent signed question/history relation field.
Generic byte-span tokenization, no semantic/value extraction at inference.
History and current question are encoded separately so source features
cannot silently encode the particular query. The learned posterior competes
with the inherited historical source distribution. Free/source admission,
nonhistory mass, learned termination and Bayesian rollout are unchanged.
"""
import re,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch
from field123 import Chat123

TOKEN=re.compile(rb'[A-Za-z0-9_]+|[^\sA-Za-z0-9_]')
WIDTH=24

def tokenize124(ids,valid,mask):
    """Return generic token bytes, exact equality edges, and byte-to-token
    maps. The current user question is identified by the existing mask."""
    rows=[];queries=[];maps=[];offsets=[];hist=[];active=[]
    for i,n in enumerate(valid.sum(-1).detach().cpu().tolist()):
        raw=bytes(ids[i,:n].detach().cpu().tolist())
        cut=raw.rfind(b'\nUser: ')
        qix=mask[i,:n].nonzero().flatten().tolist()
        yes=cut>=0 and bool(qix)
        end=cut+1 if yes else n
        question=raw[qix[0]:qix[-1]+1] if qix else raw
        h=list(TOKEN.finditer(raw[:end]));q=list(TOKEN.finditer(question))
        if not h:h=list(TOKEN.finditer(b'.'))
        if not q:q=list(TOKEN.finditer(b'.'))
        rows.append([m.group() for m in h]);queries.append([m.group() for m in q])
        mapping=[0]*n;off=[0.]*n
        for j,m in enumerate(h):
            for k in range(m.start(),min(m.end(),n)):
                mapping[k]=j;off[k]=float(k-m.start()+1)/max(1,m.end()-m.start())
        maps.append(mapping);offsets.append(off);hist.append(end);active.append(yes)
    H=max(map(len,rows));Q=max(map(len,queries));N=ids.shape[1];B=len(rows)
    hb=torch.zeros((B,H,WIDTH),dtype=torch.long);qb=torch.zeros((B,Q,WIDTH),dtype=torch.long)
    hm=torch.zeros((B,H,WIDTH),dtype=torch.bool);qm=torch.zeros((B,Q,WIDTH),dtype=torch.bool)
    hv=torch.zeros((B,H),dtype=torch.bool);qv=torch.zeros((B,Q),dtype=torch.bool)
    equal=torch.zeros((B,H,Q),dtype=torch.bool)
    byte_map=torch.zeros((B,N),dtype=torch.long);offset=torch.zeros((B,N,1))
    history=torch.zeros((B,N),dtype=torch.bool)
    for i,(h,q) in enumerate(zip(rows,queries)):
        for tokens,buf,bmask,tmask in ((h,hb,hm,hv),(q,qb,qm,qv)):
            for j,w in enumerate(tokens):
                a=w[:WIDTH//2]+w[-WIDTH//2:] if len(w)>WIDTH else w
                buf[i,j,:len(a)]=torch.tensor(list(a));bmask[i,j,:len(a)]=True;tmask[i,j]=True
        for j,w in enumerate(h):
            for k,v in enumerate(q):
                equal[i,j,k]=w.lower()==v.lower() and any(65<=b<=90 or 97<=b<=122 or 48<=b<=57 for b in w)
        byte_map[i,:len(maps[i])]=torch.tensor(maps[i])
        offset[i,:len(maps[i]),0]=torch.tensor(offsets[i])
        history[i,:hist[i]]=True
    return {k:v.to(ids.device) for k,v in dict(hb=hb,qb=qb,hm=hm,qm=qm,hv=hv,qv=qv,
        equal=equal,byte_map=byte_map,offset=offset,history=history,
        active=torch.tensor(active,dtype=torch.bool)[:,None]).items()}

class Chat124(Chat123):
    def __init__(self):
        super().__init__()
        self.embed124=nn.Embedding(256,32)
        self.token124=nn.Linear(96,64)
        self.hist124=nn.GRU(64,64,batch_first=True,bidirectional=True)
        self.ask124=nn.GRU(64,64,batch_first=True,bidirectional=True)
        self.hproj124=nn.Linear(128,128)
        self.qproj124=nn.Linear(128,128)
        self.exchange124=nn.Linear(256,256,bias=False)
        self.rel124=nn.Sequential(nn.Linear(400,128),nn.GELU(),nn.Linear(128,64),nn.GELU())
        self.byte124=nn.Sequential(nn.Linear(99,64),nn.GELU(),nn.Linear(64,1,bias=False))  # common scalar energy cancels in softmax
        self.mix124=nn.Linear(6,1)
        nn.init.zeros_(self.mix124.weight);nn.init.constant_(self.mix124.bias,0.)
        self.scale123=0.
        self.scale124=0.

    def token_features124(self,ids,mask):
        z=self.embed124(ids)
        m=mask[...,None]
        mean=(z*m).sum(-2)/m.sum(-2).clamp_min(1)
        last=(mask.sum(-1)-1).clamp_min(0)
        edge=z.gather(-2,last[...,None,None].expand(*last.shape,1,32)).squeeze(-2)
        return self.token124(torch.cat((mean,z[:,:,0],edge),-1)).tanh()

    def encode124(self,ids,mask,valid,gru):
        z=self.token_features124(ids,mask)
        packed=nn.utils.rnn.pack_padded_sequence(z,valid.sum(-1).cpu(),batch_first=True,enforce_sorted=False)
        h,_=gru(packed)
        h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=valid.shape[1])
        return h

    def relation124(self,keys,ids,valid,t):
        h=self.encode124(t['hb'],t['hm'],t['hv'],self.hist124)
        q=self.encode124(t['qb'],t['qm'],t['qv'],self.ask124)
        hp=self.hproj124(h).tanh();qp=self.qproj124(q).tanh()
        scores=hp@qp.transpose(-1,-2)/math.sqrt(128.)
        eq=t['equal'].float()
        att=(scores+2.*eq).masked_fill(~t['qv'][:,None],-torch.inf).softmax(-1)
        read=att@q
        signed=torch.cat((h,read),-1)
        w=self.exchange124.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(signed+.5*F.linear(signed.tanh(),w)).chunk(2,-1)
        signed=torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1)
        matched=eq.any(-1).float()
        # Directional lexical-neighbor evidence is generic: every token,
        # not a hand-selected value, receives the same set of offsets.
        shifts=[]
        H=matched.shape[1]
        for k in (-6,-4,-3,-2,-1,0,1,2,3,4,6):
            at=torch.arange(H,device=ids.device)+k
            shifts.append(matched[:,at.clamp(0,H-1)]*((at>=0)&(at<H)))
        pos=torch.arange(H,device=ids.device)[None].expand(len(ids),-1)
        length=t['hv'].sum(-1,keepdim=True).clamp_min(1)
        relpos=pos/length
        feat=torch.cat((signed,h*read,torch.stack(shifts,-1),relpos[...,None],
            (1.-relpos)[...,None],att.amax(-1,keepdim=True),
            matched[...,None],t['hv'][...,None].float()),-1)
        tok=self.rel124(feat)
        ix=t['byte_map']
        local=tok.gather(1,ix[...,None].expand(-1,-1,64))
        # Generic per-byte boundary and inherited byte representation.
        raw=self.embed124(ids)
        off=t['offset']
        start=torch.cat((torch.ones_like(ids[:,:1],dtype=torch.bool),ids[:,:-1]==32),-1)
        f=torch.cat((local,raw,off,(off>0).float(),start[...,None].float()),-1)
        energy=self.byte124(f).squeeze(-1)
        return energy.masked_fill(~(t['history']&valid),-torch.inf)

    def adjust124(self,latent,keys,ids,valid,t):
        old=latent[:,:-1]
        history=t['history']&valid
        mass=(old*history).sum(-1,keepdim=True)
        p=old*history/mass.clamp_min(1e-300)
        energy=self.relation124(keys,ids,valid,t)
        new=energy.double().softmax(-1)
        feat=torch.cat((mass.float(),p.amax(-1,keepdim=True).float(),
              new.amax(-1,keepdim=True).float(),
              (p*new).sum(-1,keepdim=True).float(),
              (-(p*p.clamp_min(1e-300).log()).sum(-1,keepdim=True)).float()/6.,
              (-(new*new.clamp_min(1e-300).log()).sum(-1,keepdim=True)).float()/6.),-1)
        mix=self.scale124*self.mix124(feat).sigmoid().double()
        revised=torch.where(history,(1.-mix)*old+mix*mass*new,old)
        revised=torch.where(t['active']&(mass>0),revised,old)
        return torch.cat((revised,latent[:,-1:]),-1),new,mix

    def start120(self,anchor,path,ids,valid,keys,mask,q,lex=None):
        latent,addr,logit,delta=super().start120(anchor,path,ids,valid,keys,mask,q,lex)
        if self.scale124==0.:return latent,addr,logit,delta
        t=tokenize124(ids,valid,mask)
        revised,_,_=self.adjust124(latent,keys,ids,valid,t)
        return revised,addr,logit,delta

def selftest():
    torch.set_num_threads(2);torch.manual_seed(12401)
    parent=Chat123().eval().requires_grad_(False);parent.scale123=0.
    model=Chat124().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and all('124' in n for n in missing.missing_keys)
    rows=[(b'User: Alpha is abcxyz. Beta is pqrstu.\nAssistant: OK.\nUser: Recall beta.\nAssistant: ',b'pqrstu'+bytes([EOT]),'',''),
          (b'User: Return red.\nAssistant: ',b'red'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        old=parent(x,p);assert torch.equal(model(x,p),old)
        model.scale124=1.;z=model(x,p);prob=z.double().softmax(-1)
        assert torch.equal(z[1],old[1]) and not torch.equal(z[0,p[0]-1],old[0,p[0]-1])
        assert torch.isfinite(prob).all()
        torch.testing.assert_close(prob.sum(-1),torch.ones_like(prob[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,a,q=model.prefill(prompt);t,b,r=parent.prefill(prompt)
            torch.testing.assert_close(s[1].sum(-1),t[1].sum(-1))
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,prob[i,len(prompt)-1+j].numpy(),rtol=1e-4,atol=1e-6)
                previous=s[1].clone()
                s1,q1=model.advance(s,a,byte);s2,q2=model.advance(s,a,byte)
                assert torch.equal(previous,s[1]) and torch.equal(s1[1],s2[1])
                np.testing.assert_array_equal(q1,q2);s,q=s1,q1
        changed=x.clone();cut=int(p[0])+2;changed[0,cut:]=201
        torch.testing.assert_close(model(changed,p)[0,:cut],z[0,:cut])
        model.scale124=0.;assert torch.equal(model(x,p),old)
    model.scale124=1.
    for n,w in model.named_parameters():w.requires_grad_('124' in n)
    loss=F.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100);loss.backward()
    for n,w in model.named_parameters():
        if '124' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    print('v124: exact rollback, independent signed question/history field, preserved latent mass, causal rollout and isolated gradients passed',flush=True)
if __name__=='__main__':selftest()
