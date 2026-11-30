import torch, copy
from torch import nn
class Field(nn.Module):
    def __init__(self,seed=31,width=48,adaptive=True):
        super().__init__(); torch.manual_seed(seed); self.rnn=nn.GRU(1,width,batch_first=True); self.readout=nn.Linear(width,1)
        g=torch.Generator().manual_seed(seed+1000); w=self.rnn.weight_hh_l0
        self.register_buffer('mask',torch.rand(w.shape,generator=g)<.5); self.register_buffer('salience',torch.zeros_like(w)); self.adaptive=adaptive; self.updates=0; self.rewires=0; self.bits=0
        with torch.no_grad(): w.mul_(self.mask)
        self.opt=torch.optim.AdamW(self.parameters(),lr=.003,weight_decay=.0001)
    def forward(self,x,h=None):
        z,h=self.rnn(x.unsqueeze(-1),h); return self.readout(z).squeeze(-1),h
    def update(self,x,y,h):
        self.opt.zero_grad(set_to_none=True); z,h=self(x,h); loss=nn.functional.binary_cross_entropy_with_logits(z,y); loss.backward(); torch.nn.utils.clip_grad_norm_(self.parameters(),1.)
        w=self.rnn.weight_hh_l0
        with torch.no_grad(): self.salience.mul_(.9).add_(w.grad.abs(),alpha=.1); w.grad.mul_(self.mask)
        self.opt.step(); self.updates+=1; self.bits+=y.numel()
        with torch.no_grad():
            w.mul_(self.mask)
            if self.adaptive and self.updates%32==0:
                old=w.abs().masked_fill(~self.mask,float('inf')).argmin(1); new=self.salience.masked_fill(self.mask,-1).argmax(1); row=torch.arange(len(w)); valid=self.mask.any(1)&(~self.mask).any(1); row=row[valid]; old=old[valid]; new=new[valid]
                self.mask[row,old]=False; self.mask[row,new]=True; w[row,old]=0; w[row,new]=0; self.rewires+=len(row)
                for k in ('exp_avg','exp_avg_sq'): self.opt.state[w][k][row,old]=0; self.opt.state[w][k][row,new]=0
                self.salience[row,old]=0; self.salience[row,new]=0
        return h.detach(),float(loss.detach())
    def checkpoint(self): return dict(model=copy.deepcopy(self.state_dict()),optimizer=copy.deepcopy(self.opt.state_dict()),updates=self.updates,rewires=self.rewires,bits=self.bits,adaptive=self.adaptive)
    def restore(self,ck):
        self.load_state_dict(ck['model']); self.opt.load_state_dict(copy.deepcopy(ck['optimizer'])); self.updates=ck['updates']; self.rewires=ck['rewires']; self.bits=ck['bits']; self.adaptive=ck['adaptive']
    @torch.no_grad()
    def silence(self,prompt,steps):
        _,h=self(prompt.float()*2-1); first=self.readout(h[0]).squeeze(-1); tail,_=self(torch.zeros(len(prompt),steps-1),h); return torch.cat((first[:,None],tail),1)
    @torch.no_grad()
    def gates_off_silence(self,prompt,steps):
        _,h=self(prompt.float()*2-1); h=h[0]; out=[self.readout(h).squeeze(-1)]; wr,wz,wn=self.rnn.weight_hh_l0.chunk(3); br,bz,bn=self.rnn.bias_hh_l0.chunk(3); ir,iz,inn=self.rnn.bias_ih_l0.chunk(3); r=torch.sigmoid(ir+br); z=torch.sigmoid(iz+bz)
        for _ in range(steps-1):
            n=torch.tanh(inn+r*(h@wn.T+bn)); h=(1-z)*n+z*h; out.append(self.readout(h).squeeze(-1))
        return torch.stack(out,1)
