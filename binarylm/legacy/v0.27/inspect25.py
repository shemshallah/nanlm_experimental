"""Readout-mean clamp and long-gap causal diagnostics (external, no training).
A zero-readout ablation can remove a nearly constant bias. Mean clamping preserves
that mean contribution while removing its context-dependent component.
"""
import argparse, math, json
from pathlib import Path
import numpy as np, torch
from foundation import load
from curriculum import bits,evalsets
from probe import score

def readouts(f):
 return [('memory_read', f.memory_read, [16]), ('abstract_read',f.abstract_read,[16,16])] + ([('new_read',f.new_read,[16,16])] if hasattr(f,'new_read') else [])
@torch.no_grad()
def clamp(f):
 means={};hooks=[];sums={};squares={};n={}
 # Use a fixed independent portion of TRAIN for mean estimates, not validation.
 train=bits(Path('train.txt'))[131072:262144];x=torch.tensor(train.reshape(32,-1).copy()).float()*2-1
 for name,m,_ in readouts(f):
  def capture(mod,inp,name=name):
   a=inp[0].detach().reshape(-1,inp[0].shape[-1]).double();sums[name]=sums.get(name,0)+a.sum(0);squares[name]=squares.get(name,0)+(a*a).sum(0);n[name]=n.get(name,0)+len(a)
  hooks.append(m.register_forward_pre_hook(capture))
 h=None
 for p in range(0,x.shape[1],64):_,h=f(x[:,p:p+64],h)
 for k in hooks:k.remove()
 means={k:(v/n[k]).float() for k,v in sums.items()};sets=evalsets(bits(Path('dev.txt')),906);out={};bank=0
 for name,m,widths in readouts(f):
  for j,w in enumerate(widths):
   bank+=1;lo=j*16;hi=lo+w;mu=means[name][lo:hi];weight=m.weight.detach()[0,lo:hi];var=(squares[name]/n[name]-(sums[name]/n[name])**2)[lo:hi].clamp_min(0)
   out[str(bank)]={'calibration_mean_logit':float(weight@mu),'calibration_state_variance':float(var.sum()),'readout_norm':float(weight.norm()),'sets':{}}
   for key,s in zip(['mixed','clean','iid'],sets):
    before=score(f,s)['bits_per_bit']
    def replace(mod,args,out):
     return out+((mu-args[0][...,lo:hi])*mod.weight[0,lo:hi]).sum(-1,keepdim=True)
    hook=m.register_forward_hook(replace)
    try:clamped=score(f,s)['bits_per_bit']
    finally:hook.remove()
    old=m.weight[:,lo:hi].clone();m.weight[:,lo:hi].zero_()
    try:zero=score(f,s)['bits_per_bit']
    finally:m.weight[:,lo:hi].copy_(old)
    out[str(bank)]['sets'][key]={'baseline':before,'mean_clamp_delta':clamped-before,'zero_delta':zero-before}
 return out
@torch.no_grad()
def gaps(f):
 d=bits(Path('new_test.txt'));rng=np.random.default_rng(25351);N=512;pos=rng.choice(np.arange(32,len(d)//8-16),N,replace=False)*8;ctx=torch.tensor(np.stack([d[p-256:p] for p in pos])).float()*2-1;target=torch.tensor(np.stack([d[p:p+64] for p in pos])).float();noise=torch.tensor(rng.integers(0,2,(N,2048),dtype=np.uint8)).float()*2-1;_,a=f(ctx);b=a.roll(1,1).clone();out={};prev=0
 def loss(h):
  z,_=f(target[:,:-1]*2-1,h);z=torch.cat([f.state_logits(h),z],1);return torch.nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none').mean(1)*8/math.log(2)
 for g in [0,8,32,64,128,256,512,1024,2048]:
  for start in range(prev,g,64):
   v=noise[:,start:min(g,start+64)];_,a=f(v,a);_,b=f(v,b)
  prev=g;v=loss(a);r={};slices=[('all',slice(48,None))]+[(f'bank{(i-48)//16+1}',slice(i,i+16)) for i in range(48,a.shape[-1],16)]
  if a.shape[-1]==128:slices.append(('new_banks',slice(96,128)))
  for name,sl in slices:
   h=a.clone();h[:,:,sl]=b[:,:,sl];delta=(loss(h)-v).numpy();r[name]={'mean_bpb':float(delta.mean()),'se_bpb':float(delta.std(ddof=1)/np.sqrt(N)),'n':N}
  out[str(g)]=r
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('arm',choices=['serial','control']);p.add_argument('checkpoint');p.add_argument('out');p.add_argument('--skip-gaps',action='store_true');a=p.parse_args();torch.set_num_threads(1);f=load(a.arm,torch.load(a.checkpoint,weights_only=True)).eval();out={'bits':f.bits,'clamp':clamp(f)}
 if not a.skip_gaps:out['gaps']=gaps(f)
 Path(a.out).write_text(json.dumps(out,indent=2));print(a.arm,f.bits,[(k,v['sets']['clean']['mean_clamp_delta']) for k,v in out['clamp'].items()],flush=True)
