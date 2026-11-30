import json,math,sys
from pathlib import Path
import torch,numpy as np
from hierarchy import AbstractField
from foundation import load as load_model
from slow_field import SlowField
from probabilistic import evaluate,generate_bits
from curriculum import bits,evalsets
from probe import score

torch.set_num_threads(1)
def load(arm,stage):
 return load_model(arm,torch.load(f'{arm}/{stage}.pt',weights_only=True)).eval()
@torch.no_grad()
def delayed_swap(f):
 d=bits(Path('new_test.txt'));rng=np.random.default_rng(23031);N=384;pos=rng.integers(32,len(d)//8-16,N)*8;ctx=torch.tensor(np.stack([d[p-256:p] for p in pos])).float()*2-1;target=torch.tensor(np.stack([d[p:p+64] for p in pos])).float();noise=torch.tensor(rng.integers(0,2,(N,128))).float()*2-1;_,h=f(ctx);_,wrong=f(ctx.roll(1,0));out={}
 def loss(h):
  z,_=f(target[:,:-1]*2-1,h);z=torch.cat([f.state_logits(h),z],1);return torch.nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none').mean(1)/math.log(2)
 for gap in [0,8,32,64,128]:
  a,b=(f(noise[:,:gap],h)[1],f(noise[:,:gap],wrong)[1]) if gap else (h,wrong);v=loss(a);r={}
  for i in list(range(48,a.shape[-1],16))+[-1]:
   s=a.clone();sl=slice(i,i+16) if i>=0 else slice(48,None);s[:,:,sl]=b[:,:,sl];delta=(loss(s)-v).numpy();r[str(i)]={'mean_delta_bpb':float(delta.mean()*8),'se_bpb':float(delta.std(ddof=1)/np.sqrt(N)*8)}
  out[str(gap)]=r
 return out
@torch.no_grad()
def readout_ablation(f):
 sets=evalsets(bits(Path('dev.txt')),906);before=score(f,sets[1])['bits_per_bit'];out={}
 for name,w in [('bank1',f.memory_read.weight),('bank2',f.abstract_read.weight[:,:16]),('bank3',f.abstract_read.weight[:,16:])]+([('bank4',f.new_read.weight[:,:16]),('bank5',f.new_read.weight[:,16:]),('new_banks',f.new_read.weight)] if hasattr(f,'new_read') else []):
  saved=w.clone();w.zero_();after=score(f,sets[1])['bits_per_bit'];w.copy_(saved);out[name]={'norm':float(saved.norm()),'loss_increase':after-before}
 return out
@torch.no_grad()
def drift(f):
 raw=Path('new_test.txt').read_bytes();bb=np.unpackbits(np.frombuffer(raw,dtype=np.uint8));rng=np.random.default_rng(21101);idx=rng.choice(np.arange(32,len(raw)-65),128,replace=False);x=torch.tensor(np.stack([bb[i*8-256:i*8] for i in idx]));v=np.packbits(generate_bits(f,x,512,21102,4).numpy(),axis=1);printable=((v>=32)&(v<=126))|np.isin(v,[9,10,13]);return [float(printable[:,i:i+8].mean()) for i in range(0,64,8)]
stage=sys.argv[1] if len(sys.argv)>1 else 'latest';out={}
for arm in ([sys.argv[2]] if len(sys.argv)>2 else ['control','serial','branching']):
 f=load(arm,stage);out[arm]={'bits':f.bits,'readout_ablation':readout_ablation(f),'delayed_swap':delayed_swap(f),'probabilistic':evaluate(f,Path('new_test.txt').read_bytes(),n=512,samples=8),'printable_windows':drift(f)};Path(f'evaluation_{stage}_{sys.argv[2] if len(sys.argv)>2 else "all"}.json').write_text(json.dumps(out,indent=2));print(arm,stage,'done',flush=True)
