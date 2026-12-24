import json,time,torch,numpy as np,torch.nn.functional as F
from types import SimpleNamespace
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits
from scripts.train_unified_joint_1h import canonical_logits, nt_logits, bytm_dual_view_logits, CorpusSampler
LN2=np.log(2.0); p='/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt'
sys=SSCFUnifiedExternalByteSystem(p,device='cuda',load_external=True)
head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().eval()
cfg=sys.external_config
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']
bytm_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']
nt=sys._backbones['notokenlm'][1]; by=sys._backbones['bytelm'][1]
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
B,T=4,2048; cal_lo=17_500_000
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
def get_bits(seg_np):
 seg=torch.from_numpy(seg_np.astype(np.int64)).cuda(); tgt=seg[:,1:]
 with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lgs={'canonical':canonical_logits(sys,seg,use_autocast=False)}
  for v in nt_views: lgs[str(v['id'])]=nt_logits(nt,v,seg,use_autocast=False)
  dual=bytm_dual_view_logits(by,seg,[56,64])
  lgs['bytelm56']=dual[56][:,1:]; lgs['bytelm64']=dual[64][:,1:]
 bits=[]; names=list(lgs.keys())
 for k in names:
  tname={'bytelm56':'bytelm56','bytelm64':'static'}.get(k,k)
  t=float(head.temps[tname].detach().cpu().exp()) if tname in head.temps else 1.0
  bits.append(torch_logits_to_bit_logits(lgs[k],tgt,t).half())
 return torch.stack(bits,0), bytes_to_bits(tgt).half(), names
t0=time.monotonic(); zb,yb,names=get_bits(segs); print('calib bits',round(time.monotonic()-t0,2),flush=True)
args=SimpleNamespace(wiki_train='/home/ubuntu/data/v3data/wiki.train.raw',general_dir='/home/ubuntu/data/general_train',
 seq=T,wiki_weight=0.5,cal_lo=cal_lo,cal_hi=17_508_192,holdout_bytes=2_000_000,seed=9101,domain_weights='')
sam=CorpusSampler(args)
tr_z=[]; tr_y=[]
for i in range(24):
 sb,_=sam.sample_batch(B); z,y,_=get_bits(sb.numpy().astype(np.uint8)); tr_z.append(z); tr_y.append(y)
 if i%4==0: print('cached',i,round(time.monotonic()-t0,1),flush=True)
tr_z=torch.stack(tr_z,0); tr_y=torch.stack(tr_y,0)
N=tr_z.shape[0]; E=len(names); dev='cuda'
zall=tr_z.permute(0,2,3,1,4).reshape(-1,E,8).float().to(dev)
yall=tr_y.permute(0,2,1,3).reshape(-1,8).float().to(dev)
zc=zb.permute(1,2,0,3).reshape(-1,E,8).float().to(dev)
yc=yb.reshape(-1,8).float().to(dev)
print('shapes',zall.shape,yall.shape,zc.shape,flush=True)
def bpb(out,y): return float(F.binary_cross_entropy_with_logits(out.float(),y.float()).item()/LN2*8.0)
def prefix_bits(y):
 M=y.shape[0]; out=torch.zeros(M,8,8,device=y.device)
 for b in range(8):
  for j in range(b): out[:,b,j]=y[:,j]
 return out
pref_train=prefix_bits(yall); pref_cal=prefix_bits(yc)
class LinBit(torch.nn.Module):
 def __init__(self): super().__init__(); self.w=torch.nn.Parameter(torch.ones(E,8)/E); self.b=torch.nn.Parameter(torch.zeros(8))
 def forward(self,z,y): return (z*self.w.unsqueeze(0)).sum(1)+self.b
class PrefixGate(torch.nn.Module):
 def __init__(self):
  super().__init__(); self.w=torch.nn.Parameter(torch.ones(8,256,E)/E); self.b=torch.nn.Parameter(torch.zeros(8,256))
 def forward(self,z,y):
  M=z.shape[0]; out=torch.empty(M,8,device=z.device)
  for b in range(8):
   pref=torch.zeros(M,dtype=torch.long,device=z.device)
   for j in range(b): pref=(pref<<1)|(y[:,j]>0.5).long()
   # fix broadcasting for b loop
   out[:,b]=(z[:,:,b]*self.w[b,pref]).sum(-1)+self.b[b,pref]
  return out
class MLPGate(torch.nn.Module):
 def __init__(self,hid=64):
  super().__init__(); inp=E+8+8+4
  self.net=torch.nn.Sequential(torch.nn.Linear(inp,hid),torch.nn.GELU(),torch.nn.Linear(hid,hid),torch.nn.GELU(),torch.nn.Linear(hid,1))
  self.bit_oh=torch.nn.functional.one_hot(torch.arange(8),8).float().to(dev)
 def forward(self,z,y,pref):
  M=z.shape[0]; outs=[]
  for b in range(8):
   zb=z[:,:,b]
   feats=[zb, self.bit_oh[b].unsqueeze(0).expand(M,-1), pref[:,b,:],
          zb.mean(1,keepdim=True), zb.std(1,unbiased=False,keepdim=True),
          zb.amax(1,keepdim=True), zb.amin(1,keepdim=True)]
   outs.append(self.net(torch.cat(feats,1)).squeeze(-1))
  return torch.stack(outs,1)
def train_eval(model,steps=400,lr=1e-3,batch=1024):
 opt=torch.optim.Adam(model.parameters(),lr=lr); M=zall.shape[0]
 for s in range(steps):
  idx=torch.randint(0,M,(batch,),device=dev)
  out=model(zall[idx],yall[idx],pref_train[idx]) if isinstance(model,MLPGate) else model(zall[idx],yall[idx])
  loss=F.binary_cross_entropy_with_logits(out,yall[idx])
  opt.zero_grad(); loss.backward(); opt.step()
 with torch.no_grad():
  outs=[]
  for i in range(0,zc.shape[0],4096):
   z=zc[i:i+4096]; yy=yc[i:i+4096]; pp=pref_cal[i:i+4096]
   outs.append(model(z,yy,pp) if isinstance(model,MLPGate) else model(z,yy))
  out=torch.cat(outs,0)
  return bpb(out,yc)
print('NAMES',names,flush=True)
print('BITAVG_CALIB',round(bpb(zc.mean(1),yc),6),flush=True)
for label,model,steps,lr in [('linbit',LinBit(),500,0.01),('prefixgate',PrefixGate(),500,0.01),('mlp64',MLPGate(64),600,2e-3),('mlp128',MLPGate(128),600,2e-3)]:
 model=model.to(dev); t0=time.monotonic(); val=train_eval(model,steps=steps,lr=lr)
 print('EVAL',label,round(val,6),'sec',round(time.monotonic()-t0,1),flush=True)
