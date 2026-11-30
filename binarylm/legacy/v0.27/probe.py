import os,sys,json,time
from pathlib import Path
import numpy as np,torch
from field import Field
ROOT=Path(__file__).resolve().parent
B,T=32,64
def rawbits(p):return np.unpackbits(np.fromfile(p,dtype=np.uint8))
def stream(n,fraction,span,payload,rng,noise):
 a=noise[:n].copy(); i=int(rng.integers(0,span)); filled=0
 while i<n:
  k=min(int(rng.integers(span//2,span*3//2+1)),n-i,len(payload)); p=int(rng.integers(0,len(payload)-k+1)); a[i:i+k]=payload[p:p+k]; filled+=k; i+=k+int(rng.geometric(1/max(1,span*(1-fraction)/fraction)))
 return a,filled/n
@torch.no_grad()
def score(f,a):
 y=torch.from_numpy(a.reshape(B,-1).copy()).float(); h=None; prev=torch.zeros(B,1); loss=hits=n=0
 for p in range(0,y.shape[1],T):
  yy=y[:,p:p+T]; x=torch.cat([prev,yy[:,:-1]*2-1],1); z,h=f(x,h); prev=yy[:,-1:]*2-1; loss+=float(torch.nn.functional.binary_cross_entropy_with_logits(z,yy,reduction='sum')); hits+=int(((z>=0)==yy.bool()).sum()); n+=yy.numel()
 return dict(accuracy=hits/n,bits_per_bit=loss/n/np.log(2),n=n)
@torch.no_grad()
def space_probe(f,payload,mixed_prefix=False):
 rng=np.random.default_rng(44); byte=np.packbits(payload); space=np.flatnonzero(byte==32); other=np.flatnonzero(byte!=32); space=space[(space>=20)&(space<len(byte)-1)]; other=other[(other>=20)&(other<len(byte)-1)]; n=min(48,len(space),len(other)); idx=np.r_[rng.choice(space,n,replace=False),rng.choice(other,n,replace=False)]; targets=torch.from_numpy(byte[idx].astype(np.int64)); contexts=np.stack([payload[8*j-128:8*j] for j in idx]); 
 if mixed_prefix:
  for row in contexts:
   k=int(rng.integers(8,80)); row[:k]=rng.integers(0,2,k,dtype=np.uint8)
 _,h=f(torch.from_numpy(contexts.copy()).float()*2-1); bits=torch.from_numpy(np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1)).float(); lp=[]
 for k in range(0,len(idx),8):
  hh=h[:,k:k+8].repeat_interleave(256,dim=1); bb=bits.repeat(min(8,len(idx)-k),1); zz,_=f(bb[:,:7]*2-1,hh); logits=torch.cat([f.readout(hh[0]),zz],1); l=-torch.nn.functional.binary_cross_entropy_with_logits(logits,bb,reduction='none').sum(1); lp.append(l.reshape(-1,256))
 lp=torch.cat(lp); ranks=(lp>lp[:,32:33]).sum(1)+1; probs=lp[:,32].exp(); true_ranks=(lp>lp.gather(1,targets[:,None])).sum(1)+1; auc=float(((probs[:n,None]>probs[None,n:]).float()+.5*(probs[:n,None]==probs[None,n:]).float()).mean()); shifted=np.stack([payload[8*j-128+s:8*j+s] for j,s in zip(idx,rng.integers(1,8,len(idx)))]); _,hs=f(torch.from_numpy(shifted.copy()).float()*2-1); bb=bits[32:33].repeat(len(idx),1); zz,_=f(bb[:,:7]*2-1,hs); shift_lp=-torch.nn.functional.binary_cross_entropy_with_logits(torch.cat([f.readout(hs[0]),zz],1),bb,reduction='none').sum(1)
 return dict(n_space=n,n_other=n,space_auc=auc,space_mean_probability=float(probs[:n].mean()),other_mean_probability=float(probs[n:].mean()),space_mean_rank=float(ranks[:n].float().mean()),space_top1=float((ranks[:n]==1).float().mean()),space_top5=float((ranks[:n]<=5).float().mean()),byte_top1=float((true_ranks==1).float().mean()),byte_top5=float((true_ranks<=5).float().mean()),offphase_space_probability=float(shift_lp.exp().mean()),aligned_space_probability=float(probs.mean()))
def main():
 seed=int(sys.argv[1]); old=Path(sys.argv[2]); out=ROOT/f'run{seed}'; out.mkdir(exist_ok=True); torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
 f=Field(seed); ck=torch.load(old/f'run{seed}/mixed.pt',weights_only=True); f.restore(ck); h=ck['lane_state']; old_stream=rawbits(old/f'inputs/protected{seed}/mixed.bin').reshape(B,-1); prev=torch.from_numpy(old_stream[:,-1:].copy()).float()*2-1
 train=rawbits(ROOT/'demo_train.txt'); dev=rawbits(ROOT/'demo_dev.txt'); ndev=65536; rng=np.random.default_rng(seed+5400); path=out/'dev_noise.bin'; path.write_bytes(os.urandom(2*ndev//8)); nd=rawbits(path); mixed,_=stream(ndev,.45,448,dev,rng,nd[:ndev]); clean=np.tile(dev,(ndev+len(dev)-1)//len(dev))[:ndev]; rows=[]
 def record(stage,frac,span,loss):
  r=dict(stage=stage,total_bits=f.bits,updates=f.updates,rewires=f.rewires,actual_payload_fraction=frac,span=span,train_nats=loss,mixed=score(f,mixed),clean=score(f,clean),iid=score(f,nd[ndev:]),space=space_probe(f,dev)); rows.append(r); (out/'report.json').write_text(json.dumps(rows,indent=2)); print(json.dumps(r),flush=True)
 record('inherited',None,None,None)
 for i,(fraction,span,n) in enumerate([(.35,256,1048576),(.50,768,1048576),(.65,2048,2097152),(.80,4096,2097152)],1):
  path=out/f'noise{i}.bin'; path.write_bytes(os.urandom(n//8)); a,frac=stream(n,fraction,span,train,rng,rawbits(path)); (out/f'stream{i}.bin').write_bytes(np.packbits(a).tobytes()); y=torch.from_numpy(a.reshape(B,-1).copy()).float(); start=time.time(); total=0
  for p in range(0,y.shape[1],T):
   yy=y[:,p:p+T]; x=torch.cat([prev,yy[:,:-1]*2-1],1); h,loss=f.update(x,yy,h); prev=yy[:,-1:]*2-1; total+=loss
  torch.save(dict(**f.checkpoint(),lane_state=h,previous_bit=prev,stage=i),out/'latest.pt'); record(f'layer{i}',frac,span,total/(y.shape[1]//T)); print('seconds',time.time()-start,flush=True)
if __name__=='__main__':main()
