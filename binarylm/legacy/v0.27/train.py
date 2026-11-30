import os,json,time,hashlib,argparse
from pathlib import Path
import numpy as np,torch
from field import Field
from probe import score,space_probe,stream
ROOT=Path(__file__).resolve().parent
B,T=32,64; CHUNK=2**21
def bits(p):return np.unpackbits(np.fromfile(p,dtype=np.uint8))
def environment(n,seed,stage,train,nursery,noise):
 rng=np.random.default_rng(seed); a=noise.copy(); total=repeats=0
 frac,lo,hi,nursery_frac,maxrep=[(.36,24,192,.68,4),(.42,64,512,.55,4),(.46,128,1536,.4,3),(.50,256,4096,.25,2)][stage]; i=int(rng.integers(1,hi))
 while i<n:
  src=nursery if rng.random()<nursery_frac else train
  k=int(rng.integers(lo,hi+1)); off=int(rng.integers(0,len(src)-k)); fragment=src[off:off+k]; count=int(rng.integers(1,maxrep+1))
  for j in range(count):
   if i>=n:break
   take=min(k,n-i);a[i:i+take]=fragment[:take];total+=take;repeats+=int(j>0);i+=take+int(rng.geometric(1/max(1,k*(1-frac)/frac)))
 return a,total/n,repeats
def evalsets(src,seed):
 rng=np.random.default_rng(seed);n=65536;noise=rng.integers(0,2,n,dtype=np.uint8);mixed,_=stream(n,.45,768,src,np.random.default_rng(seed+1),noise);return mixed,src[:n],noise
def record(f,dev,sets,label,extra):
 r=dict(stage=label,total_bits=f.bits,updates=f.updates,rewires=f.rewires,**extra);r.update({k:score(f,a) for k,a in zip(('mixed','clean','iid'),sets)});r['space']=space_probe(f,dev,True);return r
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--chunks',type=int,default=47);ap.add_argument('--threads',type=int,default=2);ap.add_argument('--resume',action='store_true');ap.add_argument('--seconds',type=float,default=0);args=ap.parse_args();torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True)
 f=Field(31);out=ROOT/'run';out.mkdir(exist_ok=True);train=bits(ROOT/'train.txt');nursery=bits(ROOT/'nursery.txt');dev=bits(ROOT/'dev.txt');sets=evalsets(dev,906);start=time.monotonic();report=out/'report.json';latest=out/'latest.pt'
 if args.resume:ck=torch.load(latest,weights_only=True);rows=json.loads(report.read_text());i0=ck['chunk']
 else:ck=torch.load(ROOT/'birth_resume.pt',weights_only=True);i0=0;rows=[]
 f.restore(ck);h=ck['lane_state'];prev=ck['previous_bit']
 def save_report():report.write_text(json.dumps(rows,indent=2))
 if not rows:rows.append(record(f,dev,sets,'inherited',{}));save_report();print(json.dumps(rows[-1]),flush=True)
 for i in range(i0,args.chunks):
  stage=min(3,i//5);n=CHUNK;noise=np.unpackbits(np.frombuffer(os.urandom(n//8),dtype=np.uint8));a,frac,reps=environment(n,606000+i,stage,train,nursery,noise);path=out/f'stream_{i+1:03}.bin';path.write_bytes(np.packbits(a).tobytes());y=torch.from_numpy(a.reshape(B,-1).copy()).float();t0=time.monotonic();losses=[]
  for p in range(0,y.shape[1],T):
   yy=y[:,p:p+T];x=torch.cat((prev,yy[:,:-1]*2-1),1);h,loss=f.update(x,yy,h);prev=yy[:,-1:]*2-1;losses.append(loss)
  c=dict(**f.checkpoint(),lane_state=h,previous_bit=prev,chunk=i+1);tmp=out/'tmp.pt';torch.save(c,tmp);tmp.replace(latest)
  r=record(f,dev,sets,f'chunk{i+1}',dict(curriculum=stage+1,structured_fraction=frac,repeat_fragments=reps,train_bits_per_bit=float(np.mean(losses)/np.log(2)),seconds=time.monotonic()-t0,stream_sha256=hashlib.sha256(path.read_bytes()).hexdigest()));rows.append(r);save_report();print(json.dumps(r),flush=True)
  if r['mixed']['bits_per_bit']<=min(x['mixed']['bits_per_bit'] for x in rows):torch.save(c,out/'best_mixed.pt')
  if r['clean']['bits_per_bit']<=min(x['clean']['bits_per_bit'] for x in rows):torch.save(c,out/'best_clean.pt')
  if args.seconds and time.monotonic()-start>=args.seconds:break
if __name__=='__main__':main()
