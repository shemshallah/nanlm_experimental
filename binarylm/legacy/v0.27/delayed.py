import os, re, json, hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from curriculum import Field, B,T,bits,evalsets,record
from layered_environment import enc,pools
from boundary_environment import make_pair

def pool(data):
 g=defaultdict(list)
 for w in re.findall(rb'[A-Za-z]{4,10}',data):
  for k in range(2,len(w)-1):g[k,len(w)-k].append((w[:k],w[k:]+b' '))
 return {k:sorted(set(v)) for k,v in g.items() if len({p for p,s in v})>1 and len({s for p,s in v})>1}

def stream_pair(raw,seed,g,gaps):
 rng=np.random.default_rng(seed);keys=list(g);a=raw.copy();b=raw.copy();N=len(raw);count=0
 # Preserve 75% of original variable-boundary exposure.
 _,_,base,_=make_pair(raw,seed,bits(Path('train.txt')),bits(Path('nursery.txt')),pools());a=base.copy();b=base.copy()
 for block in rng.choice(N//4096,N//4096//4,replace=False):
  lo=int(block)*4096;hi=lo+4096;a[lo:hi]=raw[lo:hi];b[lo:hi]=raw[lo:hi];i=lo+int(rng.integers(1,24))
  while i<hi:
   k=keys[int(rng.integers(len(keys)))];v=g[k];x,y=rng.integers(len(v),size=2);p,s=v[x];q,t=v[y];
   if p==q or s==t:continue
   gap=int(rng.choice(gaps));tail=int(rng.integers(16,97));pl=len(p)*8;sl=len(s)*8
   if i+2*(pl+sl+gap+tail)>hi:break
   for pref,sa,sb in [(p,s,t),(q,t,s)]:
    a[i:i+pl]=b[i:i+pl]=enc(pref);i+=pl+gap;a[i:i+sl]=enc(sa);b[i:i+sl]=enc(sb);i+=sl+tail;count+=1
 assert a.sum()==b.sum();return a,b,count

@torch.no_grad()
def probe(f,g,n=512):
 out={};keys=list(g)
 for gap in [0,1,2,4,8,16,32]:
  rng=np.random.default_rng(17831);cs=[];ws=[];ts=[];ls=[]
  for _ in range(n):
   k=keys[int(rng.integers(len(keys)))];v=g[k];a,b=rng.integers(len(v),size=2);p,s=v[a];q,_=v[b];noise=rng.integers(0,2,128,dtype=np.uint8);pad=80-len(p)*8;cs.append(np.r_[noise[:pad],enc(p),noise[96:96+gap]]);ws.append(np.r_[noise[:pad],enc(q),noise[96:96+gap]]);t=enc(s);ls.append(len(t));ts.append(np.pad(t,(0,80-len(t))))
  t=torch.tensor(np.stack(ts)).float();mask=torch.arange(80)[None,:]<torch.tensor(ls)[:,None]
  def score(c):
   _,h=f(torch.tensor(np.stack(c)).float()*2-1);z,_=f(t[:,:-1]*2-1,h);z=torch.cat([f.readout(h[0]),z],1);l=torch.nn.functional.binary_cross_entropy_with_logits(z,t,reduction='none')/np.log(2);return (l*mask).sum(1)/mask.sum(1)*8,float(l[mask].mean()*8)
  x,xx=score(cs);y,yy=score(ws);d=(y-x).numpy();boot=np.array([d[rng.integers(0,n,n)].mean() for _ in range(400)]);out[str(gap)]=dict(correct_bpb=xx,wrong_bpb=yy,advantage=yy-xx,mean=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
 return out

def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--chunks',type=int,default=6);ap.add_argument('--bits',type=int,default=2**20);args=ap.parse_args()
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 ck=torch.load('start.pt',weights_only=True);g=pool(Path('train.txt').read_bytes()+b'\n'+Path('nursery.txt').read_bytes());test=pool(Path('new_test.txt').read_bytes());words={p+s for v in g.values() for p,s in v};test={k:[(p,s) for p,s in v if p+s not in words] for k,v in test.items()};test={k:v for k,v in test.items() if len(v)>1};dev=bits(Path('dev.txt'));sets=evalsets(dev,906);out={'novel_word_splits':sum(map(len,test.values())),'rows':[]};states={};models={}
 for name in ['linked','shuffled']:
  f=Field();f.restore(ck);models[name]=f;states[name]=(ck['lane_state'].clone(),ck['previous_bit'].clone())
 def measure(f):return dict(validation=record(f,dev,sets,'eval',{}),probe=probe(f,test),train_probe=probe(f,g))
 out['start']=measure(models['linked']);print('START',out['start']['validation']['clean'],flush=True)
 for i in range(args.chunks):
  gaps=[0,1] if i<2 else [0,1,2,4] if i<4 else [0,1,2,4,8,16];raw=np.unpackbits(np.frombuffer(os.urandom(args.bits//8),dtype=np.uint8));a,b,count=stream_pair(raw,161000+i,g,gaps);Path(f'noise_{i}.bin').write_bytes(np.packbits(raw).tobytes());row={'chunk':i+1,'gaps':gaps,'episodes':count,'arms':{}}
  for name,v in [('linked',a),('shuffled',b)]:
   f=models[name];h,prev=states[name];Path(f'{name}_{i}.bin').write_bytes(np.packbits(v).tobytes());y=torch.from_numpy(v.reshape(B,-1).copy()).float();losses=[]
   for pos in range(0,y.shape[1],T):
    yy=y[:,pos:pos+T];x=torch.cat((prev,yy[:,:-1]*2-1),1);h,loss=f.update(x,yy,h);prev=yy[:,-1:]*2-1;losses.append(loss)
   states[name]=(h,prev);torch.save(dict(**f.checkpoint(),lane_state=h,previous_bit=prev,chunk=ck['chunk']+i+1),f'{name}_{i}.pt');r=measure(f);r['train_loss']=float(np.mean(losses)/np.log(2));row['arms'][name]=r;print(i+1,name,f.bits,r['validation']['clean']['bits_per_bit'],{k:round(v['advantage'],4) for k,v in r['probe'].items()},flush=True)
  out['rows'].append(row);Path('report.json').write_text(json.dumps(out,indent=2));start=out['start']['validation']['clean']['bits_per_bit'];bad=any(not np.isfinite(r['train_loss']) or r['validation']['clean']['bits_per_bit']>start+.065 or r['validation']['iid']['bits_per_bit']>1.06 for r in row['arms'].values());bad3=len(out['rows'])>=3 and any(all(x['arms'][name]['validation']['clean']['bits_per_bit']>start+.03 for x in out['rows'][-3:]) for name in models)
  if bad or bad3:out['stopped']='loss guard';Path('report.json').write_text(json.dumps(out,indent=2));break
if __name__=='__main__':main()
