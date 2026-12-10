import json, numpy as np
from segment314 import fit,forecast,prior,Online
from predictive_operators import Operators
from morphology import Grammar
from pathlib import Path

def score(p,b):
 p=np.clip(p,1e-8,1-1e-8);return float(-np.mean(np.log2(np.where(b,p,1-p))))
def gen(rng,n,words):
 a=[];y=[]
 for i in rng.integers(len(words),size=n):
  w=words[i];a.extend(map(int,w));y.extend([0]*(len(w)-1)+[1])
 return np.array(a,np.int64),np.array(y)
def main():
 rows=[];words=['001','0110','10111','110001','1110101'];L=8
 for seed in range(5):
  rng=np.random.default_rng(31400+seed);x,_=gen(rng,2000,words);y,b=gen(rng,1200,words);x=x[2:-3];y,b=y[1:-2],b[1:-2];w,tr=fit(x,L,60,.8);p,bound=forecast(y,w,L);sl=slice(128,None);pred=bound[sl]>.5;truth=b[sl]>0;tp=np.sum(pred&truth);f1=2*tp/max(1,np.sum(pred)+np.sum(truth));codes=[int('1'+v,2) for v in words];top=np.argsort(w)[-5:][::-1];ctx=Operators();ctx.run(x);cp=ctx.run(y);g=Grammar(maxlen=8);g.run(x);gp=g.run(y)[0];dense,_=fit(x,L,60,0.);dp,_=forecast(y,dense,L);sw=w.copy()
  for j in range(1,L+1):sw[1<<j:1<<(j+1)]=np.roll(sw[1<<j:1<<(j+1)],1)
  sp,_=forecast(y,sw,L);row=dict(seed=seed,em=score(p[sl],y[sl]),dense=score(dp[sl],y[sl]),scramble=score(sp[sl],y[sl]),context=score(cp[sl],y[sl]),legacy=score(gp[sl],y[sl]),f1=float(f1),top=[bin(int(z))[3:] for z in top],true_mass=float(w[codes].sum()),trace=tr,train_bits=len(x),test_bits=len(y[sl]));rows.append(row);print(row['seed'],{k:row[k] for k in ('em','dense','context','legacy','f1','true_mass','top')},flush=True)
 Path('results314/synthetic.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
