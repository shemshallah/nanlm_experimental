import numpy as np,json
from pathlib import Path
from synthetic314 import gen,score
from segment314 import fit
from robust314 import Robust

def main():
 rows=[];words=['001','0110','10111','110001','1110101']
 for noise in (.0,.01,.05,.10):
  for seed in range(3):
   rng=np.random.default_rng(31700+seed);x,_=gen(rng,2000,words);y,b=gen(rng,1200,words);x=x[2:-3];y,b=y[1:-2],b[1:-2];x^=(rng.random(len(x))<noise);y^=(rng.random(len(y))<noise);w,_=fit(x,8,60,.8);r=dict(noise=noise,seed=seed,train_bits=len(x),test_bits=len(y)-128)
   for name,eps,learn in [('deterministic',0.,False),('fixed',.02,False),('learned',.02,True)]:
    m=Robust(w,8,eps);m.fit(x,15,learn);p,bd=m.run(y);sl=slice(128,None);pred=bd[sl]>.5;truth=b[sl]>0;f1=2*np.sum(pred&truth)/max(1,np.sum(pred)+np.sum(truth));r[name]=dict(loss=score(p[sl],y[sl]),f1=float(f1),eps=m.eps)
   rows.append(r);print(r,flush=True)
 Path('results314/robust.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
