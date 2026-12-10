import numpy as np,json
from pathlib import Path
from synthetic314 import gen,score
from segment314 import fit,forecast
from predictive_operators import Operators

def main():
 rows=[]
 for setting,words,noise in [('flip1',['001','0110','10111','110001','1110101'],.01),('flip5',['001','0110','10111','110001','1110101'],.05),('ambiguous',['01','011','101','10110','11100'],0.),('iid_noise',['0','1'],0.)]:
  for seed in range(3):
   rng=np.random.default_rng(31600+seed);x,_=gen(rng,2000,words);y,b=gen(rng,1200,words);x=x[2:-3];y,b=y[1:-2],b[1:-2];x^=(rng.random(len(x))<noise);y^=(rng.random(len(y))<noise);w,tr=fit(x,8,60,.8);p,bd=forecast(y,w,8);ctx=Operators();ctx.run(x);cp=ctx.run(y);sl=slice(128,None);pred=bd[sl]>.5;truth=b[sl]>0;f1=2*np.sum(pred&truth)/max(1,np.sum(pred)+np.sum(truth));codes=[int('1'+v,2) for v in words];r=dict(setting=setting,seed=seed,em=score(p[sl],y[sl]),context=score(cp[sl],y[sl]),f1=float(f1),true_mass=float(w[codes].sum()),top=[bin(int(z))[3:] for z in np.argsort(w)[-5:][::-1]],train_bits=len(x),test_bits=len(y[sl]));rows.append(r);print(r,flush=True)
 Path('results314/stress.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
