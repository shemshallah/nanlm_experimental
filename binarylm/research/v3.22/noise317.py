import json,numpy as np
from predictive317 import Predictive
if __name__=='__main__':
 r=[]
 for seed in range(31701,31706):
  x=np.random.default_rng(seed).integers(0,2,60000)
  for m in ('joint','marginal','random'):
   p=Predictive(12,m).run(x)[:,1];p=(p[:,1]+2)/(p.sum(-1)+4);l=-np.log2(np.where(x,p,1-p));r.append(dict(seed=seed,mode=m,loss=float(l[30000:].mean())))
 json.dump(r,open('results317/iid_noise.json','w'),indent=2)
