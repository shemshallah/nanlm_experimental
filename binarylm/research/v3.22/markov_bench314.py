import numpy as np,json
from pathlib import Path
from synthetic314 import gen,score
from segment314 import fit,forecast
from transition314 import Markov
from predictive_operators import Operators

def chain(rng,n,words,T):
 a=[];b=[];i=rng.integers(len(words))
 for _ in range(n):
  w=words[i];a.extend(map(int,w));b.extend([0]*(len(w)-1)+[1]);i=rng.choice(len(words),p=T[i])
 return np.array(a,np.int64),np.array(b)
def main():
 rows=[];words=['001','0110','10111','110001','1110101'];L=8
 for seed in range(5):
  rng=np.random.default_rng(31500+seed);T=np.full((5,5),.04);perm=rng.permutation(5);T[np.arange(5),perm]=.84
  # Discovery and transition acquisition see independent unsegmented excerpts.
  x,_=gen(rng,2000,words);x=x[2:-3];train,_=chain(rng,2500,words,T);train=train[3:-2];y,b=chain(rng,1500,words,T);y,b=y[2:-1],b[2:-1];w,tr=fit(x,L,60,.8);m=Markov(w,5);iid=Markov(w,5);trace=m.fit(train,20);p,bd=m.run(y);q,_=iid.run(y);sh=Markov(w,5);sh.A=np.roll(m.A,1,axis=0);r,_=sh.run(y);ctx=Operators();ctx.run(x);ctx.run(train);c=ctx.run(y);sl=slice(128,None);pred=bd[sl]>.5;truth=b[sl]>0;f1=2*np.sum(pred&truth)/max(1,np.sum(pred)+np.sum(truth));row=dict(seed=seed,markov=score(p[sl],y[sl]),iid=score(q[sl],y[sl]),scramble=score(r[sl],y[sl]),context=score(c[sl],y[sl]),f1=float(f1),train_bits=len(x)+len(train),test_bits=len(y[sl]),words=m.words,trace=trace,transition=m.A.tolist());rows.append(row);print({k:row[k] for k in ('seed','markov','iid','scramble','context','f1')},flush=True)
 Path('results314/markov.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
