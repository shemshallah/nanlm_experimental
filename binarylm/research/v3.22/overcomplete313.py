"""Unlabelled switching signed permutations on binary vectors. No identity in training.
Known vector width and pair boundaries. Evaluation mapping is analysis/oracle only."""
import numpy as np,json,itertools
from pathlib import Path

def run(seed,mode,sticky=.97,slots=4):
 r=np.random.default_rng(seed);D=8;O=4;E=slots;N=6000;testN=2000
 true=np.stack([np.eye(D)[:,r.permutation(D)]*r.choice([-1,1],D) for _ in range(O)])
 x=r.choice([-1.,1.],(N+testN,D))/np.sqrt(D);ids=np.empty(N+testN,int);ids[0]=r.integers(O)
 for i in range(1,len(ids)):ids[i]=ids[i-1] if r.random()<sticky else r.integers(O)
 y=np.einsum('nd,ndk->nk',x,true[ids]);init=np.random.default_rng(seed+90000);M=init.normal(0,.03,(E,D,D));p=np.ones(E)/E
 if mode=='single':M=np.zeros((1,D,D));p=np.ones(1)
 counts=np.ones((E,E))*2; prevpost=np.ones(E)/E; losses=[];acc=[];postacc=[];predids=[];usage=[]
 for t,(a,b) in enumerate(zip(x,y)):
  preds=a@M; probs=(1/(1+np.exp(-np.clip(12*preds*np.sqrt(D),-30,30))))
  mix=np.clip(p@probs,1e-8,1-1e-8);actual=b>0
  if t>=N:losses.append(-np.where(actual,np.log2(mix),np.log2(1-mix)).mean());acc.append(((mix>.5)==actual).mean());predids.append(p.argmax())
  err=b-preds;score=(err**2).sum(-1)
  if mode=='scrambled':score=np.roll(score,1)
  if mode in ('single','uniform'):post=np.ones(len(M))/len(M)
  else:
   logp=np.log(p+1e-12)-12*score;post=np.exp(logp-logp.max());post/=post.sum()
  if t<N:
   rate=1. if mode=='uniform' else .65
   M=.99999*M+rate*post[:,None,None]*a[None,:,None]*err[:,None,:]
  else:postacc.append(post.argmax());usage.append(post)
  if mode=='adaptive':
   trans=counts/counts.sum(-1,keepdims=True)
   if t<N:
    likelihood=np.exp(-12*(score-score.min()));joint=prevpost[:,None]*trans*likelihood[None,:];joint/=joint.sum();counts=.999*counts+joint;trans=counts/counts.sum(-1,keepdims=True)
   p=post@trans;prevpost=post
  else:p=.96*post+.04/len(M) if mode not in ('iid','uniform','single') else np.ones(len(M))/len(M)
 # Match slots to true maps only for scoring (never presented to learner).
 def cos(a,b):return float((a*b).sum()/max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))
 if len(M)>=O:
  order=max(itertools.permutations(range(E),O),key=lambda o:sum(cos(M[o[j]],true[j]) for j in range(O)))
  mapping=np.full(E,-1);mapping[list(order)]=np.arange(O);ident=float(np.mean(mapping[np.array(postacc)]==ids[N:]));predident=float(np.mean(mapping[np.array(predids)]==ids[N:]));maps=M[list(order)]
 else:ident=predident=None;maps=np.repeat(M,O,0)
 z=r.normal(size=(64,D));z/=np.linalg.norm(z,axis=-1,keepdims=True)
 comp=[]
 for seq in itertools.product(range(O),repeat=3):
  a=b=z.copy()
  for j in seq:a=a@maps[j];b=b@true[j];a/=np.maximum(1e-12,np.linalg.norm(a,axis=-1,keepdims=True))
  comp.append((a*b).sum(-1).mean())
 return dict(mode=mode,seed=seed,sticky=sticky,slots=slots,bpb=float(np.mean(losses)),accuracy=float(np.mean(acc)),post_identity=ident,prior_identity=predident,map_cosine=float(np.mean([cos(m,t) for m,t in zip(maps,true)])),composition_cosine=float(np.mean(comp)),usage=np.mean(usage,0).tolist())
if __name__=='__main__':
 rows=[run(s,'adaptive',p,slots) for p in (.97,.25) for slots in (4,6,8) for s in range(31301,31306)]
 Path('results313/overcomplete.json').write_text(json.dumps(rows,indent=2))
 for p in (.97,.25):
  for slots in (4,6,8):
   a=[x for x in rows if x['sticky']==p and x['slots']==slots];print(p,slots,{k:round(float(np.mean([x[k] for x in a])),6) for k in ('bpb','accuracy','map_cosine','composition_cosine','post_identity','prior_identity')},'active slots',[sum(np.array(x['usage'])>.05) for x in a])
