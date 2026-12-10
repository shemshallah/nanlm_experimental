"""Wide optimizer smoke with a grammar warmed on strictly preceding raw bits."""
import argparse,json,math,resource,time
from pathlib import Path
import torch,numpy as np
from field314 import Structural
from transition314 import OnlineMarkov
from relative_context298 import context_stats
from complement305 import Adaptive
from model import detach

def main():
 p=argparse.ArgumentParser();p.add_argument('--width',type=int,required=True);p.add_argument('--seed',type=int,default=31404);p.add_argument('--steps',type=int,default=2);p.add_argument('--out',required=True);a=p.parse_args();torch.manual_seed(a.seed);torch.set_num_threads(2);T=8
 raw=np.unpackbits(np.frombuffer(Path('corpus/train.bin').read_bytes(),np.uint8));x=raw[100003:100003+256+a.steps*T].astype(np.int64);g=OnlineMarkov(mode='robust');g.run(x[:256]);p,b=g.run(x[256:]);feat=torch.tensor(np.stack((2*p-1,2*b-1),-1),dtype=torch.float32)[None];bits=torch.tensor(x[256:])[None];c=context_stats(x[None])[:,256:];model=Structural(a.width,inject='all');opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False);f=Adaptive('base',128);s=None;hist=[];start=time.monotonic()
 for i in range(a.steps):
  v=bits[:,i*T:(i+1)*T];n,s,e,k=model(v,s,feat[:,i*T:(i+1)*T]);lp=f.forward(n,v,c[:,i*T:(i+1)*T],k);loss=-lp.gather(-1,v[...,None]).mean()-n.gather(-1,v[...,None]).mean()-.25*e[1].gather(-1,v[:,None,:,None].expand(-1,8,-1,-1)).mean();opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);hist.append(dict(loss=float(loss.detach()),grad_norm=float(gn),integrated=float(-lp.detach().gather(-1,v[...,None]).mean()/math.log(2))));print('step',i,hist[-1],flush=True)
 opt.zero_grad(set_to_none=True);assert all(torch.isfinite(t).all() for t in model.parameters());d=dict(args=vars(a),parameters=sum(t.numel() for t in model.parameters()),training_bits=T*a.steps,grammar_warmup_bits=256,grammar_eps=g.model.eps,feature_std=float(feat.std()),history=hist,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024);Path(a.out).write_text(json.dumps(d,indent=2));print('DONE',d,flush=True)
if __name__=='__main__':main()
