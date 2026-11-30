import torch,json,hashlib
from pathlib import Path
from foundation import load
from probabilistic import generate_bits
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def eq(a,b):
 if torch.is_tensor(a):return torch.equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(eq(v,w) for v,w in zip(a,b))
 return a==b
x=torch.randint(0,2,(32,64),generator=torch.Generator().manual_seed(2401)).float()*2-1;y=torch.randint(0,2,(32,64),generator=torch.Generator().manual_seed(2402)).float()
base=torch.load('inherited.pt',weights_only=True);c=load('control');z,s=c(x,base['lane_state']);r={}
for arm in ['serial','branching']:
 f=load(arm);h=torch.cat([base['lane_state'],torch.zeros(1,32,32)],-1);v,t=f(x,h);new=f.checkpoint();assert torch.equal(z,v) and torch.equal(s,t[:,:,:96]);assert all(eq(new['model'][k],v) for k,v in base['model'].items());assert all(eq(new['optimizer']['state'][k],v) for k,v in base['optimizer']['state'].items());assert eq(new['optimizer']['param_groups'][:len(base['optimizer']['param_groups'])],base['optimizer']['param_groups']);r[arm]={'initial_logits_exact':True,'inherited_state_exact':True,'inherited_optimizer_exact':True,'params':sum(p.numel() for p in f.parameters())}
if all(Path(f'{a}/latest.pt').exists() for a in ['control','serial','branching']):
 for arm in ['control','serial','branching']:
  ck=torch.load(f'{arm}/latest.pt',weights_only=True);f=load(arm,ck);g=load(arm,ck);h=ck['lane_state'];s,l=f.update(x,y,h);t,m=g.update(x,y,h);assert l==m and torch.equal(s,t) and eq(f.checkpoint(),g.checkpoint());assert torch.equal(generate_bits(f,y[:1],24,24),generate_bits(g,y[:1],24,24));report=json.loads(Path(f'{arm}/report.json').read_text());n=len(report['rows']);assert ck['bits']-base['bits']==n*2**21;assert ck['updates']-base['updates']==n*1024;assert all(row['sha256']==hashlib.sha256(Path(f'streams/stream_{i:04}.bin').read_bytes()).hexdigest() for i,row in enumerate(report['rows']));r.setdefault(arm,{}).update({'exact_resume':True,'seeded_sampling':True,'stream_hashes':n,'bits':ck['bits']})
Path('verification.json').write_text(json.dumps(r,indent=2));print(r)
