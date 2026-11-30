from pathlib import Path
import time,torch,json,sys
n=int(sys.argv[1]) if len(sys.argv)>1 else 12
base=torch.load('inherited.pt',weights_only=True)['bits'];want=base+n*2**21
arms=['control','serial','branching'];done=set();deadline=time.time()+400
while len(done)<len(arms) and time.time()<deadline:
 for a in arms:
  if a in done:continue
  try:
   c=torch.load(f'{a}/latest.pt',weights_only=True)
   if c['bits']==want:
    torch.save(c,f'{a}/midpoint.pt');done.add(a);print(a,c['bits'],flush=True)
   elif c['bits']>want:raise SystemExit(f'missed {a}: {c["bits"]} > {want}')
  except (OSError,RuntimeError,EOFError):pass
 if Path('STOP').exists():break
 time.sleep(.5)
print('snapshots',sorted(done),flush=True)
