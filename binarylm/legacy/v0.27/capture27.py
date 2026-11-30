import json,time,shutil
from pathlib import Path
import torch
r=Path('primary/report.json'); p=Path('primary/latest.pt')
for _ in range(600):
 a=json.loads(r.read_text()); n=len(a['rows'])
 if n>36:raise RuntimeError('missed boundary')
 if n==36:
  c=torch.load(p,weights_only=True)
  if c['bits']==a['rows'][-1]['bits']:
   torch.save(c,'pre_upstream.pt');print(c['bits'],flush=True);break
 time.sleep(.1)
else:raise RuntimeError('timed out')
