import time, json, shutil
from pathlib import Path
import torch
import sys
for arm in sys.argv[1:]:
 p=Path(arm);target=761397248
 while True:
  try:
   ck=torch.load(p/'latest.pt',weights_only=True)
   if ck['bits']==target:
    torch.save(ck,p/'v25_midpoint.pt'); print(arm,ck['bits'],flush=True);break
   if ck['bits']>target:print(arm,'missed',ck['bits'],flush=True);break
   if Path('STOP').exists():break
  except (EOFError,RuntimeError,ValueError):pass
  time.sleep(1)
