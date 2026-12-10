import json, subprocess, sys, os
from pathlib import Path
out=Path('rerun322');out.mkdir(exist_ok=True)
for f in sorted(Path('results322').glob('*.json')):
 d=json.loads(f.read_text());a=d.get('args');cmd=[sys.executable]
 if a is None:cmd+=['scale322.py','--width',str(d['width']),'--target',str(d['ff_target'])]
 else:
  cmd+=['train322.py']
  for k,v in a.items():
   if k=='out':continue
   if isinstance(v,bool):
    if v:cmd+=['--'+k.replace('_','-')]
   elif v is not None:cmd+=['--'+k.replace('_','-'),str(v)]
 cmd+=['--out',str(out/f.name)];subprocess.run(cmd,check=True,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
subprocess.run([sys.executable,'-m','pytest','-q','test_v322.py','test_v321.py','test_v320.py','test_v319.py'],check=True)
