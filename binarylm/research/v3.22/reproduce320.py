"""Reproduce completed runs using the recorded arguments. Requires regenerated corpora."""
import json,subprocess,sys,os
from pathlib import Path
out=Path('rerun320');out.mkdir(exist_ok=True)
for f in sorted(Path('results320').glob('*.json')):
 d=json.loads(f.read_text());a=d.get('args');cmd=[sys.executable]
 if a is None:cmd+=['scale320.py','--width',str(d['width'])]
 else:
  cmd+=['train320.py' if 'kind' in a else 'bench320.py']
  for k,v in a.items():
   if k=='out':continue
   if isinstance(v,bool):
    if v:cmd+=['--'+k.replace('_','-')]
   elif v is not None:cmd+=['--'+k.replace('_','-'),str(v)]
 cmd+=['--out',str(out/f.name)];subprocess.run(cmd,check=True,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
subprocess.run([sys.executable,'-m','pytest','-q','test_v320.py','test_v319.py'],check=True)
