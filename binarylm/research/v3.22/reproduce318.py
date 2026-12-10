"""Rerun completed v3.18 experiments using recorded arguments, into new directory."""
import json,os,sys,subprocess
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
out=Path('rerun318');out.mkdir(exist_ok=True)
subprocess.run([sys.executable,'-m','unittest','test_v315','test_v316','test_v317','test_signature317','test_v318','-q'],check=True)
for p in sorted(Path('results318').glob('*.json')):
 d=json.loads(p.read_text());args=d.get('args',{}).copy();args['out']=str(out/p.name)
 if 'training_bits' in d:script='scale318.py';args['width']=d['width']
 else:script='bench318.py' if 'loss' in d else 'train318.py'
 cmd=[sys.executable,script]
 for k,v in args.items():
  if isinstance(v,bool):
   if v:cmd.append('--'+k.replace('_','-'))
  else:cmd.extend(['--'+k.replace('_','-'),str(v)])
 subprocess.run(cmd,check=True)
