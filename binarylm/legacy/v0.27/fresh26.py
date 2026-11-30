"""Additional external evaluation material: held-out third-party package docstrings.
No training changes. Preserve manifest and exact text for reproducibility.
"""
import ast,re,json,hashlib,importlib.util,sys
from pathlib import Path

def build():
 spec=importlib.util.find_spec('sympy');root=Path(spec.origin).parent;train=b'\n'.join(Path(p).read_bytes() for p in ['train.txt','nursery.txt','dev.txt','new_test.txt']);norm=lambda s:re.sub(rb'\s+',b' ',s).strip();base=norm(train);docs=[];manifest=[];seen=set();n=0
 for p in sorted((root/'geometry').rglob('*.py'))+sorted((root/'polys').rglob('*.py')):
  if 'tests' in p.parts:continue
  try:tree=ast.parse(p.read_text(encoding='utf-8'))
  except (SyntaxError,UnicodeError):continue
  for node in ast.walk(tree):
   if not isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):continue
   doc=ast.get_docstring(node);v=norm(doc.encode('ascii','ignore')) if doc else b''
   if len(v)<240 or len(v)>4096 or v in seen or v in base or v[:120] in base or v[-120:] in base:continue
   seen.add(v);docs.append(v);manifest.append({'path':str(p.relative_to(root)),'line':getattr(node,'lineno',1),'sha256':hashlib.sha256(v).hexdigest(),'bytes':len(v)});n+=len(v)+1
   if n>=100000:break
  if n>=100000:break
 data=b'\n'.join(docs)+b'\n';assert len(data)>65536;Path('fresh_test26.txt').write_bytes(data);Path('fresh_test26_manifest.json').write_text(json.dumps({'source':'local SymPy geometry/polys docstrings; exact normalized passage and prefix/suffix overlap filtered against train/dev/earlier test; not a comprehensive contamination check','sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'passages':manifest},indent=2));print(len(data),len(docs))
if __name__=='__main__':build()
