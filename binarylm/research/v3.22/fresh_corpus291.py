import importlib.metadata as md,hashlib,json
from pathlib import Path
names=['Cython','RapidFuzz','audioread','graphviz'];buf=bytearray();rows=[]
for name in names:
 d=md.distribution(name);raw=d.metadata.get_payload().encode()[:4096];assert len(raw)==4096
 rows.append(dict(package=name,version=d.version,offset=len(buf),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()));buf.extend(raw)
Path('corpus/fresh291.bin').write_bytes(buf);Path('corpus/fresh291.json').write_text(json.dumps(rows,indent=2))
