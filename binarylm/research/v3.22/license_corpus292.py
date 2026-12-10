"""Cross-domain audit: first 4096 bytes of four installed license texts."""
import json,hashlib
from pathlib import Path
names=['Apache-2.0','Artistic','GFDL-1.3','MPL-2.0'];buf=b'';rows=[]
for n in names:
 b=Path('/usr/share/common-licenses',n).read_bytes()[:4096];assert len(b)==4096
 rows.append(dict(name=n,offset=len(buf),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()));buf+=b
Path('corpus/licenses292.bin').write_bytes(buf);Path('results292/license_manifest.json').write_text(json.dumps(rows,indent=2))
