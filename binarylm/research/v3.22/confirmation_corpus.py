"""Regenerate held-out package panels, not included in the distribution."""
import importlib.metadata as md,hashlib,json,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',default='corpus/confirmation.bin');a=p.parse_args();out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);rows=[];b=bytearray()
for name in ['optree','exchange_calendars','pytorch-metric-learning','cloudpathlib']:
 d=md.distribution(name);raw=d.metadata.get_payload().encode();assert len(raw)>=4096;part=raw[:4096];rows.append(dict(package=name,version=d.version,offset=len(b),bytes=len(part),sha256=hashlib.sha256(part).hexdigest()));b.extend(part)
out.write_bytes(b);out.with_suffix('.json').write_text(json.dumps(rows,indent=2))
