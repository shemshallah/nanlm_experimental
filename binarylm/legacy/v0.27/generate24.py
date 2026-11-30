import argparse,hashlib,json,os
from pathlib import Path
import numpy as np,torch
from delayed import pool,stream_pair
torch.set_num_threads(1)
g=pool(Path('train.txt').read_bytes()+b'\n'+Path('nursery.txt').read_bytes())
p=argparse.ArgumentParser();p.add_argument('--chunks',type=int,default=24);a=p.parse_args()
for i in range(a.chunks):
 if Path('STOP').exists():break
 if Path(f'streams/stream_{i:04}.json').exists():continue
 raw=np.unpackbits(np.frombuffer(os.urandom(2**18),dtype=np.uint8));v,_,n=stream_pair(raw,240000+i,g,[0,1,2,4,8,16]);p=Path(f'streams/stream_{i:04}.bin');p.write_bytes(np.packbits(v).tobytes());Path(f'streams/noise_{i:04}.bin').write_bytes(np.packbits(raw).tobytes());p.with_suffix('.json').write_text(json.dumps({'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'episodes':n}));print(i,flush=True)
