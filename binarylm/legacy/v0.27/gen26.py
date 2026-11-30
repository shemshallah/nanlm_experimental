import os,hashlib,json
from pathlib import Path
import numpy as np,torch
import delayed as d
from curriculum import bits
from layered_environment import pools
torch.set_num_threads(1)
train=bits(Path('train.txt'));nur=bits(Path('nursery.txt'));p=pools();g=d.pool(Path('train.txt').read_bytes()+b'\n'+Path('nursery.txt').read_bytes());d.pools=lambda:p;d.bits=lambda path: train if str(path)=='train.txt' else nur
for i in range(54):
 if Path('STOP').exists():break
 path=Path(f'streams/stream_{i:04}.bin')
 if path.with_suffix('.json').exists():continue
 raw=os.urandom(2**18);a=np.unpackbits(np.frombuffer(raw,dtype=np.uint8));v,_,n=d.stream_pair(a,270000+i,g,[0,1,2,4,8,16]);data=np.packbits(v).tobytes();path.write_bytes(data);Path(f'streams/noise_{i:04}.bin').write_bytes(raw);path.with_suffix('.json').write_text(json.dumps({'sha256':hashlib.sha256(data).hexdigest(),'episodes':n,'seed':270000+i}));print(i,flush=True)
