import glob,json,numpy as np
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
files=sorted(glob.glob('/home/ubuntu/data/shards_portable_wiki/shard_*.npz'))
segs=[]; offs=[]; names=[]
for f in files:
    z=np.load(f,allow_pickle=True); m=json.loads(str(z['meta']))
    if m.get('source')!='wiki_train': continue
    o=int(m['offset']); seg=np.asarray(mm[o:o+2048],dtype=np.uint8).copy()
    segs.append(seg); offs.append(o); names.append(f)
arr=np.stack(segs,0).astype(np.uint8)
open('/home/ubuntu/data/wikishards_queries.bin','wb').write(arr.tobytes())
json.dump({'files':names,'offsets':offs},open('/home/ubuntu/data/wikishards_index.json','w'))
print('WROTE',arr.shape,'min',min(offs),'max',max(offs),flush=True)
