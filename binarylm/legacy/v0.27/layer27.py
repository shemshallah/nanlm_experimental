"""Add a small upstream-text pilot to *unconsumed* layered streams.
Only the host environment sees the layer names and insertion positions.
Every replacement block has exactly 2048 payload and 2048 untouched noise bits.
"""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
UP=ROOT/'upstream'; STREAM=ROOT/'streams'; BASE=ROOT/'pre_upstream'
N=4096; PAYLOAD=2048
COUNTS={'short_pattern':8,'subword':16,'word':24,'phrase':24,'sentence':24,'paragraph':32}
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(b):return np.unpackbits(np.frombuffer(b,dtype=np.uint8))
def pools():
 words=(UP/'google300.txt').read_bytes().split()
 assert len(words)==300
 paragraphs=[]
 for p in [UP/'alice.txt',UP/'pride.txt']:
  paragraphs.extend(b' '.join(s.split()) for s in p.read_bytes().split(b'\n\n') if s.strip())
 # Preserve contiguous sentences; simple punctuation-based splitting is only a host heuristic.
 sentences=[s.encode() for p in paragraphs for s in re.split(r'(?<=[.!?])\s+',p.decode()) if len(s)>=16]
 phrases=[]
 for p in paragraphs:
  w=p.split();phrases.extend(b' '.join(w[i:i+3])+b' ' for i in range(len(w)-2))
 return {k:[enc(s+b' ') for s in v] for k,v in [('word',words),('phrase',phrases),('sentence',sentences),('paragraph',paragraphs)]}
def build(base,raw,seed,pool=None,counts=None):
 rng=np.random.default_rng(seed); a=enc(base); noise=enc(raw); p=pools() if pool is None else pool; counts=COUNTS if counts is None else counts; mask=np.zeros_like(a)
 blocks=rng.choice(len(a)//N,sum(counts.values()),replace=False); labels=[k for k,v in counts.items() for _ in range(v)];rng.shuffle(labels)
 stats={k:0 for k in counts}
 for block,k in zip(blocks,labels):
  lo=int(block)*N;hi=lo+N;a[lo:hi]=noise[lo:hi]; seq=[];left=PAYLOAD
  while left:
   if k in ('short_pattern','subword'):
    v=p['word'][int(rng.integers(len(p['word'])))]; length=int(rng.choice([4,8] if k=='short_pattern' else [8,16,24]));length=min(length,len(v));off=int(rng.integers(len(v)-length+1));v=v[off:off+length]
    if k=='short_pattern':v=np.tile(v,int(rng.integers(2,6)))
   else:
    v=p[k][int(rng.integers(len(p[k])))];
    if k=='paragraph' and len(v)>PAYLOAD:
     off=int(rng.integers((len(v)-PAYLOAD)//8+1))*8;v=v[off:off+PAYLOAD]
   v=v[:left];seq.append(v);left-=len(v)
  # Random positive gaps before/between/after fragments, exact noise budget.
  gaps=rng.multinomial(N-PAYLOAD-len(seq)-1,np.ones(len(seq)+1)/(len(seq)+1))+1
  i=lo+int(gaps[0])
  for v,g in zip(seq,gaps[1:]):a[i:i+len(v)]=v;mask[i:i+len(v)]=1;i+=len(v)+int(g)
  assert i==hi;stats[k]+=PAYLOAD
  local=mask[lo:hi].astype(bool);assert int(local.sum())==PAYLOAD and np.array_equal(a[lo:hi][~local],noise[lo:hi][~local])
 packed=np.packbits(a).tobytes();return packed, np.packbits(mask).tobytes(),stats

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--start',type=int,default=36);ap.add_argument('--end',type=int,default=54);ap.add_argument('--verify',action='store_true');args=ap.parse_args();BASE.mkdir(exist_ok=True)
 for i in range(args.start,args.end):
  path=STREAM/f'stream_{i:04}.bin';meta=path.with_suffix('.json'); backup=BASE/path.name; oldmeta=backup.with_suffix('.json');raw=(STREAM/f'noise_{i:04}.bin').read_bytes();seed=271000+i
  if not args.verify:
   consumed=len(json.loads((ROOT/'primary/report.json').read_text())['rows']);assert i>=consumed+2, (i,consumed)
   assert not backup.exists();base=path.read_bytes();m=json.loads(meta.read_text());assert m['sha256']==sha(base);backup.write_bytes(base);oldmeta.write_text(json.dumps(m));
  else:base=backup.read_bytes();m=json.loads(oldmeta.read_text())
  data,mask,stats=build(base,raw,seed);assert len(data)==len(raw)==len(base);assert sum(stats.values())==262144
  if args.verify:
   assert data==path.read_bytes();assert mask==(BASE/f'mask_{i:04}.bin').read_bytes();assert sha(data)==json.loads(meta.read_text())['sha256'];continue
  m.update({'original_sha256':m['sha256'],'sha256':sha(data),'noise_sha256':sha(raw),'upstream_seed':seed,'upstream_payload_bits':stats,'upstream_noise_bits':sum(stats.values()),'upstream_mask_sha256':sha(mask)})
  (BASE/f'mask_{i:04}.bin').write_bytes(mask)
  temp=path.with_suffix('.tmp');temp.write_bytes(data);mt=meta.with_suffix('.json.tmp');mt.write_text(json.dumps(m));meta.unlink();temp.replace(path);mt.replace(meta);print(i,sha(data),flush=True)
 print('verified' if args.verify else 'complete',args.start,args.end,flush=True)
if __name__=='__main__':main()
