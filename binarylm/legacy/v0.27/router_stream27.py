"""Generate packed, noise-interleaved sensory chunks from unpacked NaNROUTER releases.
The split is global by Gutenberg ID across sentence and paragraph views.
No source labels, token IDs, masks, or book IDs are passed to the learner.
"""
import argparse, hashlib, json, os, re
from pathlib import Path
import numpy as np
from layer27 import build, enc, sha
COUNTS={'short_pattern':10,'subword':26,'word':77,'phrase':102,'sentence':128,'paragraph':169}
def split(book_id):
 if book_id in (11,1342):return "train" # already exposed in the v27 pilot
 q=int.from_bytes(hashlib.sha256(f'NaNGenesis/router/v27/{book_id}'.encode()).digest()[:8],'big')%100
 return 'train' if q<80 else 'dev' if q<90 else 'test'
def index(root):
 result={}
 for p in sorted(Path(root).rglob('*.txt')):
  m=re.match(r'(\d+)--',p.name)
  if not m:continue
  book=int(m[1])
  if book in result:raise ValueError(f'duplicate Gutenberg ID: {book}')
  result[book]=p
 if not result:raise ValueError(f'no Gutenberg-ID .txt files under {root}')
 return result

def sample_lines(files,role,rng,maximum=32):
 ids=[k for k in sorted(files) if split(k)==role];assert ids,f'empty {role} split';records=[];lines=[]
 for bid in rng.choice(ids,min(maximum,len(ids)),replace=False):
  p=files[int(bid)];size=p.stat().st_size;off=int(rng.integers(max(1,size-65536+1)))
  with p.open('rb') as f:
   f.seek(off);data=f.read(65536)
  if off:data=data.split(b'\n',1)[-1]
  if off+65536<size:data=data.rsplit(b'\n',1)[0]
  # Exclude invalid UTF-8 and empty records rather than reinterpret encoding.
  for v in data.splitlines():
   try:v.decode('utf-8',errors='strict')
   except UnicodeDecodeError:continue
   if v.strip():lines.append(v.strip())
  records.append({'gutenberg_id':int(bid),'path':str(p),'offset':off,'sample_sha256':sha(data),'file_size':size})
 return lines,records

def make_pool(words,si,pi,role,rng):
 s,sr=sample_lines(si,role,rng);p,pr=sample_lines(pi,role,rng);phrases=[]
 for v in s:
  w=v.split();phrases.extend(b' '.join(w[i:i+3]) for i in range(len(w)-2))
 assert all((words,s,p,phrases));pool={k:[enc(v+b' ') for v in ls] for k,ls in [('word',words),('phrase',phrases),('sentence',s),('paragraph',p)]}
 return pool,{'sentences':sr,'paragraphs':pr}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wordlist',type=Path,required=True);ap.add_argument('--sentences',type=Path,required=True);ap.add_argument('--paragraphs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--chunks',type=int,default=1);ap.add_argument('--seed',type=int,default=2700000);ap.add_argument('--start-index',type=int,default=0);a=ap.parse_args()
 a.out.mkdir(parents=True,exist_ok=True);si=index(a.sentences);pi=index(a.paragraphs);allids=set(si)|set(pi);roles={k:[i for i in sorted(allids) if split(i)==k] for k in ['train','dev','test']};assert not set(roles['train'])&set(roles['dev']) and not set(roles['train'])&set(roles['test']);wordraw=a.wordlist.read_bytes();words=list(dict.fromkeys(w for w in wordraw.split() if re.fullmatch(rb'[A-Za-z]{1,40}',w)));assert words
 manifest={'split':roles,'wordlist':str(a.wordlist),'wordlist_sha256':sha(wordraw),'word_count':len(words),'counts':COUNTS,'noise':'os.urandom, 50% exact untouched positions per block','encoding':'UTF-8 bytes, MSB-first, no model-facing labels'};(a.out/'router_manifest.json').write_text(json.dumps(manifest,indent=2))
 for i in range(a.start_index,a.start_index+a.chunks):
  path=a.out/f'stream_{i:04}.bin';meta=path.with_suffix('.json');assert not path.exists() and not meta.exists(),f'refusing overwrite {path}'
  seed=a.seed+i;pool,records=make_pool(words,si,pi,'train',np.random.default_rng(seed+1000000));raw=os.urandom(2**18);data,mask,stats=build(raw,raw,seed,pool=pool,counts=COUNTS);assert sum(stats.values())==2**20
  maskbits=enc(mask).astype(bool);assert np.array_equal(enc(data)[~maskbits],enc(raw)[~maskbits]);path.write_bytes(data);(a.out/f'noise_{i:04}.bin').write_bytes(raw);(a.out/f'mask_{i:04}.bin').write_bytes(mask);meta.write_text(json.dumps({'sha256':sha(data),'noise_sha256':sha(raw),'mask_sha256':sha(mask),'seed':seed,'payload_bits':stats,'source_records':records}));print(i,sha(data),flush=True)
if __name__=='__main__':main()
