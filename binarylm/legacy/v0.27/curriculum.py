"""Environment only: no segmentation, labels or offsets reach the learner."""
import argparse,hashlib,json,os,re,time
from pathlib import Path
from collections import Counter
import numpy as np,torch
from field import Field
from train import B,T,CHUNK,bits,evalsets,record,environment
ROOT=Path(__file__).resolve().parent

def word_pool():
    raw=(ROOT/'train.txt').read_bytes()+b' '+(ROOT/'nursery.txt').read_bytes()
    counts=Counter(re.findall(rb'[a-z]{2,15}',raw.lower()))
    words=sorted(w for w,c in counts.items() if c>=2)
    suffixes=Counter(w[-k:] for w in words for k in range(2,min(5,len(w)-1)))
    families=[(w[:-k],w[-k:]) for w in words for k in range(2,min(5,len(w)-1)) if suffixes[w[-k:]]>=4]
    prob=np.array([counts[w]**.55 for w in words],dtype=float);prob/=prob.sum()
    return words,prob,families

def tailored(n,seed,train,nursery,noise,pool):
    rng=np.random.default_rng(seed);a=noise.copy();words,prob,families=pool
    i=int(rng.integers(1,64));tot=0; kinds=Counter(); payload=Counter()
    def insert(fragment,kind):
        nonlocal i,tot
        if i>=n:return
        k=min(len(fragment),n-i);a[i:i+k]=fragment[:k];tot+=k;kinds[kind]+=1;payload[kind]+=k
        i+=k+int(rng.geometric(1/max(2,len(fragment))))
    def enc(b):return np.unpackbits(np.frombuffer(b,dtype=np.uint8))
    while i<n:
        r=rng.random()
        if r<.10:
            src=nursery if rng.random()<.25 else train;k=int(rng.integers(256,1025));off=int(rng.integers(0,len(src)-k));insert(src[off:off+k],'ordinary')
        elif r<.55:
            w=words[int(rng.choice(len(words),p=prob))];v=enc(w+b' ')
            for _ in range(int(rng.integers(2,5))):insert(v,'word_space')
        else:
            A,Bb=families[int(rng.integers(len(families)))]; seq=[(enc(A),'prefix'),(enc(Bb+b' '),'suffix_space'),(enc(A+Bb+b' '),'combined_space'),(enc(A+Bb+b' '),'combined_space')]
            for k in rng.permutation(len(seq)):insert(*seq[k])
    return a,tot/n,dict(kinds),dict(payload)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['control','tailored','gentle'],required=True);ap.add_argument('--chunks',type=int,default=3);ap.add_argument('--threads',type=int,default=2);args=ap.parse_args();torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True)
    out=ROOT/args.arm;out.mkdir(exist_ok=True); f=Field(31); ck=torch.load(ROOT/'start.pt',weights_only=True);f.restore(ck);h=ck['lane_state'];prev=ck['previous_bit'];train=bits(ROOT/'train.txt');nursery=bits(ROOT/'nursery.txt');dev=bits(ROOT/'dev.txt');sets=evalsets(dev,906);pool=word_pool();rows=[record(f,dev,sets,'start',{})]
    for j in range(args.chunks):
        t0=time.monotonic();noise=np.unpackbits(np.fromfile(ROOT/f'noise_{j:02}.bin',dtype=np.uint8));seed=808000+j
        if args.arm=='control':a,frac,reps=environment(CHUNK,seed,3,train,nursery,noise);extra={'repeat_fragments':reps}
        elif args.arm=='tailored':a,frac,kinds,payload=tailored(CHUNK,seed,train,nursery,noise,pool);extra={'fragment_counts':kinds,'payload_bits':payload}
        else:
            base=np.unpackbits(np.fromfile(ROOT/'control'/f'stream_{j:02}.bin',dtype=np.uint8)); targeted=np.unpackbits(np.fromfile(ROOT/'tailored'/f'stream_{j:02}.bin',dtype=np.uint8)); rng=np.random.default_rng(seed+919); blocks=rng.choice(CHUNK//4096,CHUNK//4096//4,replace=False); a=base.copy().reshape(-1,4096); a[blocks]=targeted.reshape(-1,4096)[blocks];a=a.reshape(-1);frac=None;extra={'targeted_block_fraction':.25,'block_bits':4096} 
        path=out/f'stream_{j:02}.bin';path.write_bytes(np.packbits(a).tobytes());y=torch.from_numpy(a.reshape(B,-1).copy()).float();losses=[]
        for p in range(0,y.shape[1],T):
            yy=y[:,p:p+T];x=torch.cat((prev,yy[:,:-1]*2-1),1);h,loss=f.update(x,yy,h);prev=yy[:,-1:]*2-1;losses.append(loss)
        c=dict(**f.checkpoint(),lane_state=h,previous_bit=prev,chunk=ck['chunk']+j+1);torch.save(c,out/'latest.pt');torch.save(c,out/f'chunk_{j:02}.pt');r=record(f,dev,sets,f'chunk{j+1}',dict(structured_fraction=frac,train_bits_per_bit=float(np.mean(losses)/np.log(2)),seconds=time.monotonic()-t0,stream_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**extra));rows.append(r);(out/'report.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
if __name__=='__main__':main()
