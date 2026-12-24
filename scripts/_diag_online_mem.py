import numpy as np, time, math
LN2=math.log(2.0)
Z=np.load('/home/ubuntu/data/calib_cache_portable_shared.npz')
R=np.stack([Z[f'train_calib__{j}__router'][1:] for j in range(4)],0).astype(np.float64)  # [4,2047,8]
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=np.stack([np.asarray(mm[17_500_000+j*2048:17_500_000+(j+1)*2048],dtype=np.uint8).copy() for j in range(4)])
bits=np.unpackbits(segs[:,1:]).astype(np.float64).reshape(4,2047,8)
def bpb(z):
    z=np.clip(z,-30,30)
    p=1/(1+np.exp(-z))
    return float(-np.mean(bits*np.log2(np.maximum(p,1e-9))+(1-bits)*np.log2(np.maximum(1-p,1e-9)))*8.0)
print('ROUTER_TAIL',round(bpb(R),6),flush=True)
def run_ppm(Lmax,alpha=1.0,use_unigram=True):
    out=np.zeros((4,2047,8),dtype=np.float64)
    t0=time.time()
    for j in range(4):
        tables=[{} for _ in range(Lmax+1)]
        unigram=np.ones(256,dtype=np.float64)
        hist=bytearray()
        seg=segs[j].astype(int)
        for t in range(1,2048):
            if use_unigram:
                p=unigram/unigram.sum()
            else:
                p=np.full(256,1/256.0)
            maxl=min(Lmax,len(hist))
            for L in range(1,maxl+1):
                key=bytes(hist[-L:])
                ent=tables[L].get(key)
                if ent is not None:
                    total,cnts=ent
                    p=p*(alpha/(total+alpha))
                    for b,c in cnts.items():
                        p[b]+=c/(total+alpha)
            y=seg[t]
            cs=np.empty(257,dtype=np.float64); cs[0]=0.0
            np.cumsum(p,out=cs[1:])
            for bit in range(8):
                width=1<<(8-bit); prefix=y>>(8-bit); lo=prefix*width; mid=lo+(width>>1); hi=lo+width
                m0=cs[mid]-cs[lo]; m1=cs[hi]-cs[mid]
                p1=(m1+1e-9)/(m0+m1+2e-9); p1=min(1-1e-7,max(1e-7,p1))
                out[j,t-1,bit]=math.log(p1/(1-p1))
            for L in range(1,maxl+1):
                key=bytes(hist[-L:])
                ent=tables[L].get(key)
                if ent is None:
                    tables[L][key]=[1,{int(y):1}]
                else:
                    ent[0]+=1; ent[1][int(y)]=ent[1].get(int(y),0)+1
            unigram[y]+=1.0
            hist.append(int(y))
    print('PPM Lmax',Lmax,'alpha',alpha,'standalone',round(bpb(out),6),'sec',round(time.time()-t0,1),flush=True)
    def logit(p): p=np.clip(p,1e-7,1-1e-7); return np.log(p/(1-p))
    for w in [0.02,0.05,0.08,0.1,0.15,0.2,0.3]:
        print(' ADD',w,round(bpb(R+w*out),6),flush=True)
    for w in [0.01,0.02,0.03,0.05,0.08,0.12]:
        pm=(1-w)/(1+np.exp(-np.clip(R,-30,30)))+w/(1+np.exp(-np.clip(out,-30,30)))
        print(' PROB',w,round(bpb(logit(pm)),6),flush=True)
    return out
for Lmax in [4,8]:
    run_ppm(Lmax,1.0,True)
