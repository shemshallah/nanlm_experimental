import numpy as np, subprocess, os, math, time
LN2=math.log(2.0)
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; cal_hi=17_508_192; holdout=2_000_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
open('/home/ubuntu/data/calib.bin','wb').write(segs.tobytes())
orders='16,12,10,8,6,4,2'
betas=[0.001,0.005,0.02,0.05,0.1,0.25,0.5]
prefix='/home/ubuntu/data/retr2'
t0=time.monotonic()
if not os.path.exists(prefix+'_meta.i32'):
 r=subprocess.run(['/home/ubuntu/data/retrieval_scan2','/home/ubuntu/data/v3data/wiki.train.raw',str(cal_lo),str(cal_hi),str(holdout),orders,','.join(str(x) for x in betas),prefix,'/home/ubuntu/data/calib.bin'],capture_output=True,text=True)
 print(r.stderr,'scan_sec',round(time.monotonic()-t0,1),flush=True)
Z=np.load('/home/ubuntu/data/calib_cache_portable_shared.npz')
R=np.stack([Z[f'train_calib__{j}__router'][1:] for j in range(4)],0).astype(np.float64)
Y=np.stack([Z[f'train_calib__{j}__y'][1:] for j in range(4)],0).astype(np.float64)
meta=np.fromfile(prefix+'_meta.i32',dtype=np.int32).reshape(B,T)[:,1:]
orders_arr=(meta>>24); counts_arr=(meta&0xffffff)
print('coverage',float((meta!=0).mean()),'orders',dict(zip(*np.unique(orders_arr,return_counts=True))),flush=True)
def bpb(z,y=Y):
    z=np.clip(z,-30,30); p=1/(1+np.exp(-z))
    return float(-np.mean(y*np.log2(np.maximum(p,1e-9))+(1-y)*np.log2(np.maximum(1-p,1e-9)))*8.0)
print('ROUTER',round(bpb(R),6),flush=True)
for bi,beta in enumerate(betas):
    bits=np.fromfile(f'{prefix}_b{bi}.f32',dtype=np.float32).reshape(B,T,8)[:,1:].astype(np.float64)
    cov=(meta!=0)
    loss=-np.mean(Y*np.log2(np.maximum(1/(1+np.exp(-np.clip(bits,-30,30))),1e-9))+(1-Y)*np.log2(np.maximum(1-1/(1+np.exp(-np.clip(bits,-30,30))),1e-9)),axis=-1)*8
    print('BETA',beta,'stand_all',round(float(np.mean(loss)),4),'covered',round(float(loss[cov].mean()),4),flush=True)
    best=(9,None)
    for w in [0.01,0.02,0.03,0.05,0.07,0.1,0.15,0.2,0.3,0.5,0.8]:
        v=bpb(R+w*bits)
        if v<best[0]: best=(v,w)
    print('  ADDBEST',round(best[0],6),'w',best[1],flush=True)
    # save coverage gated rough: only use when order>=8 and beta small? test gating grid
    for w in [0.05,0.1,0.2,0.4]:
        gate=(orders_arr>=8).astype(np.float64)[...,None]
        print('  GATE8',w,round(bpb(R+w*bits*gate),6),flush=True)
