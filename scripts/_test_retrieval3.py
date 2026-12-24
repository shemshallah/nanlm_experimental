import numpy as np, subprocess, time, math, os
LN2=math.log(2.0)
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; cal_hi=17_508_192; holdout=2_000_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
open('/home/ubuntu/data/calib.bin','wb').write(segs.tobytes())
orders='2,4,6,8,10,12,16'
alphas=[0.05,0.2,0.5,1.0,2.0,5.0]
prefix='/home/ubuntu/data/retr3'
t0=time.monotonic()
if not os.path.exists(prefix+'_meta.i32'):
    r=subprocess.run(['/home/ubuntu/data/retrieval_scan3','/home/ubuntu/data/v3data/wiki.train.raw',str(cal_lo),str(cal_hi),str(holdout),orders,','.join(str(x) for x in alphas),prefix,'/home/ubuntu/data/calib.bin'],capture_output=True,text=True)
    print('stderr',r.stderr[-1000:],'rc',r.returncode,'sec',round(time.monotonic()-t0,1),flush=True)
if not os.path.exists(prefix+'_meta.i32'): raise SystemExit('scan failed')
Z=np.load('/home/ubuntu/data/calib_cache_portable_shared.npz')
R=np.stack([Z[f'train_calib__{j}__router'][1:] for j in range(4)],0).astype(np.float64)
Y=np.stack([Z[f'train_calib__{j}__y'][1:] for j in range(4)],0).astype(np.float64)
meta=np.fromfile(prefix+'_meta.i32',dtype=np.int32).reshape(B,T)[:,1:]
orders_arr=(meta>>24); counts=(meta&0xffffff)
print('coverage',float((meta!=0).mean()),'orders',dict(zip(*np.unique(orders_arr,return_counts=True))),flush=True)
def bpb(z,y=Y):
    z=np.clip(z,-30,30); p=1/(1+np.exp(-z))
    return float(-np.mean(y*np.log2(np.maximum(p,1e-9))+(1-y)*np.log2(np.maximum(1-p,1e-9)))*8.0)
print('ROUTER',round(bpb(R),6),flush=True)
for ai,alpha in enumerate(alphas):
    bits=np.fromfile(f'{prefix}_a{ai}.f32',dtype=np.float32).reshape(B,T,8)[:,1:].astype(np.float64)
    cov=(meta!=0)
    p=1/(1+np.exp(-np.clip(bits,-30,30)))
    loss=-np.mean(Y*np.log2(np.maximum(p,1e-9))+(1-Y)*np.log2(np.maximum(1-p,1e-9)),axis=-1)*8
    stand_all=float(loss.mean()); stand_cov=float(loss[cov].mean()) if cov.any() else 0
    best=(9,None)
    for w in [0.01,0.02,0.03,0.05,0.07,0.1,0.15,0.2,0.3,0.5]:
        v=bpb(R+w*bits)
        if v<best[0]: best=(v,w)
    print('ALPHA',alpha,'stand_all',round(stand_all,4),'covered',round(stand_cov,4),'ADDBEST',round(best[0],6),'w',best[1],flush=True)
    np.save(f'/home/ubuntu/data/retr3_a{ai}_tail.npy',bits.astype(np.float32))
