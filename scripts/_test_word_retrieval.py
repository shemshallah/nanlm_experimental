import numpy as np, subprocess, time, math
LN2=math.log(2.0)
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; cal_hi=17_508_192; holdout=2_000_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
open('/home/ubuntu/data/calib.bin','wb').write(segs.tobytes())
K=16; betas=[0.001,0.005,0.02,0.05,0.1,0.25,0.5]
prefix='/home/ubuntu/data/wretr'
t0=time.monotonic()
r=subprocess.run(['/home/ubuntu/data/word_scan','/home/ubuntu/data/v3data/wiki.train.raw',str(cal_lo),str(cal_hi),str(holdout),str(K),','.join(str(x) for x in betas),prefix,'/home/ubuntu/data/calib.bin'],capture_output=True,text=True)
print('stderr',r.stderr[-1000:],'rc',r.returncode,'sec',round(time.monotonic()-t0,1),flush=True)
if r.returncode!=0: raise SystemExit
Z=np.load('/home/ubuntu/data/calib_cache_portable_shared.npz')
R=np.stack([Z[f'train_calib__{j}__router'][1:] for j in range(4)],0).astype(np.float64)
Y=np.stack([Z[f'train_calib__{j}__y'][1:] for j in range(4)],0).astype(np.float64)
meta=np.fromfile(prefix+'_meta.i32',dtype=np.int32).reshape(B,T)[:,1:]
lens=(meta>>24); counts=(meta&0xffffff)
print('coverage',float((meta!=0).mean()),'lens',dict(zip(*np.unique(lens,return_counts=True))),flush=True)
def bpb(z,y=Y):
    z=np.clip(z,-30,30); p=1/(1+np.exp(-z))
    return float(-np.mean(y*np.log2(np.maximum(p,1e-9))+(1-y)*np.log2(np.maximum(1-p,1e-9)))*8.0)
print('ROUTER',round(bpb(R),6),flush=True)
for bi,beta in enumerate(betas):
    bits=np.fromfile(f'{prefix}_b{bi}.f32',dtype=np.float32).reshape(B,T,8)[:,1:].astype(np.float64)
    cov=(meta!=0)
    p=1/(1+np.exp(-np.clip(bits,-30,30)))
    loss=-np.mean(Y*np.log2(np.maximum(p,1e-9))+(1-Y)*np.log2(np.maximum(1-p,1e-9)),axis=-1)*8
    print('BETA',beta,'stand_all',round(float(loss.mean()),4),'covered',round(float(loss[cov].mean()),4),flush=True)
    best=(9,None)
    for w in [0.01,0.02,0.03,0.05,0.07,0.1,0.15,0.2,0.3,0.5,0.8,1.0]:
        v=bpb(R+w*bits)
        if v<best[0]: best=(v,w)
    print('  ADDBEST',round(best[0],6),'w',best[1],flush=True)
    for gate_name,gate in [('len4',(lens>=4)),('len6',(lens>=6)),('len8',(lens>=8)),('len4cnt<50',(lens>=4)&(counts<50)),('len6cnt<100',(lens>=6)&(counts<100))]:
        bg=(9,None)
        for w in [0.05,0.1,0.2,0.4,0.7,1.0]:
            v=bpb(R+w*bits*gate.astype(float)[...,None])
            if v<bg[0]: bg=(v,w)
        print('  GATE',gate_name,round(bg[0],6),'w',bg[1],flush=True)
    np.save(f'/home/ubuntu/data/wretr_b{bi}_tail.npy',bits.astype(np.float32))
