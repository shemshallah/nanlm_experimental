import numpy as np, math, time
LN2=math.log(2.0)
Z=np.load('/home/ubuntu/data/calib_cache_portable_shared.npz')
def load_seg(j):
    E=np.asarray(Z[f'train_calib__{j}__expert'],dtype=np.float32) # [15,2048,8]
    R=np.asarray(Z[f'train_calib__{j}__router'],dtype=np.float32)
    Y=np.asarray(Z[f'train_calib__{j}__y'],dtype=np.float32)
    return E.transpose(1,2,0), R, Y
segs=[load_seg(j) for j in range(4)]
def make_X(E,R,Y,mode='base'):
    # E [T,8,15], R [T,8], Y [T,8] bits (full)
    T=2048; E15=E
    z=E15
    p=1/(1+np.exp(-np.clip(z,-20,20)))
    r=R[:,:,None]
    oh=np.eye(8,dtype=np.float32)[None,:,:]
    oh=np.broadcast_to(oh,(T,8,8))
    feats=[]
    if mode in ('base','full'):
        feats += [r,z,oh,np.ones((T,8,1),dtype=np.float32)]
    if mode=='full':
        # prefix bits and expert stats
        pref=np.zeros((T,8,7),dtype=np.float32)
        yb=(Y>0.5).astype(np.float32)
        for b in range(1,8):
            pref[:,b,:b]=yb[:,:b]
        stats=[z.mean(-1,keepdims=True),z.std(-1,keepdims=True),z.max(-1,keepdims=True),z.min(-1,keepdims=True)]
        feats += [pref]+stats
    return np.concatenate(feats,-1).astype(np.float32)
def bpb_loss(logits,Y):
    l=-np.mean(Y*np.log2(np.maximum(1/(1+np.exp(-np.clip(logits,-30,30))),1e-9))+(1-Y)*np.log2(np.maximum(1-1/(1+np.exp(-np.clip(logits,-30,30))),1e-9)))*8
    return float(l)
def run(mode='base',ridge=1.0,forget=1.0,Pscale=0.1,init_r=1.0):
    t0=time.time(); losses_all=[]; losses_base=[]
    for j,(E,R,Y) in enumerate(segs):
        X=make_X(E,R,Y,mode) # [T,8,F]
        F=X.shape[-1]
        w=np.zeros(F,dtype=np.float64)
        if mode in ('base','full'):
            # identify router feature index 0 -> weight 1
            w[0]=init_r
        P=np.eye(F,dtype=np.float64)*Pscale
        bce=0.0; n=0; bce_base=0.0
        for t in range(1,2048):
            Xt=X[t].astype(np.float64) # [8,F]
            Yt=Y[t].astype(np.float64)
            logits=Xt@w
            # base router
            logits0=R[t].astype(np.float64)
            bce+=-np.sum(Yt*np.log(np.maximum(1/(1+np.exp(-np.clip(logits,-30,30))),1e-12))+(1-Yt)*np.log(np.maximum(1-1/(1+np.exp(-np.clip(logits,-30,30))),1e-12)))
            p0=1/(1+np.exp(-np.clip(logits0,-30,30)))
            bce_base+=-np.sum(Yt*np.log(np.maximum(p0,1e-12))+(1-Yt)*np.log(np.maximum(1-p0,1e-12)))
            n+=8
            # per-byte Kalman/logistic update
            pr=1/(1+np.exp(-np.clip(logits,-30,30)))
            Rmat=np.eye(8,dtype=np.float64)*ridge
            S=Xt@P@Xt.T + Rmat
            K=np.linalg.solve(S,(Xt@P)).T  # [F,8]
            w=w + K@(Yt-pr)
            if forget!=1.0:
                P=(P - K@(Xt@P))/forget
            else:
                P=P - K@(Xt@P)
        losses_all.append(bce/n/LN2*8)
        losses_base.append(bce_base/n/LN2*8)
    print('RLS mode',mode,'ridge',ridge,'forget',forget,'Pscale',Pscale,'init_r',init_r,'mean',round(float(np.mean(losses_all)),6),'segs',[round(v,6) for v in losses_all],'base',round(float(np.mean(losses_base)),6),'sec',round(time.time()-t0,1),flush=True)
print('ROUTER baseline computed inside; expected 1.0869',flush=True)
for args in [dict(mode='base',ridge=1.0,forget=1.0,Pscale=0.05),
             dict(mode='full',ridge=1.0,forget=1.0,Pscale=0.02),
             dict(mode='full',ridge=0.2,forget=0.999,Pscale=0.02),
             dict(mode='full',ridge=1.0,forget=0.995,Pscale=0.1)]:
    run(**args)
