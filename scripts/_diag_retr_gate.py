import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, math
LN2=math.log(2.0); torch.set_num_threads(4)
Z=np.load('/home/ubuntu/data/calib_cache_portable_shared.npz')
R=torch.stack([torch.from_numpy(Z[f'train_calib__{j}__router'][1:]) for j in range(4)],0).float()
Y=torch.stack([torch.from_numpy(Z[f'train_calib__{j}__y'][1:]) for j in range(4)],0).float()
B,T,_=R.shape
betas=[0.001,0.005,0.02,0.05,0.1,0.25,0.5]
cmeta=np.fromfile('/home/ubuntu/data/retr2_meta.i32',dtype=np.int32).reshape(4,2048)[:,1:]
corder=torch.from_numpy((cmeta>>24).astype(np.float32)); ccount=torch.from_numpy((cmeta&0xffffff).astype(np.float32))
wmeta=np.fromfile('/home/ubuntu/data/wretr_meta.i32',dtype=np.int32).reshape(4,2048)[:,1:]
wlen=torch.from_numpy((wmeta>>24).astype(np.float32)); wcount=torch.from_numpy((wmeta&0xffffff).astype(np.float32)); cmask=torch.from_numpy((cmeta!=0).astype(np.float32)); wmask=torch.from_numpy((wmeta!=0).astype(np.float32))
feats=[R.unsqueeze(-1)]
for bi in [0,2,4,6]:
    b=np.fromfile(f'/home/ubuntu/data/retr2_b{bi}.f32',dtype=np.float32).reshape(4,2048,8)[:,1:]
    t=torch.from_numpy(b)
    feats.append(t.unsqueeze(-1))
    feats.append((t*(corder>=8)[...,None]).unsqueeze(-1))
    feats.append((t*(corder>=12)[...,None]).unsqueeze(-1))
for bi in [0,2,4,6]:
    b=np.fromfile(f'/home/ubuntu/data/wretr_b{bi}.f32',dtype=np.float32).reshape(4,2048,8)[:,1:]
    t=torch.from_numpy(b)
    g4=(wlen>=4).float()[...,None]; g6=(wlen>=6).float()[...,None]; gcw=(wcount<100).float()[...,None]
    feats.append((t*g4).unsqueeze(-1))
    feats.append((t*g6).unsqueeze(-1))
    feats.append((t*g4*gcw).unsqueeze(-1))
feats += [corder.unsqueeze(-1).expand(-1,-1,8).unsqueeze(-1), torch.log1p(ccount).unsqueeze(-1).expand(-1,-1,8).unsqueeze(-1),
          wlen.unsqueeze(-1).expand(-1,-1,8).unsqueeze(-1), torch.log1p(wcount).unsqueeze(-1).expand(-1,-1,8).unsqueeze(-1),
          cmask.unsqueeze(-1).expand(-1,-1,8).unsqueeze(-1), wmask.unsqueeze(-1).expand(-1,-1,8).unsqueeze(-1)]
X=torch.cat(feats,-1).float()
print('X',X.shape,flush=True)
def bpb(z): return float(F.binary_cross_entropy_with_logits(z,Y).item()/LN2*8.0)
for tr,te in [([0,1],[2,3]),([2,3],[0,1]),([0,2],[1,3])]:
    Xtr=X[tr].reshape(-1,X.shape[-1]); ytr=Y[tr].reshape(-1)
    Xte=X[te].reshape(-1,X.shape[-1]); yte=Y[te].reshape(-1)
    torch.manual_seed(0)
    net=nn.Sequential(nn.Linear(X.shape[-1],64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,1))
    nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
    opt=torch.optim.Adam(net.parameters(),lr=3e-3)
    for s in range(1500):
        idx=torch.randint(0,Xtr.shape[0],(4096,))
        out=net(Xtr[idx]).squeeze(-1)+R[tr].reshape(-1)[idx]
        loss=F.binary_cross_entropy_with_logits(out,ytr[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred=net(Xte).squeeze(-1)+R[te].reshape(-1)
        v=float(F.binary_cross_entropy_with_logits(pred,yte).item()/LN2*8)
    print('MLP',tr,'->',te,round(v,6),flush=True)
