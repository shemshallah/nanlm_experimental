import argparse, glob, json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
LN2=np.log(2.0)
def load_shards(dirs, device):
    files=[]
    for d in dirs: files += sorted(glob.glob(d+'/shard_*.npz'))
    E=[]; Y=[]; R=[]
    for f in files:
        z=np.load(f,allow_pickle=True)
        E.append(torch.from_numpy(z['expert_bits']))
        Y.append(torch.from_numpy(z['y_bits']))
        R.append(torch.from_numpy(z['router_bits']))
    return (torch.stack(E,0).to(device), torch.stack(Y,0).to(device), torch.stack(R,0).to(device), len(files))
def load_calib(device):
    z=np.load('/home/ubuntu/data/calib_cache_portable_shared.npz')
    E=torch.stack([torch.from_numpy(z[f'train_calib__{j}__expert']) for j in range(4)],0)
    Y=torch.stack([torch.from_numpy(z[f'train_calib__{j}__y']) for j in range(4)],0)
    R=torch.stack([torch.from_numpy(z[f'train_calib__{j}__router']) for j in range(4)],0)
    return E.to(device),Y.to(device),R.to(device)
def build_features(E,Y,R,names):
    # E [N,E,T,8] -> z [N,T,8,E]
    z=E.permute(0,2,3,1).contiguous()
    yb=(Y>0.5)
    N,_,T,_=E.shape
    pref=torch.zeros((N,T,8),dtype=torch.long,device=E.device)
    for b in range(1,8):
        pref[:,:,b]=(pref[:,:,b-1]<<1)|yb[:,:,b-1].long()
    feats=[]
    if 'z' in names: feats.append(z)
    if 'p' in names: feats.append(torch.sigmoid(z))
    if 'r' in names: feats.append(R.unsqueeze(-1))
    if 'bitoh' in names:
        oh=torch.nn.functional.one_hot(torch.arange(8,device=E.device),8).float().view(1,1,8,8).expand(N,T,8,8)
        feats.append(oh)
    if 'pref' in names:
        pf=torch.zeros((N,T,8,7),device=E.device)
        for b in range(1,8):
            for j in range(b): pf[:,:,b,j]=yb[:,:,j].float()
        feats.append(pf)
    if 'stats' in names:
        feats += [z.mean(-1,keepdim=True), z.std(-1,keepdim=True), z.amax(-1,keepdim=True), z.amin(-1,keepdim=True)]
    return torch.cat(feats,-1)
class Head(nn.Module):
    def __init__(self,fin,hid=128,layers=2,residual=True):
        super().__init__()
        mods=[]; d=fin
        for _ in range(layers):
            mods += [nn.Linear(d,hid), nn.GELU()]; d=hid
        mods.append(nn.Linear(d,1))
        self.net=nn.Sequential(*mods); self.residual=residual
        if residual: nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,r=None):
        o=self.net(x).squeeze(-1)
        if self.residual and r is not None: o=o+r
        return o
def bpb(pred,y): return float(F.binary_cross_entropy_with_logits(pred.float(),y.float()).item()/LN2*8.0)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=1200)
    ap.add_argument('--hid',type=int,default=128)
    ap.add_argument('--batch',type=int,default=8192)
    ap.add_argument('--lr',type=float,default=2e-3)
    ap.add_argument('--residual',action='store_true',default=True)
    ap.add_argument('--dirs',default='/home/ubuntu/data/shards_portable_wiki,/home/ubuntu/data/shards_portable_mixed')
    a=ap.parse_args()
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    E,Y,R,nf=load_shards(a.dirs.split(','),dev)
    Ec,Yc,Rc=load_calib(dev)
    print('loaded shards',E.shape,'nf',nf,'device',dev,flush=True)
    mask_c=torch.ones_like(Yc,dtype=torch.bool); mask_c[:,0,:]=False
    print('CALIB router',round(bpb(Rc[mask_c],Yc[mask_c]),6),flush=True)
    configs=[
        ('z_p_r',('z','p','r')),
        ('z_p_r_pref_bitoh_stats',('z','p','r','pref','bitoh','stats')),
        ('p_r_pref_bitoh_stats',('p','r','pref','bitoh','stats')),
    ]
    for cname,names in configs:
        t0=time.monotonic()
        X=build_features(E,Y,R,names)
        Xc=build_features(Ec,Yc,Rc,names)
        fin=X.shape[-1]
        flat=X.reshape(-1,fin); yflash=Y.reshape(-1)
        rflat=R.reshape(-1)
        valid=torch.ones(E.shape[0],E.shape[2],8,dtype=torch.bool,device=dev); valid[:,0,:]=False
        valid_idx=torch.nonzero(valid.reshape(-1)).squeeze(-1)
        xc_tail=Xc[:,1:].reshape(-1,fin); rc_tail=Rc[:,1:].reshape(-1); yc_tail=Yc[:,1:].reshape(-1)
        model=Head(fin,a.hid,2,a.residual).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
        for s in range(a.steps):
            idx=valid_idx[torch.randint(0,valid_idx.numel(),(a.batch,),device=dev)]
            out=model(flat[idx],rflat[idx] if a.residual else None)
            loss=F.binary_cross_entropy_with_logits(out,yflash[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            if (s+1)%300==0:
                with torch.no_grad():
                    pred=model(xc_tail,rc_tail if a.residual else None)
                    v=bpb(pred,yc_tail)
                print('CFG',cname,'step',s+1,'calib',round(v,6),'sec',round(time.monotonic()-t0,1),flush=True)
        del X,Xc,model
        torch.cuda.empty_cache()
if __name__=='__main__': main()
