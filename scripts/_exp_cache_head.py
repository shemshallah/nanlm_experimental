import glob, glob as _g, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
LN2=np.log(2.0)
torch.set_num_threads(4)
def load_shards(dirs):
    files=[]
    for d in dirs:
        files += sorted(glob.glob(d+'/shard_*.npz'))
    E=[]; Y=[]; R=[]; metas=[]
    for f in files:
        z=np.load(f,allow_pickle=True)
        E.append(torch.from_numpy(z['expert_bits']).half()) # [E,T,8]
        Y.append(torch.from_numpy(z['y_bits']).half())
        R.append(torch.from_numpy(z['router_bits']).half())
        try: metas.append(json.loads(str(z['meta'])))
        except Exception: metas.append({})
    return torch.stack(E,0), torch.stack(Y,0), torch.stack(R,0), metas
def load_calib(path='/home/ubuntu/data/calib_cache_portable_shared.npz'):
    z=np.load(path)
    E=torch.stack([torch.from_numpy(z[f'train_calib__{j}__expert']).half() for j in range(4)],0)
    Y=torch.stack([torch.from_numpy(z[f'train_calib__{j}__y']).half() for j in range(4)],0)
    R=torch.stack([torch.from_numpy(z[f'train_calib__{j}__router']).half() for j in range(4)],0)
    return E,Y,R
def bpb(logits,y,mask=None):
    l=F.binary_cross_entropy_with_logits(logits.float(),y.float(),reduction='none')
    if mask is not None: l=l[mask]
    return float(l.mean().item()/LN2*8.0)
def make_features(E,Y,R):
    # E [N,E,T,8], Y [N,T,8], R [N,T,8]; returns [N,T,8,F]
    N,Ne,T,_=E.shape
    z=E.permute(0,2,3,1).float() # [N,T,8,E]
    p=torch.sigmoid(z)
    r=R.float().unsqueeze(-1)
    # byte prefix bits (causal): at bit b prefix consists of Y[:,:, :b]; build prefix index 0..255
    # bits matrix already Y
    yb=(Y.float()>0.5)
    shifts=torch.arange(7,-1,-1)
    # prefix index per bit: for bit b, prefix bits already observed: bits 0..b-1
    pref=torch.zeros((N,T,8),dtype=torch.long)
    # compute from Y bits: prefix integer of length b
    for b in range(1,8):
        pref[:,:,b]=(pref[:,:,b-1]<<1)|yb[:,:,b-1].long()
    pref_f=torch.nn.functional.one_hot(pref,256).float() # huge [N,T,8,256] = 117*2048*8*256*4 = 2GB! too big
    return z,p,r,pref
# Instead avoid 256 one-hot; use dictionary modulation/embedding for prefix
class FeatureBuilder:
    def __init__(self, E, Y, R):
        self.E=E.half(); self.Y=Y.half(); self.R=R.half()
        N,Ne,T,_=E.shape
        z=E.permute(0,2,3,1).float()
        yb=(Y.float()>0.5)
        pref=torch.zeros((N,T,8),dtype=torch.long)
        for b in range(1,8):
            pref[:,:,b]=(pref[:,:,b-1]<<1)|yb[:,:,b-1].long()
        self.pref=pref
        self.bitoh=torch.nn.functional.one_hot(torch.arange(8),8).float().view(1,1,8,8).expand(N,T,8,8)
    def get(self, idx, names=('z','p','r','bitoh','pref')):
        feats=[]
        z=self.E[idx].permute(0,2,3,1).float()
        if 'z' in names: feats.append(z)
        if 'p' in names: feats.append(torch.sigmoid(z))
        if 'r' in names: feats.append(self.R[idx].float().unsqueeze(-1))
        if 'bitoh' in names: feats.append(self.bitoh[idx])
        if 'pref' in names:
            p=self.pref[idx]
            # causal prefix bits explicit 7 dims
            pf=torch.zeros((*p.shape,7))
            for b in range(1,8):
                for j in range(b):
                    pf[:,:,b,j]=p[:,:,j].float()
            feats.append(pf)
        if 'stats' in names:
            feats += [z.mean(-1,keepdim=True), z.std(-1,keepdim=True), z.amax(-1,keepdim=True), z.amin(-1,keepdim=True)]
        return torch.cat(feats,-1)
class MLPHead(nn.Module):
    def __init__(self, fin, hid=96):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(fin,hid),nn.GELU(),nn.Linear(hid,hid),nn.GELU(),nn.Linear(hid,1))
    def forward(self,x): return self.net(x).squeeze(-1)
def main():
    t0=time.time()
    dirs=['/home/ubuntu/data/shards_portable_wiki','/home/ubuntu/data/shards_portable_mixed']
    Etr,Ytr,Rtr,metas=load_shards(dirs)
    Ec,Yc,Rc=load_calib()
    print('loaded',Etr.shape,Ec.shape,'sec',round(time.time()-t0,1), 'sources', {m.get('source') for m in metas}, flush=True)
    # tail mask: exclude first byte (t=0)
    mask_tr=torch.ones(Etr.shape[0],Etr.shape[2],8,dtype=torch.bool); mask_tr[:,0,:]=False
    mask_c=torch.ones(Ec.shape[0],Ec.shape[2],8,dtype=torch.bool); mask_c[:,0,:]=False
    print('BASE router train',round(bpb(Rtr,Ytr,mask_tr),6),'calib',round(bpb(Rc,Yc,mask_c),6), flush=True)
    # bitavg baseline
    ztr=Etr.permute(0,2,3,1).float()
    zc=Ec.permute(0,2,3,1).float()
    print('BASE bitavg calib',round(bpb(zc.mean(-1),Yc,mask_c),6), flush=True)
    fb_tr=FeatureBuilder(Etr,Ytr,Rtr); fb_c=FeatureBuilder(Ec,Yc,Rc)
    for names in [('z',),('p',),('z','p'),('z','p','r'),('z','p','r','bitoh','pref'),('z','p','r','bitoh','pref','stats')]:
        Xc=fb_c.get(torch.arange(Ec.shape[0]),names)
        fin=Xc.shape[-1]
        model=MLPHead(fin,96)
        opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4)
        N,Ne,T,_=Etr.shape
        # precompute features for all train? huge maybe; build on batch from shard indices
        bs_shards=4
        steps=600
        for s in range(steps):
            idx=torch.randint(0,N,(bs_shards,))
            x=fb_tr.get(idx,names).reshape(-1,fin)
            y=fb_tr.Y[idx].reshape(-1,8).float()
            # random subset of bits
            sel=torch.randint(0,y.shape[0],(2048,))
            out=model(x[sel])
            loss=F.binary_cross_entropy_with_logits(out,y[sel])
            opt.zero_grad(); loss.backward(); opt.step()
            if (s+1)%200==0:
                with torch.no_grad():
                    xc=Xc[:,1:].reshape(-1,fin); yc=fb_c.Y[:,1:].reshape(-1,8).float()
                    pred=model(xc).reshape(Ec.shape[0],-1,8)
                    v=bpb(pred,fb_c.Y[:,1:],None)
                print('STEP',s+1,'names',names,'calib_tail',round(v,6),'sec',round(time.time()-t0,1), flush=True)
main()
