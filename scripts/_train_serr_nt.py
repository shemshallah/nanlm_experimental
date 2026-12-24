import argparse,time,os,numpy as np,torch,torch.nn.functional as F
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
from binarylm.sscf_unified_v7 import set_nt_view
LN2=np.log(2.0)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ckpt',default='/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt')
    ap.add_argument('--view',default='notokenlm_ft18')
    ap.add_argument('--steps',type=int,default=300)
    ap.add_argument('--lr',type=float,default=5e-6)
    ap.add_argument('--log-every',type=int,default=30)
    ap.add_argument('--save',default='/home/ubuntu/data/serr_nt_ft.pt')
    ap.add_argument('--resume-state',default='')
    a=ap.parse_args()
    ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
    ext=ck['config']['external_hybrid']
    bb=ext['backbones']; nt_bb=[b for b in (bb if isinstance(bb,list) else list(bb.values())) if b.get('kind')=='notokenlm'][0]
    cfg=nt_bb['model_config']; views=nt_bb.get('views',[])
    view=next((v for v in views if v.get('id')==a.view),views[0])
    m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)).cuda().train(); m.config.theta=float(view.get('theta',2.4163)); set_nt_view(m,view)
    sd=ck['weights'].get('external_state_dicts',{}).get('notokenlm') or ck['weights'].get('notokenlm')
    sd={k.replace('_orig_mod.',''):v for k,v in sd.items()}
    m.load_state_dict(sd,strict=True)
    if a.resume_state and os.path.exists(a.resume_state):
        st=torch.load(a.resume_state,map_location='cpu',weights_only=False)
        if isinstance(st,dict) and 'state_dict' in st: st=st['state_dict']
        m.load_state_dict({k.replace('_orig_mod.',''):v for k,v in st.items()},strict=True)
        print('RESUMED',a.resume_state,flush=True)
    for p in m.patcher.parameters(): p.requires_grad_(False)
    mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
    cal_lo=17_500_000; cal_hi=17_508_192; T=2048; B=4
    art_lo=17_480_917; art_hi=17_512_284
    ranges=[(art_lo,cal_lo),(cal_hi,art_hi)]
    cal=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
    cal_t=torch.from_numpy(cal.astype(np.int64)).cuda()
    def calib_bpb():
        m.eval()
        with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
            lg=m(input_ids=cal_t[:,:-1]).logits.float()
            loss=F.cross_entropy(lg.reshape(-1,256),cal_t[:,1:].reshape(-1))
        m.train(); return float(loss/LN2)
    print('BASE_CALIB',round(calib_bpb(),6),'view',a.view,'ranges',ranges,flush=True)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=a.lr,betas=(0.9,0.95),eps=1e-8)
    rng=np.random.default_rng(1)
    def sample():
        arrs=[]
        while len(arrs)<B:
            aa,bb=ranges[int(rng.integers(0,len(ranges)))]; bb-=T
            o=int(rng.integers(aa,bb))
            arrs.append(np.asarray(mm[o:o+T],dtype=np.uint8).copy())
        return torch.from_numpy(np.stack(arrs).astype(np.int64)).cuda()
    t0=time.monotonic(); losses=[]
    for step in range(a.steps):
        seg=sample(); opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            lg=m(input_ids=seg[:,:-1]).logits.float()
        loss=F.cross_entropy(lg.reshape(-1,256),seg[:,1:].reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); losses.append(float(loss.detach()))
        if (step+1)%a.log_every==0:
            print('STEP',step+1,'train_loss',round(float(np.mean(losses[-a.log_every:])),5),'calib',round(calib_bpb(),6),'elapsed',round(time.monotonic()-t0,1),flush=True)
    if a.save:
        torch.save({'state_dict':m.state_dict(),'view':a.view,'step':a.steps,'ranges':ranges},a.save)
        print('SAVED',a.save,flush=True)
if __name__=='__main__': main()
