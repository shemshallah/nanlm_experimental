import argparse, time, copy, json
import numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from scripts.train_unified_joint_1h import set_nt_view, nt_logits
LN2=np.log(2.0)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',default='/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt')
    ap.add_argument('--view',default='notokenlm_ft18')
    ap.add_argument('--variants',default='head,last_dec,full')
    ap.add_argument('--lr',type=float,default=2e-5)
    ap.add_argument('--lr-head',type=float,default=1e-4)
    ap.add_argument('--block',type=int,default=256)
    ap.add_argument('--segments',default='0,1,2,3')
    ap.add_argument('--steps-per-block',type=int,default=1)
    a=ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    raw=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    sys=SSCFUnifiedExternalByteSystem(raw,device='cuda',verbose=False,load_external=True)
    nt=sys._backbones['notokenlm'][1]
    view=next(dict(v) for v in external_view_specs(sys.external_config) if v['id']==a.view)
    set_nt_view(nt,view)
    mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
    cal_lo=17_500_000; T=2048; B=4
    segs_np=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
    segs=torch.from_numpy(segs_np.astype(np.int64)).cuda()
    sel=[int(x) for x in a.segments.split(',') if x.strip()!='']
    def bpb_from_loss(total,count): return float(total/count/LN2)
    with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
        lg=nt(input_ids=segs[:,:-1]).logits.float()
        loss=F.cross_entropy(lg.reshape(-1,256),segs[:,1:].reshape(-1))
    base_bpb=float(loss.item()/LN2)
    print('BASELINE',a.view,'bpb',round(base_bpb,6),flush=True)
    # store base state on cpu? copy via gpu clone
    base_state={k:v.detach().clone() for k,v in nt.state_dict().items()}
    def reset_model():
        with torch.no_grad():
            for k,p in nt.named_parameters():
                p.copy_(base_state[k])
    def trainable_params(variant):
        names=[]
        for n,p in nt.named_parameters():
            if n.startswith('patcher.'): p.requires_grad_(False); continue
            if variant=='full':
                p.requires_grad_(True); names.append(n)
            elif variant=='last_dec':
                on = n.startswith('dec.3.') or n=='dec_nf' or n=='head'
                p.requires_grad_(on)
                if on: names.append(n)
            elif variant=='head':
                on = n=='head'
                p.requires_grad_(on)
                if on: names.append(n)
            elif variant=='dec_head':
                on = n.startswith('dec.') or n=='dec_nf' or n=='head'
                p.requires_grad_(on)
                if on: names.append(n)
            elif variant=='trunk_head':
                on = n.startswith('trunk.') or n.startswith('dec.') or n in ('head','dec_nf','down','down_nf','nf')
                p.requires_grad_(on)
                if on: names.append(n)
            else:
                raise ValueError(variant)
        return names
    def dyn_eval(variant,lr,block,steps_per_block=1):
        nt.train()
        names=trainable_params(variant)
        nparams=sum(p.numel() for p in nt.parameters() if p.requires_grad)
        total_loss=0.0; total_count=0; seg_bps=[]; t0=time.monotonic()
        for j in sel:
            reset_model()
            params=[p for p in nt.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(params,lr=lr,betas=(0.9,0.95),eps=1e-8,weight_decay=0.0)
            seg=segs_np[j]; seg_t=torch.from_numpy(seg.astype(np.int64)).cuda()
            j_loss=0.0; j_count=0
            a0=1
            while a0<T:
                b0=min(T,a0+block)
                inp=seg_t[:b0-1][None]  # predicts seg[1:b0]
                with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                    out=nt(input_ids=inp).logits[0].float()
                sl=out[a0-1:b0-1]
                tg=seg_t[a0:b0]
                loss_sum=F.cross_entropy(sl,tg,reduction='sum')
                with torch.no_grad():
                    j_loss+=float(loss_sum.detach().item()); j_count+=int(tg.numel())
                for _ in range(max(1,steps_per_block)):
                    opt.zero_grad(set_to_none=True)
                    # reuse first graph for first step; subsequent full recompute (rare)
                    if _==0:
                        l=loss_sum
                    else:
                        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                            out2=nt(input_ids=inp).logits[0].float()
                        l=F.cross_entropy(out2[a0-1:b0-1],tg,reduction='sum')
                    l.backward()
                    torch.nn.utils.clip_grad_norm_(params,1.0)
                    opt.step()
                # detach references
                del out, sl, loss_sum
                a0=b0
            seg_bps.append(bpb_from_loss(j_loss,j_count))
            total_loss+=j_loss; total_count+=j_count
        sec=time.monotonic()-t0
        return bpb_from_loss(total_loss,total_count),seg_bps,sec,nparams,names
    for variant in [v.strip() for v in a.variants.split(',') if v.strip()]:
        lr=a.lr_head if variant in ('head',) else a.lr
        # head needs larger lr often; allow variant:specific via lr
        bpb,seg_bps,sec,nparams,names=dyn_eval(variant,lr,a.block,a.steps_per_block)
        print('DYN',variant,'lr',lr,'block',a.block,'bpb',round(bpb,6),'segs',[round(x,6) for x in seg_bps],'sec',round(sec,1),'params',nparams,'names_head',names[:3],flush=True)
if __name__=='__main__': main()
