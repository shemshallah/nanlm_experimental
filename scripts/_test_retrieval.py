import numpy as np, subprocess, os, time
import torch, torch.nn.functional as F
import torch.nn.functional as F
from binarylm.sscf_joint_diff import bytes_to_bits
LN2=np.log(2.0)
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; cal_hi=17_508_192; holdout=2_000_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
open('/home/ubuntu/data/calib.bin','wb').write(segs.tobytes())
orders='12,8,6,4,2,1'
t0=time.monotonic()
r=subprocess.run(['/home/ubuntu/data/retrieval_scan','/home/ubuntu/data/v3data/wiki.train.raw',str(cal_lo),str(cal_hi),str(holdout),orders,'/home/ubuntu/data/retr_bits.f32','/home/ubuntu/data/retr_meta.i32'],capture_output=True,text=True)
print(r.stderr, 'scan_sec',round(time.monotonic()-t0,2),flush=True)
bits=np.fromfile('/home/ubuntu/data/retr_bits.f32',dtype=np.float32).reshape(B,T,8)
meta=np.fromfile('/home/ubuntu/data/retr_meta.i32',dtype=np.int32).reshape(B,T)
y=bytes_to_bits(torch.from_numpy(segs.astype(np.int64))).numpy()
# evaluate positions i>=1 target y[:,i,:]
b=torch.from_numpy(bits[:,1:]); yy=torch.from_numpy(y[:,1:])
mask=(meta[:,1:]!=0)
print('coverage',float(mask.mean()),'orders',np.unique((meta[:,1:]>>24)[mask],return_counts=True),flush=True)
# standalone bpb all (zeros for no match) and on covered
loss=F.binary_cross_entropy_with_logits(b,yy,reduction='none')
print('standalone_all_bpb',float(loss.mean().item()/LN2*8),'covered_bpb',float(loss[mask].mean().item()/LN2*8) if mask.any() else None,flush=True)
# save numpy for later blending
np.save('/home/ubuntu/data/retr_calib_bits.npy',bits[:,1:,:]); np.save('/home/ubuntu/data/retr_calib_meta.npy',meta[:,1:])
