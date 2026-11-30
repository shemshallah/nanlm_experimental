import torch,json,sys
from pathlib import Path
from foundation import load
from bank_geometry import measure
torch.set_num_threads(1);stage=sys.argv[1];r={}
for arm in sys.argv[2:]:
 path=f'{arm}/{stage}.pt' if not arm.startswith('horizon') else f'{arm}/latest.pt'
 f=load('serial' if arm.startswith('horizon') else arm,torch.load(path,weights_only=True)).eval();r[arm]=measure(f)
 Path(f'geometry25_{stage}.json').write_text(json.dumps(r,indent=2));print(arm,r[arm]['bits'],[round(z['effective_rank'],4) for z in r[arm]['bank_spectrum']],r[arm]['readout_ablation'],flush=True)
