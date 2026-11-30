"""Verify stream consumption, data provenance, and exact deterministic native continuation."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import hashlib,json,torch,numpy as np
from pathlib import Path
from foundation import load
from fast26 import enable
from probabilistic import generate_bits
from verify26 import eq
from layer27 import build,sha,enc

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 out={};source=torch.load('inherited_v25.pt',weights_only=True);pre=torch.load('pre_upstream.pt',weights_only=True)
 assert source['bits']==887226368 and pre['bits']==962723840
 for name,root,streams,start,count in [('enriched',Path('primary'),Path('streams'),source,54),('legacy_control',Path('matched_legacy/control'),Path('matched_legacy/streams'),pre,18)]:
  report=json.loads((root/'report.json').read_text());c=torch.load(root/'latest.pt',weights_only=True);rows=report['rows'];assert len(rows)==count and not report.get('stopped');assert c['bits']==rows[-1]['bits']==start['bits']+count*2**21==1000472576;assert c['updates']==start['updates']+count*32
  first=torch.load(root/'initial.pt',weights_only=True);assert all(eq(first[k],start[k]) for k in ['model','optimizer','bits','updates','rewires','lane_state','previous_bit'])
  for i,row in enumerate(rows):
   p=streams/f'stream_{i:04}.bin';v=p.read_bytes();assert sha(v)==row['sha256']==json.loads(p.with_suffix('.json').read_text())['sha256']
  v=(streams/'stream_0000.bin').read_bytes();y=torch.from_numpy(enc(v).reshape(32,-1)[:,:2048].copy()).float();x=torch.cat([c['previous_bit'],y[:,:-1]*2-1],1);f=enable(load('serial',c));g=enable(load('serial',c));a,l=f.update(x,y,c['lane_state']);b,m=g.update(x,y,c['lane_state']);assert l==m and torch.equal(a,b) and eq(f.checkpoint(),g.checkpoint());assert torch.equal(generate_bits(f,y[:1,:128],24,42),generate_bits(g,y[:1,:128],24,42));out[name]={'bits':c['bits'],'stream_hashes':len(rows),'exact_native_resume':True,'seeded_native_sampling':True,'initial_checkpoint_inheritance':True}
 payload={};noise=0
 for i in range(36,54):
  p=Path(f'streams/stream_{i:04}.bin');old=Path('pre_upstream')/p.name;raw=Path(f'streams/noise_{i:04}.bin').read_bytes();m=json.loads(p.with_suffix('.json').read_text());data,mask,stats=build(old.read_bytes(),raw,m['upstream_seed']);assert data==p.read_bytes() and mask==(Path('pre_upstream')/f'mask_{i:04}.bin').read_bytes();assert sha(old.read_bytes())==m['original_sha256'] and sha(raw)==m['noise_sha256'];assert sha(mask)==m['upstream_mask_sha256'];assert stats==m['upstream_payload_bits'];noise+=m['upstream_noise_bits']
  for k,v in stats.items():payload[k]=payload.get(k,0)+v
 out['upstream_layered']={'chunks_verified':18,'payload_by_layer':payload,'exact_noise_bits_inside_replaced_blocks':noise,'payload_bits':sum(payload.values()),'source_manifest':json.loads(Path('upstream/provenance.json').read_text()),'full_release_import_smoke':json.loads(Path('router_import_smoke.json').read_text())}
 Path('verification27.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='upstream_layered'},indent=2));print(payload,noise)
if __name__=='__main__':main()
