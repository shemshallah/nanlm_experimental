import json
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[]
for f in sorted((root/'results301').glob('*.json')):
 r=json.loads(f.read_text())
 if 'args' not in r:continue
 a=r['args'];v=r.get('results',r.get('after'));row=dict(name=f.stem,width=a['width'],mode=a['mode'],parameters=r['parameters'],bits=r.get('bits',r.get('training_bits')),steps=a['steps'],clean=v['clean']['bpb'],noise=v['noise']['bpb'],neural=v['clean']['neural_bpb'],accuracy=v['clean']['accuracy']);rows.append(row)
print('| Run | Parameters | Exposure (bits) | Clean bits/bit | Noise bits/bit | Neural-only clean |')
print('|---|---:|---:|---:|---:|---:|')
for r in rows:print(f"| {r['name']} | {r['parameters']:,} | {r['bits']:,} | {r['clean']:.6f} | {r['noise']:.6f} | {r['neural']:.6f} |")
print('\nTotal completed experiments:',len(rows),'Aggregate exposure:',sum(r['bits'] for r in rows),'Aggregate optimizer updates:',sum(r['steps'] for r in rows))
