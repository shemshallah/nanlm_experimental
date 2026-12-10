"""Auxiliary out-of-corpus audit: installed public PyPI package descriptions.
Explicit disjoint package lists. Does not distribute descriptions. Versions/hashes recorded.
"""
import argparse,importlib.metadata as md,hashlib,json
from pathlib import Path
TRAIN='numpy scipy pandas torch matplotlib scikit-learn pydantic requests httpx networkx sympy fastapi pytest numba Pillow statsmodels gradio huggingface-hub jupyterlab sqlalchemy aiohttp beautifulsoup4 lxml rich typer click plotly xarray scikit-image openpyxl seaborn tqdm starlette jinja2 packaging joblib jsonschema psutil regex fsspec h5py pyarrow soundfile librosa opencv-python imageio nltk'.split()
DEV='polars altair pytesseract httpcore bokeh dask zarr cryptography uvicorn attrs tabulate markdown-it-py'.split()
def build(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];seen=set()
 for split,names in [('train',TRAIN),('dev',DEV)]:
  buf=bytearray()
  for name in names:
   try:d=md.distribution(name)
   except md.PackageNotFoundError:continue
   payload=d.metadata.get_payload()
   if not isinstance(payload,str) or not payload.strip():continue
   raw=payload.encode('utf8');h=hashlib.sha256(raw).hexdigest()
   if h in seen:continue
   seen.add(h);rows.append(dict(split=split,package=name,version=d.version,bytes=len(raw),offset=len(buf),sha256=h));buf.extend(raw)
  (out/(split+'.bin')).write_bytes(buf);print(split,len(buf))
 (out/'manifest.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);build(p.parse_args().out)
