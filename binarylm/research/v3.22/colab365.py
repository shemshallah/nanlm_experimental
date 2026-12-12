"""Colab handoff for v3.65. Run from updated repository; inputs remain intact."""
import argparse
import datetime
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--retrieval-mib",type=int,choices=(32,64,128,256),default=128)
    p.add_argument("--eval-bits",type=int,default=131072)
    p.add_argument("--fusion-bits",type=int,default=32768)
    p.add_argument("--distill-bits",type=int,default=65536)
    p.add_argument("--samples",type=int,choices=(0,4,8),default=8)
    p.add_argument("--probe-seeds",type=int,default=0)
    p.add_argument("--probe-bytes",type=int,default=32)
    a=p.parse_args()
    code=Path(__file__).resolve().parent
    root=Path("/content/drive/MyDrive")
    if not root.is_dir():
        from google.colab import drive
        drive.mount("/content/drive")
    drive=root/"NaNLM_colab";ckpt=drive/"ckpt"
    parent=ckpt/"resume339_s50_chunk02.pt"
    adapted=ckpt/"hybrid364_chunk02_evidence.pt"
    train=drive/"data/wiki.train.raw";valid=drive/"data/wiki.valid.raw"
    for f in (parent,adapted,train,valid):
        if not f.is_file() or not f.stat().st_size:raise FileNotFoundError(f)
    import torch
    assert torch.cuda.is_available(),"Select a CUDA GPU runtime"
    print("GPU",torch.cuda.get_device_name(0),flush=True)
    try:import numba
    except ImportError:subprocess.run([sys.executable,"-m","pip","install","-q","numba"],check=True)
    env=os.environ.copy()
    if not env.get("GH_TOKEN"):
        try:
            from google.colab import userdata
            token=userdata.get("GH_TOKEN")
            if token:env["GH_TOKEN"]=token.strip()
        except Exception:pass
    env["GH_PROMPT_DISABLED"]="1"
    interfaces=drive/"interfaces/v343_s50"
    for kind in ("residual","posterior"):
        dest=interfaces/kind/"delta343.pt";dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.is_file() and dest.stat().st_size:continue
        local=Path("/content/nanlm_colab_work/interfaces/v364")/kind/"delta343.pt"
        if not local.is_file():
            with tempfile.TemporaryDirectory(prefix="nanlm365_") as tmp:
                subprocess.run(["gh","run","download","48834382920","--repo","shemshallah/nanlm_experimental",
                    "-n",f"wide343-50-{kind}","-D",tmp],env=env,check=True)
                stage=dest.with_suffix(".tmp");shutil.copy2(Path(tmp)/"delta343.pt",stage);os.replace(stage,dest)
        else:
            stage=dest.with_suffix(".tmp");shutil.copy2(local,stage);os.replace(stage,dest)
        assert dest.stat().st_size
    # Local synthetic gate before spending GPU time.
    subprocess.run([sys.executable,str(code/"test_transport365.py")],cwd=code,check=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run=f"hybrid365_chunk02_{a.retrieval_mib}mib_{stamp}"
    fusion=ckpt/f"fusion365_chunk02_{a.retrieval_mib}mib_{a.fusion_bits}bits.pt"
    report=ckpt/f"{run}.json";student=ckpt/f"{run}_student.pt"
    cmd=[sys.executable,"-u","gpu365.py","--scale","50","--device","cuda",
        "--parent",str(parent),"--adapted-in",str(adapted),
        "--residual",str(interfaces/"residual/delta343.pt"),
        "--posterior",str(interfaces/"posterior/delta343.pt"),
        "--train",str(train),"--valid",str(valid),"--chunk","256","--threads","4",
        "--retrieval-mib",str(a.retrieval_mib),"--fusion-bits",str(a.fusion_bits),
        "--eval-bits",str(a.eval_bits),"--samples",str(a.samples),"--all-panels",
        "--probe-seeds",str(a.probe_seeds),"--probe-bytes",str(a.probe_bytes),"--out",str(report)]
    cmd+=["--fusion-in" if fusion.is_file() else "--fusion-out",str(fusion)]
    if a.distill_bits:cmd+=["--distill-bits",str(a.distill_bits),"--distill-out",str(student)]
    print("REPORT",report,"\nSTUDENT",student if a.distill_bits else "(disabled)",flush=True)
    subprocess.run(cmd,cwd=code,env=env,check=True)

if __name__=="__main__":main()
