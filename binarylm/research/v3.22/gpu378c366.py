"""Exact gpu378c366c matched runtime wrapper around gpu377.py (v3.78 runner).

This is the runtime that produced `gpu378c366c_report.json` (Modal T4,
app ap-I3ldlGvaZkwOZUfaIztVnl): the symbiotic378 dispatch in the Modal
harness invoked gpu377.py with the consol366c parent below. This wrapper
pins those exact matched settings; extra arguments are forwarded verbatim
to gpu377.py (e.g. --transport-parity on branches that support it).

Parent checkpoint (never substitute resume339):
  consol366c.pt  weights fingerprint
  79475b605b0c2b3e07833d020fe930dfd6b4f584a903d9a3e9a059c5998e5e91
  parent consol366b d71d1c17c851799ad94120b3c19cdc9b25dd86ece9fe2d88a65b33d4ef22ef03
  locations: Modal Volume /vol/ckpt/consol366c.pt
             Kaggle https://www.kaggle.com/datasets/shem42/nanlm-resume339-t4-hour1
             (file consol366c.pt in that dataset)

Matched settings: scale 50, chunk 256, eval-bits 16384 (two 16384-bit
segments per panel), threads 4, samples 4; panels default to all four
(wiki clean/noise, dev clean/noise) on this branch's gpu377.
"""
import runpy
import sys
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    gpu377 = here / "gpu377.py"
    argv = sys.argv[1:]

    def take(name, default):
        if name in argv:
            i = argv.index(name)
            value = argv[i + 1]
            del argv[i:i + 2]
            return value
        return default

    parent = take("--parent", "consol366c.pt")
    weights_hash = take("--expected-weights-hash", "79475b60")
    residual = take("--residual", "interfaces/residual/delta343.pt")
    posterior = take("--posterior", "interfaces/posterior/delta343.pt")
    train = take("--train", "wiki.train.raw")
    valid = take("--valid", "wiki.valid.raw")
    out = take("--out", "gpu378c366c_report.json")
    adapted_out = take("--adapted-out", "gpu378c366c_evidence.pt")
    transport_cache = take("--transport-cache", "transport365_index")

    sys.argv = [
        str(gpu377),
        "--device", "cuda", "--scale", "50",
        "--parent", parent,
        "--expected-weights-hash", weights_hash,
        "--residual", residual,
        "--posterior", posterior,
        "--train", train,
        "--valid", valid,
        "--out", out,
        "--adapted-out", adapted_out,
        "--transport-cache", transport_cache,
        "--chunk", "256", "--eval-bits", "16384", "--threads", "4",
        "--samples", "4",
        *argv,
    ]
    runpy.run_path(str(gpu377), run_name="__main__")


if __name__ == "__main__":
    main()
