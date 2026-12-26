#!/usr/bin/env python3
"""Smoke-test causal generation from a self-contained portable unified checkpoint."""
from __future__ import annotations
import argparse, json, time
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--new-bytes", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(
        a.checkpoint, base_checkpoint=None, device=a.device, verbose=True,
        load_external=True, external_weights_dir=None)
    prompts = [
        ("factual", b"The capital of France is"),
        ("arithmetic", b"Question: What is 2 + 2?\nAnswer:"),
        ("coding", b"def add(a, b):\n    return"),
        ("logic", b"Question: If all cats are animals and Tom is a cat, then Tom is an"),
    ]
    rows = []
    for name, prompt in prompts:
        t1 = time.monotonic()
        out = system.generate_portable(prompt, max_new_bytes=a.new_bytes,
                                       temperature=a.temperature, greedy=a.greedy)
        text = out.decode("utf-8", errors="replace")
        rows.append({"name": name, "output": text, "seconds": time.monotonic() - t1})
        print("GEN", name, repr(text), "sec", round(time.monotonic() - t1, 1), flush=True)
    print("SUMMARY", json.dumps({"elapsed": time.monotonic() - t0, "portable_static": system.portable_static is not None,
                                 "rows": rows}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
