#!/usr/bin/env python3
"""Temporary: sweep online adaptation configs on cached calib features."""
import json, sys, time
from pathlib import Path
from scripts._offline_calib_eval import OfflineCalib
base = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
cands = json.loads(sys.argv[2]) if len(sys.argv) > 2 else []
cpu = "--gpu" not in sys.argv
oc = OfflineCalib()
oc.cpu_online = cpu
for c in cands:
    name = c.pop("name", "c")
    ov = json.loads(json.dumps(base))
    if "joint" in c:
        # optional alternate joint head override dict
        pass
    oa = c.pop("online", None)
    if oa is not None:
        cur = ov.get("online", {"enabled": True})
        cur.update(oa)
        ov["online"] = cur
    ov.update(c)
    t = time.monotonic()
    ev = oc.eval(ov)
    print("ONLINE_CAND", name, round(ev["score"], 8), "base", round(ev["base"], 8),
          [round(x, 6) for x in ev["segments"]], "sec", round(time.monotonic() - t, 1), flush=True)
