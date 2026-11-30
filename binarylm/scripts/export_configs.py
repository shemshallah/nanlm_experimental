#!/usr/bin/env python3
"""Write the effective phase and training configuration to configs/*.json."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from binarylm.corpus.build import PHASES
from binarylm.train import TrainConfig


def main() -> None:
    out = Path("configs")
    out.mkdir(exist_ok=True)
    phases = []
    for p in PHASES:
        d = asdict(p)
        phases.append(d)
    (out / "phases.json").write_text(json.dumps({"phases": phases}, indent=2))
    cfg = TrainConfig()
    (out / "run_10b.json").write_text(json.dumps(cfg.to_json(), indent=2))
    total = sum(p.bits for p in PHASES)
    print(f"wrote {out/'phases.json'} and {out/'run_10b.json'}; total bits={total/1e9:.3f}B")


if __name__ == "__main__":
    main()
