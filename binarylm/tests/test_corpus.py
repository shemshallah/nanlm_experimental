import json

import numpy as np

from binarylm.corpus.build import PHASES, PhaseConfig, build_phase, build_chunk, _init_worker
from binarylm.corpus.text import build_pools


def _tiny_pools(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    import gzip
    docs = [
        {"id": "a", "split": "train", "text": "the quick brown fox jumps over the lazy dog. " * 50},
        {"id": "b", "split": "train", "text": "alpha beta gamma delta epsilon zeta eta theta. " * 50},
        {"id": "c", "split": "val", "text": "validation text for the probe. " * 50},
    ]
    with gzip.open(raw / "tiny.jsonl.gz", "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    pools_path = tmp_path / "pools.pkl"
    build_pools(raw, pools_path, max_chars=10_000, max_sentences=50, max_paragraphs=5, bpe_vocab=128)
    return pools_path


def test_phase_build_smoke(tmp_path):
    pools_path = _tiny_pools(tmp_path)
    phase = PhaseConfig(
        name="tiny",
        bits=65536,
        block_bits=8192,
        gap_mean=8,
        unit_weights={"letter_space": 1.0},
        seed=1,
    )
    out = build_phase(phase, pools_path, tmp_path / "out", workers=1, chunk_bits=65536, verbose=False)
    assert out["bits"] == 65536
    assert (tmp_path / "out" / "tiny_train.bin").stat().st_size == 65536 // 8
    assert out["payload_bits"] > 0


def test_all_default_phases_smoke(tmp_path):
    pools_path = _tiny_pools(tmp_path)
    for phase in PHASES:
        bits = phase.block_bits * 2
        cfg = PhaseConfig(**phase.__dict__)
        cfg.bits = bits
        out = build_phase(
            cfg,
            pools_path,
            tmp_path / "out",
            bits=bits,
            workers=1,
            chunk_bits=bits,
            verbose=False,
        )
        assert out["bits"] == bits
        assert out["payload_bits"] >= 0
