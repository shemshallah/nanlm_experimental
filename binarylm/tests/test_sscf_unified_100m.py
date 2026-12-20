import json
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_lattice import LatticeConfig, LexicalDeltaLattice
from binarylm.sscf_unified import (
    SSCFUnifiedLatticeSystem,
    SSCFUnifiedSystem,
    make_unified_lattice_checkpoint,
)


def tiny_lattice_config():
    return LatticeConfig(
        hidden=16,
        layers=1,
        heads=2,
        head_dim=8,
        lex_dim=4,
        lex_table_size=32,
        max_word_len=8,
        kernel=3,
        dilations=(1,),
        chunk=4,
    )


def build_checkpoint(tmp_path):
    base_unified = Path(__file__).resolve().parents[1] / "sscf_unified.pt"
    canonical = torch.load(base_unified, map_location="cpu", weights_only=False)
    torch.manual_seed(11)
    lattice = LexicalDeltaLattice(tiny_lattice_config()).eval()
    out = tmp_path / "sscf_unified_100m.pt"
    ckpt = make_unified_lattice_checkpoint(
        lattice.state_dict(),
        tiny_lattice_config(),
        canonical["weights"]["m3_warm_w"],
        base_unified,
        out,
        metrics={"note": "test fixture"},
    )
    return out, ckpt, lattice


def test_unified_lattice_checkpoint_roundtrip_and_format(tmp_path):
    path, saved, lattice = build_checkpoint(tmp_path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["format"] == SSCFUnifiedLatticeSystem.FORMAT
    assert "m3_warm_w" in loaded["weights"] and "lattice" in loaded["weights"]
    system = SSCFUnifiedLatticeSystem(path, device="cpu")
    assert system.lattice.param_count() == lattice.param_count()
    assert system.param_count() == lattice.param_count() + system.m3_warm_w.size
    assert system.sub_configs == ((0.25, 1.0), (0.15, 0.995), (0.35, 0.98))
    for p in system.lattice.parameters():
        assert not p.requires_grad


def test_unified_lattice_bit_logits_are_causal_and_finite(tmp_path):
    path, _, _ = build_checkpoint(tmp_path)
    system = SSCFUnifiedLatticeSystem(path, device="cpu")
    seg = np.frombuffer(b"the quick brown fox jumps over the lazy dog", dtype=np.uint8).copy()
    bits = system.wiki_bit_logits_from_segment(seg)
    assert bits.shape == (len(seg) * 8,)
    assert np.isfinite(bits).all()
    changed = seg.copy()
    changed[-3:] = np.frombuffer(b"XYZ", dtype=np.uint8)
    changed_bits = system.wiki_bit_logits_from_segment(changed)
    # All bit positions before the changed suffix are unchanged.
    cutoff = (len(seg) - 3) * 8
    assert np.allclose(bits[:cutoff], changed_bits[:cutoff], atol=0.0, rtol=0.0)
    assert not np.array_equal(bits[cutoff:], changed_bits[cutoff:])


def test_unified_lattice_predict_bits_and_score_segment(tmp_path):
    path, _, _ = build_checkpoint(tmp_path)
    system = SSCFUnifiedLatticeSystem(path, device="cpu")
    seg = np.frombuffer(b"ab cd ef gh ij klmnop", dtype=np.uint8).copy()
    T = len(seg) * 8
    rng = np.random.default_rng(12)
    X = rng.standard_normal((T, 132)).astype(np.float32)
    rawn = rng.standard_normal((T, 50)).astype(np.float32)
    y = rng.integers(0, 2, T).astype(np.float32)
    zbase = rng.standard_normal(T).astype(np.float32)
    ex = np.full(T, 16, dtype=np.float32)
    rss = np.zeros(T, dtype=np.float32)
    mask = system.mask_from_evidence(ex, rss)
    wiki_bits = rng.standard_normal(T).astype(np.float32)
    z = system.predict_bits(X, y, zbase, rawn=rawn, mask=mask,
                            wiki_bits=wiki_bits, use_wiki_expert=True)
    assert z.shape == (T,) and np.isfinite(z).all()
    z_no = system.predict_bits(X, y, zbase, rawn=rawn, mask=mask,
                               use_wiki_expert=False)
    assert z_no.shape == (T,) and np.isfinite(z_no).all()
    # score_segment uses the lattice byte trunk for the wiki evidence path.
    out = system.score_segment(seg, X, y, zbase, rawn=rawn, ex=ex, rss=rss)
    assert set(out) == {"bit_logits", "bpb"}
    assert np.isfinite(out["bit_logits"]).all()
    assert np.isfinite(out["bpb"])
