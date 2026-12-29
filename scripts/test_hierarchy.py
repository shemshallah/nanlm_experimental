#!/usr/bin/env python3
"""CPU unit/integration tests for multilayer SymbioticHierarchy."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (  # noqa: E402
    ActiveConceptLexicon,
    BitFirstUnifiedLM,
    SymbioticHierarchy,
    bytes_to_bits_torch,
    load_unified_checkpoint,
    param_breakdown,
    param_count,
    save_unified_checkpoint,
)
from scripts.build_hierarchy_tensors_v74 import (  # noqa: E402
    hash_vector,
    load_wordnet_metadata,
    parse_wordnet_line,
    reconstruct_chunk_ranges,
)


TINY_CFG = dict(
    core_config=dict(d_model=32, n_layers=1, n_heads=2, head_dim=8,
                     mlp_hidden=32, conv_kernel=3, head_hid=16, chunk=8,
                     hash_buckets=64, hash_dim=8, hash_offsets=(0, 1, 2)),
    notokenlm_config=dict(d_model=16, n_layers=1, n_heads=2, head_dim=8,
                          mlp_hidden=32, conv_kernel=3, patch_sizes=(2, 4),
                          chunk=4, hash_buckets=64, hash_dim=8,
                          hash_offsets=(0, 1, 2)),
    bytelm_config=dict(d_model=16, n_layers=1, n_heads=2, head_dim=8,
                       mlp_hidden=32, conv_kernel=3, dilations=(1, 2),
                       patch_size=2, chunk=4, hash_buckets=64, hash_dim=8,
                       hash_offsets=(0, 1, 2)),
    fusion_hid=16, n_retrieval_channels=3,
    fusion_hash_buckets=64, fusion_hash_dim=8, fusion_hash_offsets=(0, 1, 2),
    definition_lexicon_concepts=8, definition_lexicon_members=3,
    definition_lexicon_key_dim=8, definition_lexicon_top_concepts=4,
    definition_lexicon_top_members=2, definition_lexicon_chunk=4,
    hierarchy_words=6, hierarchy_senses=5,
    hierarchy_meta_fields=4, hierarchy_word_dim=4, hierarchy_sense_dim=8,
    hierarchy_meta_dim=4, hierarchy_max_senses_per_word=2,
    hierarchy_max_chunks_per_sense=2, hierarchy_top_words=3,
    hierarchy_top_senses=2, hierarchy_top_chunks=2,
    hierarchy_top_members=2, hierarchy_chunk=3, hierarchy_loops=2,
    hierarchy_lexicon_key_dim=8, hierarchy_relation_types=3,
    hierarchy_max_relation_edges=10,
)


def populate_tiny(model):
    lex = model.definition_lexicon
    hier = model.hierarchy
    with torch.no_grad():
        for cid in range(3):
            keys = torch.randn(1, 3, 8)
            targets = torch.randint(0, 256, (1, 3))
            lex.write_concepts_batch(keys, targets, concept_ids=[cid])
    for wid in range(6):
        hier.populate_word(wid, torch.randn(4), torch.randn(4))
        hier.set_word_senses(wid, [wid % 5, (wid + 1) % 5])
    for sid in range(5):
        hier.populate_sense(sid, torch.randn(8), [sid % 3, (sid + 1) % 3])
        hier.populate_meta(
            sid, pos_vec=torch.randn(4), domain_vec=torch.randn(4),
            relation_vec=torch.randn(4), quality_vec=torch.randn(4))
    hier.set_relation_edges(torch.tensor(
        [[0, 0, 1], [1, 1, 2], [2, 2, 3]], dtype=torch.float32))


def test_tiny_module_paths():
    torch.manual_seed(0)
    lex = ActiveConceptLexicon(query_dim=16, concepts=8, members=3, key_dim=8,
                               top_concepts=4, top_members=2, chunk=2)
    for cid in range(3):
        lex.write_concepts_batch(torch.randn(1, 3, 8),
                                 torch.randint(0, 256, (1, 3)),
                                 concept_ids=[cid])
    lex.eval()
    hier = SymbioticHierarchy(
        query_dim=16, words=6, senses=5, word_dim=4, sense_dim=8,
        meta_dim=4, max_senses_per_word=2, max_chunks_per_sense=2,
        top_words=3, top_senses=2, top_chunks=2, top_members=2,
        chunk=3, loops=2, lexicon_key_dim=8, relation_types=3,
        max_relation_edges=10)
    for wid in range(6):
        hier.populate_word(wid, torch.randn(4), torch.randn(4))
        hier.set_word_senses(wid, [wid % 5, (wid + 1) % 5])
    for sid in range(5):
        hier.populate_sense(sid, torch.randn(8), [sid % 3, (sid + 1) % 3])
        hier.populate_meta(
            sid, pos_vec=torch.randn(4), domain_vec=torch.randn(4),
            relation_vec=torch.randn(4), quality_vec=torch.randn(4))
    hier.set_relation_edges(torch.tensor(
        [[0, 0, 1], [1, 1, 2]], dtype=torch.float32))
    h = torch.randn(2, 4, 16)
    tb = torch.randint(0, 2, (2, 4, 8)).float()
    # Zero gates = exact zero residual in eval mode.
    z = hier.read(h, tb, lexicon=lex)
    assert float(z.abs().max()) == 0.0
    # Training mode with zero gates must still get gate gradients.
    hier.train()
    out = hier.read(h, tb, lexicon=lex)
    out.sum().backward()
    assert hier.word_gate.grad is not None and float(hier.word_gate.grad.abs().sum()) > 0
    assert hier.sense_gate.grad is not None and float(hier.sense_gate.grad.abs().sum()) > 0
    assert hier.meta_gate.grad is not None and float(hier.meta_gate.grad.abs().sum()) > 0
    # Nonzero gates + loop produce residual, diagnostics, and loop-dependent output.
    with torch.no_grad():
        hier.word_gate.fill_(0.1); hier.sense_gate.fill_(0.1); hier.meta_gate.fill_(0.1)
        hier.loop_alpha.fill_(0.5)
        for n, p in hier.named_parameters():
            if n.startswith(("loop_", "meta_projs", "word_surface_proj",
                             "word_lemma_proj", "sense_proj")) or n in (
                                 "word_out_proj.weight", "meta_out_proj.weight"):
                torch.nn.init.normal_(p, std=0.1)
    hier.eval()
    res, st = hier.read_state(h, tb, lexicon=lex)
    assert res.shape == (2, 4, 8) and torch.isfinite(res).all()
    assert float(res.abs().max()) > 0.0
    for key in ("word_confidence", "sense_confidence", "meta_confidence",
                "word_unknown_mass", "sense_unknown_mass", "meta_unknown_mass",
                "loop_alpha", "sense_top_id", "meta_top_sense"):
        assert key in st
    with torch.no_grad():
        hier.loop_alpha.zero_()
        r0 = hier.read(h, tb, lexicon=lex)
        hier.loop_alpha.fill_(1.0)
        r1 = hier.read(h, tb, lexicon=lex)
    assert float((r1 - r0).abs().max()) > 0.0
    # Loop projections must receive gradients when loop_alpha is active.
    hier.train()
    out = hier.read(h, tb, lexicon=lex)
    out.sum().backward()
    assert hier.loop_word_to_sense.weight.grad is not None
    assert float(hier.loop_word_to_sense.weight.grad.abs().sum()) > 0
    assert hier.loop_sense_to_meta.weight.grad is not None
    print("TEST_TINY_MODULE_PATHS_OK", flush=True)


def test_tiny_model_integration_and_checkpoint():
    torch.manual_seed(3)
    m = BitFirstUnifiedLM(**TINY_CFG).eval()
    seg = torch.randint(0, 256, (1, 10))
    bits = bytes_to_bits_torch(seg)
    inp, tgt = bits[:, :-1], bits[:, 1:]
    with torch.no_grad():
        out_before = m.forward_bits(inp, tgt)
    populate_tiny(m)
    with torch.no_grad():
        out_after_pop = m.forward_bits(inp, tgt)
    # Hierarchy gates are zero; populating tensors must not change output.
    assert float((out_before - out_after_pop).abs().max()) == 0.0
    # Activate gates and ensure output changes and parameters receive grads.
    m.train()
    with torch.no_grad():
        m.hierarchy.word_gate.fill_(0.05)
        m.hierarchy.sense_gate.fill_(0.05)
        m.hierarchy.meta_gate.fill_(0.05)
        m.hierarchy.loop_alpha.fill_(0.2)
    out = m.forward_bits(inp, tgt)
    loss = out.float().pow(2).mean()
    loss.backward()
    hg = m.hierarchy.word_gate.grad
    assert hg is not None and float(hg.abs().sum()) > 0.0
    assert m.definition_lexicon is not None
    assert "hierarchy" in param_breakdown(m)
    # Save/load roundtrip preserves hierarchy config, pointers, keys and output.
    with tempfile.TemporaryDirectory() as td:
        ck = os.path.join(td, "tiny.pt")
        save_unified_checkpoint(ck, m, {"probe": "hierarchy"})
        m2, meta2 = load_unified_checkpoint(ck, device="cpu")
        m2.eval(); m.eval()
        assert m2.hierarchy is not None
        assert m2.config["hierarchy_words"] == TINY_CFG["hierarchy_words"]
        assert int(m2.hierarchy.word_valid.sum()) == 6
        assert int(m2.hierarchy.sense_valid.sum()) == 5
        assert int((m2.hierarchy.relation_edges[:, 0] >= 0).sum()) == 3
        with torch.no_grad():
            o1 = m.forward_bits(inp, tgt)
            o2 = m2.forward_bits(inp, tgt)
        assert float((o1 - o2).abs().max()) == 0.0
    print("TEST_TINY_MODEL_INTEGRATION_OK", flush=True)


def test_parser_and_hash():
    a = hash_vector("entity", 16, salt="x")
    b = hash_vector("entity", 16, salt="x")
    c = hash_vector("entity", 16, salt="y")
    assert torch.allclose(torch.from_numpy(a), torch.from_numpy(b))
    assert abs(float(a @ a) - 1.0) < 1e-5
    assert float(a @ c) < 0.99
    line = (b"00001740 03 n 01 entity 0 01 @ 00001765 u 0000 | "
            b"a physical thing that exists in some form")
    rec = parse_wordnet_line(line)
    assert rec is not None and rec["pos"] == "n"
    assert rec["words"] == ["entity"]
    assert len(rec["pointers"]) == 1
    assert rec["pointers"][0] == ("@", 1765, "u")
    # Synthetic WordNet zip + chunk range reconstruction.
    import zipfile
    with tempfile.TemporaryDirectory() as td:
        zp = os.path.join(td, "wn.zip")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("wordnet/data.noun", line + b"\n")
        recs, byref = load_wordnet_metadata(zp)
        assert len(recs) == 1
        assert ("n", 1740) in byref
    corpus = {"a": b"x" * 50, "b": b"y" * 25}
    ranges, total = reconstruct_chunk_ranges(["a", "b"], corpus, 24)
    assert ranges == [(0, 3, 49), (3, 4, 24)] and total == 4
    print("TEST_PARSER_HASH_OK", flush=True)


def main():
    test_parser_and_hash()
    test_tiny_module_paths()
    test_tiny_model_integration_and_checkpoint()
    print("HIERARCHY_TESTS_ALL_OK", flush=True)


if __name__ == "__main__":
    main()
