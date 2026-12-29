#!/usr/bin/env python3
"""Unit test for protected/evictable write policy and dynamic concept creation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import ActiveDefinitionMemory  # noqa: E402


def main():
    torch.manual_seed(7)
    dm = ActiveDefinitionMemory(query_dim=32, slots=16, key_dim=8,
                                value_dim=256, chunk=8, concept_capacity=2)
    h = torch.randn(1, 10, 32)
    tgt = torch.randint(0, 256, (1, 10))
    # 1) Fill 10 protected slots.
    w = dm.write_entries(h, tgt, protect=True, target_strength=4.0,
                         policy="evict_unprotected")
    assert w == 10
    assert int((dm.slot_protected > 0).sum()) == 10
    assert int((dm.slot_used > 0).sum()) == 10
    prot_idx = (dm.slot_protected > 0).nonzero(as_tuple=False).view(-1)
    prot_keys = dm.keys.data[prot_idx].clone()
    prot_vals = dm.values.data[prot_idx].clone()
    # 2) Fill remaining 6 free slots unprotected.
    h2 = torch.randn(1, 6, 32)
    tgt2 = torch.randint(0, 256, (1, 6))
    w2 = dm.write_entries(h2, tgt2, protect=False, policy="reject")
    assert w2 == 6
    assert int((dm.slot_used > 0).sum()) == 16
    # 3) Overflow with reject policy must write nothing and touch nothing.
    before_keys = dm.keys.data.clone()
    before_vals = dm.values.data.clone()
    w3 = dm.write_entries(h, tgt, protect=False, policy="reject")
    assert w3 == 0
    assert torch.equal(dm.keys.data, before_keys)
    assert torch.equal(dm.values.data, before_vals)
    # 4) Overflow with evict_unprotected may only evict unprotected slots.
    w4 = dm.write_entries(h, tgt, protect=False, policy="evict_unprotected")
    assert w4 > 0
    assert torch.equal(dm.keys.data[prot_idx], prot_keys)
    assert torch.equal(dm.values.data[prot_idx], prot_vals)
    assert int((dm.slot_protected > 0).sum()) == 10
    assert int((dm.slot_used > 0).sum()) == 16
    # 5) Explicit eviction never removes protected slots.
    ev = dm.evict_unprotected_slots(100)
    assert ev == 6
    assert int((dm.slot_protected > 0).sum()) == 10
    assert torch.equal(dm.keys.data[prot_idx], prot_keys)
    assert torch.equal(dm.values.data[prot_idx], prot_vals)
    # 6) Dynamic concept creation: 2 free concept IDs in order, third refused.
    dm2 = ActiveDefinitionMemory(query_dim=32, slots=64, key_dim=8,
                                 value_dim=256, chunk=8, concept_capacity=2)
    ids = []
    hs = torch.randn(1, 4, 32)
    ts = torch.randint(0, 256, (1, 4))
    for _ in range(3):
        cid, written = dm2.write_definition_sequence(
            hs, ts, protect=True, policy="reject")
        ids.append(cid)
    assert ids[0] == 0 and ids[1] == 1 and ids[2] is None
    assert int((dm2.concept_used > 0).sum()) == 2
    assert int((dm2.slot_protected > 0).sum()) == 8
    assert int((dm2.slot_used > 0).sum()) == 8
    # 7) Protected concepts are never recycled.
    cid, written = dm2.write_definition_sequence(
        hs, ts, protect=True, policy="reject",
        evict_unprotected_concept=True)
    assert cid is None and written == 0
    assert int((dm2.slot_protected > 0).sum()) == 8
    # 8) Unprotected concept can be recycled only when explicitly enabled.
    dm3 = ActiveDefinitionMemory(query_dim=32, slots=16, key_dim=8,
                                 value_dim=256, chunk=8, concept_capacity=1)
    c0, w0 = dm3.write_definition_sequence(
        hs, ts, protect=False, policy="reject")
    assert c0 == 0 and w0 == 4 and int((dm3.slot_protected > 0).sum()) == 0
    c1, w1 = dm3.write_definition_sequence(
        hs, ts, protect=True, policy="reject",
        evict_unprotected_concept=True)
    assert c1 == 0 and w1 == 4
    assert int((dm3.concept_used > 0).sum()) == 1
    assert int((dm3.slot_protected > 0).sum()) == 4
    assert int((dm3.slot_used > 0).sum()) == 4
    cid, written = c1, w1
    out = {
        "ok": True,
        "protected_slots": 10,
        "evicted_unprotected": ev,
        "dynamic_ids": ids,
        "protected_concept_recycle_refused": True,
        "recycled_concept_id": cid,
    }
    print("WRITE_POLICY_TEST", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
