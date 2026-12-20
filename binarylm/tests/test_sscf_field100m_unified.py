import json
from pathlib import Path

import torch

from binarylm.sscf_field100m_unified import (
    SSCFUnifiedField100MSystem,
    make_unified_field100m_checkpoint,
)


def test_make_unified_field100m_checkpoint_format(tmp_path):
    source = Path(__file__).resolve().parents[1] / "sscf_unified.pt"
    field_ck = tmp_path / "field.pt"
    # Minimal fake expert state is sufficient for checkpoint packing metadata.
    torch.save(
        {"format": "sscf-field100m-experts-v1",
         "config": {"chunk": 64},
         "expert_states": [{"fake.weight": torch.zeros(2)}]},
        field_ck,
    )
    out = tmp_path / "unified_field100m.pt"
    ck = make_unified_field100m_checkpoint(
        field_ck, source, out, ensemble_mode="prob",
        metrics={"holdout_raw_bpb": 1.28}, meta={"note": "fixture"},
    )
    assert ck["format"] == SSCFUnifiedField100MSystem.FORMAT
    assert ck["config"]["field"]["experts"] == 1
    assert ck["config"]["field"]["ensemble_mode"] == "prob"
    assert "wiki_shared" in ck["weights"]
    assert "field_experts" in ck["weights"]
    assert ck["meta"]["field_expert_parameters"] == 2
    assert ck["meta"]["note"] == "fixture"
    loaded = torch.load(out, map_location="cpu", weights_only=False)
    assert loaded["format"] == SSCFUnifiedField100MSystem.FORMAT
    assert loaded["config"]["field"]["chunk"] == 64
    # ensure JSON-ish metadata remains serializable
    json.dumps(loaded["config"])
