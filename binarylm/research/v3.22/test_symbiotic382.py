import torch

from symbiotic382 import RelationalFusion, fit_relational, operator_check, pairwise_oracle_diagnostics


def test_relational_operator_contracts():
    operator_check()


def test_requested_capacity_and_depth():
    model = RelationalFusion(candidate_sources=8)
    assert model.input[0].out_features == 192
    assert model.embedding.embedding_dim == 24
    context_linears = [m for m in model.context if isinstance(m, torch.nn.Linear)]
    pair_linears = [m for m in model.pair if isinstance(m, torch.nn.Linear)]
    assert [m.out_features for m in context_linears] == [192, 192, 192]
    assert [m.out_features for m in pair_linears] == [32, 16, 1]
    assert model.cross.num_heads == 4


def test_pair_scale_learns_without_breaking_identity():
    torch.manual_seed(38211)
    b, t, n = 1, 1024, 8
    anchor = torch.randn(b, t, 2).log_softmax(-1)
    candidates = torch.randn(b, t, n, 2).log_softmax(-1)
    support = torch.rand(b, t, n) * 8
    targets = torch.randint(0, 2, (b, t))
    rows = (anchor, candidates, support, targets)
    model = fit_relational(rows, steps=8, unroll=64, warmup=32, device="cpu")
    assert torch.isfinite(torch.tensor(list(model.fit_summary.values()), dtype=torch.float32)).all()
    assert model.fit_summary["holdout_bits"] >= 128
    assert torch.isfinite(model.pair_scale)
    assert float(model.pair_scale.detach().abs()) > 0.0, "pairwise intervention scale did not learn"
    assert torch.isfinite(model.score.weight).all()
    assert torch.isfinite(model.coefficient.weight).all()


def test_pairwise_oracle_is_diagnostic_and_finite():
    torch.manual_seed(38212)
    b, t, n = 1, 257, 5
    anchor = torch.randn(b, t, 2).log_softmax(-1)
    candidates = torch.randn(b, t, n, 2).log_softmax(-1)
    support = torch.rand(b, t, n)
    targets = torch.randint(0, 2, (b, t))
    result = pairwise_oracle_diagnostics((anchor, candidates, support, targets))
    assert result["pair_candidates_evaluated"] == (n + 1) * n // 2 * 3
    assert torch.isfinite(torch.tensor(list(result.values()), dtype=torch.float32)).all()
    assert 0.0 <= result["fraction_pair_beats_anchor"] <= 1.0
