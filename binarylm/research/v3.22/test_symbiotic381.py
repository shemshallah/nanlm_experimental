"""Full-stack multi-view arbitration invariants."""
import torch
import torch.nn.functional as F
from symbiotic381 import (
    MultiViewFusion, build_multiview_candidates, multiview_oracle_diagnostics, operator_check
)


def test_multiview_operator_check():
    operator_check()


def test_builder_preserves_every_expert_and_appends_repaired_shells():
    b, t = 2, 13
    names = ("native", "transport_short", "transport_mid", "transport_long", "transport365", "symbiotic371")
    laws = {name: torch.randn(b, t, 2).log_softmax(-1) for name in names}
    legacy = torch.zeros(b, t, 3, 3)
    repaired = torch.zeros_like(legacy)
    legacy[..., 0, 1] = torch.log1p(torch.full((b, t), 3.0)) / 16
    repaired[..., 1, 0] = 0.75
    repaired[..., 1, 1] = torch.log1p(torch.full((b, t), 5.0)) / 16
    candidates, support = build_multiview_candidates(laws, names, legacy, repaired)
    assert candidates.shape == (b, t, len(names) + 3, 2)
    assert torch.equal(candidates[..., :len(names), :], torch.stack([laws[n] for n in names], -2))
    assert torch.allclose(support[..., 1], torch.full((b, t), 3.0))
    assert torch.allclose(support[..., -2], torch.full((b, t), 5.0))


def test_multiview_signed_head_can_correct_in_both_directions():
    b, t, n = 1, 16, 4
    anchor = torch.zeros(b, t, 2)
    anchor[..., 0] = anchor[..., 1] = -0.69314718
    candidates = anchor.unsqueeze(-2).expand(-1, -1, n, -1).clone()
    candidates[:, :, 0, :] = torch.tensor([-0.1, -2.4])
    candidates[:, :, 1, :] = torch.tensor([-2.4, -0.1])
    support = torch.ones(b, t, n)
    model = MultiViewFusion(n)
    with torch.no_grad():
        model.signed.bias[0] = 1.0
    _, _, _, positive = model(anchor, candidates, support, return_diagnostics=True)
    assert torch.all(positive[..., 1:] > 0)
    with torch.no_grad():
        model.signed.bias[0] = -1.0
    _, _, _, negative = model(anchor, candidates, support, return_diagnostics=True)
    assert torch.all(negative[..., 1:] < 0)


def test_multiview_teacher_distillation_has_finite_gradients():
    torch.manual_seed(38109)
    b, t, n = 1, 29, 5
    anchor = torch.randn(b, t, 2).log_softmax(-1)
    candidates = torch.randn(b, t, n, 2).log_softmax(-1)
    support = torch.rand(b, t, n)
    targets = torch.randint(0, 2, (b, t))
    model = MultiViewFusion(n).train()
    pred, _, attention, _ = model(anchor, candidates, support, targets,
                                  return_diagnostics=True)
    all_laws = torch.cat((anchor.unsqueeze(-2), candidates), -2)
    lp = all_laws.gather(-1, targets[:, :, None, None].expand(-1, -1, n+1, 1)).squeeze(-1)
    teacher = torch.softmax((lp - lp[..., :1]) / 0.5, -1).detach()
    loss = F.nll_loss(pred.reshape(-1, 2), targets.reshape(-1)) + 0.025 * (
        teacher * (teacher.clamp_min(1e-8).log() - attention.clamp_min(1e-8).log())
    ).sum(-1).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())



def test_oracle_diagnostic_detects_headroom_and_identifies_source():
    targets = torch.tensor([[1, 0, 1]])
    anchor = torch.full((1, 3, 2), -0.69314718)
    good = torch.where(targets[..., None] == 1,
                       torch.tensor([-4.6051702, -0.0100503]),
                       torch.tensor([-0.0100503, -4.6051702]))
    bad = good.flip(-1)
    uniform = anchor.unsqueeze(-2).expand(-1, -1, 3, -1)
    candidates = torch.cat((good.unsqueeze(-2), bad.unsqueeze(-2), uniform), -2)
    support = torch.zeros(1, 3, 5)
    diag = multiview_oracle_diagnostics(
        (anchor, candidates, support, targets), ("expert_a", "expert_b")
    )
    assert diag["oracle_best_gain_bpb"] > 5.0
    assert diag["fraction_any_source_beats_anchor"] == 1.0
    assert diag["winner_share"]["expert_a"] == 1.0
