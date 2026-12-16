"""Focused invariants for the signed shell arbitration candidate."""
import torch
from symbiotic380 import SignedShellFusion, operator_check


def test_signed_shell_operator_check():
    operator_check()


def test_signed_coefficients_can_be_positive_and_negative():
    torch.manual_seed(38002)
    b, t = 1, 32
    base = torch.zeros(b, t, 2)
    base[..., 0] = base[..., 1] = -0.69314718
    transport = base.clone()
    legacy = torch.zeros(b, t, 3, 3)
    repaired = torch.zeros_like(legacy)
    model = SignedShellFusion()
    with torch.no_grad():
        model.output.bias[0] = 1.0
        model.output.bias[1] = -1.0
    _, _, coeff, _ = model(base, transport, legacy, repaired,
                           return_diagnostics=True)
    assert torch.all(coeff[..., 0] > 0)
    assert torch.all(coeff[..., 1] < 0)


def test_signed_shell_zero_init_is_exact_identity_with_nonzero_evidence():
    torch.manual_seed(38003)
    b, t = 1, 41
    base = torch.randn(b, t, 2).log_softmax(-1)
    transport = torch.randn(b, t, 2).log_softmax(-1)
    legacy = torch.randn(b, t, 3, 3)
    repaired = torch.randn(b, t, 3, 3)
    model = SignedShellFusion()
    out, _, coeff, interaction = model(base, transport, legacy, repaired,
                                         return_diagnostics=True)
    assert torch.allclose(out, base, atol=2e-6, rtol=0)
    assert torch.count_nonzero(coeff) == 0
    assert torch.count_nonzero(interaction) == 0
