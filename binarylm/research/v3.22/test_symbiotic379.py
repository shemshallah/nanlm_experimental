import torch
import torch.nn.functional as F

from symbiotic379 import ShellSymbioticFusion, fit_shell_fusion


def test_shell_symbiosis_identity_causality_and_chunking():
    torch.set_num_threads(1)
    torch.manual_seed(37911)
    b, t = 2, 193
    base = torch.randn(b, t, 2).log_softmax(-1)
    transport = torch.randn(b, t, 2).log_softmax(-1)
    legacy = torch.randn(b, t, 3, 3)
    repaired = torch.randn(b, t, 3, 3)
    targets = torch.randint(0, 2, (b, t))
    model = ShellSymbioticFusion()
    full, state, alpha, weights = model(
        base, transport, legacy, repaired, targets,
        return_diagnostics=True)
    assert torch.equal(alpha, torch.zeros_like(alpha))
    assert torch.allclose(full, base, atol=2e-6, rtol=0)
    assert torch.isfinite(weights).all()
    left, sl = model(base[:, :77], transport[:, :77], legacy[:, :77],
                     repaired[:, :77], targets[:, :77])
    right, sr = model(base[:, 77:], transport[:, 77:], legacy[:, 77:],
                      repaired[:, 77:], targets[:, 77:], sl)
    assert torch.equal(full, torch.cat((left, right), 1))
    assert all(torch.equal(state[k], sr[k]) for k in state)
    altered = targets.clone()
    altered[:, 100:] ^= 1
    future, _ = model(base, transport, legacy, repaired, altered)
    assert torch.equal(full[:, :100], future[:, :100])


def test_shell_symbiosis_uses_repaired_shells_and_trains():
    torch.set_num_threads(1)
    torch.manual_seed(37912)
    b, t = 1, 96
    base = torch.randn(b, t, 2).log_softmax(-1)
    transport = torch.randn(b, t, 2).log_softmax(-1)
    legacy = torch.randn(b, t, 3, 3)
    repaired = torch.randn(b, t, 3, 3)
    targets = torch.randint(0, 2, (b, t))
    model = ShellSymbioticFusion()
    with torch.no_grad():
        model.output.bias[-1] = 1.0
    a, _, _, wa = model(base, transport, legacy, repaired, targets,
                        return_diagnostics=True)
    changed = repaired.clone()
    changed[..., 0] = -changed[..., 0]
    z, _, _, wz = model(base, transport, legacy, changed, targets,
                        return_diagnostics=True)
    assert not torch.allclose(a, z) or not torch.allclose(wa, wz)

    rows = (base, transport, legacy, repaired, targets)
    fitted = fit_shell_fusion(rows, steps=3, unroll=24, warmup=12)
    pred, _, alpha, weights = fitted(
        base, transport, legacy, repaired, targets,
        return_diagnostics=True)
    assert torch.isfinite(pred).all()
    assert torch.isfinite(alpha).all()
    assert torch.isfinite(weights).all()
    assert torch.allclose(pred.exp().sum(-1), torch.ones_like(pred[..., 0]), atol=2e-6)
