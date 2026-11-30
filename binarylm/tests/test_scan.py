import torch

from binarylm.scan import linear_scan, naive_scan


def test_forward_matches_naive():
    torch.manual_seed(0)
    for block in (1, 7, 32, 64):
        b, t, d = 3, 37, 5
        w = torch.randn(b, t, d, dtype=torch.float64)
        a = torch.rand(b, t, d, dtype=torch.float64) * 0.25
        s0 = torch.randn(b, d, dtype=torch.float64)
        out, state = linear_scan(w, a, s0, block=block)
        ref, ref_state = naive_scan(w, a, s0)
        assert torch.allclose(out, ref, atol=1e-10, rtol=1e-8)
        assert torch.allclose(state, ref_state, atol=1e-10, rtol=1e-8)


def test_backward_matches_autograd_reference():
    torch.manual_seed(1)
    b, t, d = 2, 19, 3
    w = torch.randn(b, t, d, dtype=torch.float64, requires_grad=True)
    a = (torch.rand(b, t, d, dtype=torch.float64) * 0.24 + 0.001).requires_grad_()
    s0 = torch.randn(b, d, dtype=torch.float64, requires_grad=True)

    out, state = linear_scan(w, a, s0, block=8)
    loss = (out.square().sum() + state.square().sum())
    loss.backward()

    w2 = w.detach().clone().requires_grad_()
    a2 = a.detach().clone().requires_grad_()
    s02 = s0.detach().clone().requires_grad_()
    ref, ref_state = naive_scan(w2, a2, s02)
    ref_loss = (ref.square().sum() + ref_state.square().sum())
    ref_loss.backward()

    assert torch.allclose(w.grad, w2.grad, atol=1e-9, rtol=1e-7)
    assert torch.allclose(a.grad, a2.grad, atol=1e-9, rtol=1e-7)
    assert torch.allclose(s0.grad, s02.grad, atol=1e-9, rtol=1e-7)


def test_gradcheck():
    torch.manual_seed(2)
    b, t, d = 2, 9, 3
    w = torch.randn(b, t, d, dtype=torch.float64, requires_grad=True)
    a = (torch.rand(b, t, d, dtype=torch.float64) * 0.2 + 0.01).requires_grad_()
    s0 = torch.randn(b, d, dtype=torch.float64, requires_grad=True)

    def fn(w, a, s0):
        out, state = linear_scan(w, a, s0, block=4)
        return out, state

    assert torch.autograd.gradcheck(fn, (w, a, s0), eps=1e-6, atol=1e-4)
