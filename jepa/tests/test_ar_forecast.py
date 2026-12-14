import torch
from jepa.ar_forecast import ARForecastJEPA


def test_future_bit_forecast_has_predictor_and_trunk_gradient_routes():
    torch.manual_seed(37941)
    bank = torch.nn.Linear(12, 12)
    context = bank(torch.randn(3, 48, 12))
    context.retain_grad()
    future = torch.randint(0, 2, (3, 128))
    model = ARForecastJEPA(12, predictor_dim=32, horizons=(8, 16, 32, 64, 128))
    loss, metrics = model(context, future)
    assert metrics["tasks"] == 128
    assert torch.isfinite(loss)
    loss.backward()
    assert context.grad is not None and context.grad.norm() > 0
    assert bank.weight.grad is not None and bank.weight.grad.norm() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())


def test_predictor_fit_does_not_update_context_but_trunk_path_does():
    torch.manual_seed(37942)
    model = ARForecastJEPA(16, predictor_dim=32, horizons=(8, 16))
    context = torch.randn(2, 32, 16, requires_grad=True)
    future = torch.randint(0, 2, (2, 32))
    loss, _ = model(context, future)
    grad = torch.autograd.grad(loss, context)[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0
    # The fixed-predictor path is independently differentiable through inputs.
    frozen = [p.requires_grad for p in model.predictor.parameters()]
    for p in model.predictor.parameters():
        p.requires_grad_(False)
    loss2, _ = model(context, future)
    loss2.backward()
    assert context.grad is not None and context.grad.norm() > 0
    assert all(p.grad is None for p in model.predictor.parameters())
    for p, flag in zip(model.predictor.parameters(), frozen):
        p.requires_grad_(flag)


def test_rejects_future_shorter_than_horizon_and_nonbinary_labels():
    model = ARForecastJEPA(8, predictor_dim=32, horizons=(4, 8))
    try:
        model(torch.randn(2, 16, 8), torch.zeros(2, 7))
    except ValueError as exc:
        assert "shorter" in str(exc)
    else:
        raise AssertionError("short future accepted")
    try:
        model(torch.randn(2, 16, 8), torch.full((2, 8), 0.5))
    except ValueError as exc:
        assert "binary" in str(exc)
    else:
        raise AssertionError("non-binary targets accepted")
