import torch

from jepa.model import MultiScaleJEPA, build_jepa, ema_update, _cross_batch_loss


def test_multiscale_jepa_gradients_and_finite_losses():
    torch.manual_seed(37901)
    module = MultiScaleJEPA(37, predictor_dim=64, horizons=(8, 16, 32, 64))
    context = torch.randn(2, 128, 37, requires_grad=True)
    future = torch.randn(2, 64, 37, requires_grad=True)
    loss, metrics = module(context, future)
    assert torch.isfinite(loss)
    assert metrics["tasks"] == 7  # two offsets for 8/16/32, one for 64
    loss.backward()
    assert context.grad is not None and torch.isfinite(context.grad).all()
    assert future.grad is None, "JEPA target branch must be stop-gradient"
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in module.trainable_parameters())
    assert all(p.grad is None for p in module.target_projector.parameters())


def test_ema_encoder_and_projector_are_frozen_and_move_toward_online():
    online = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    target, jepa = build_jepa(online, 4, 32, (4, 8))
    assert not any(p.requires_grad for p in target.parameters())
    assert not any(p.requires_grad for p in jepa.target_projector.parameters())
    with torch.no_grad():
        for p in online.parameters():
            p.add_(1.0)
    before = next(target.parameters()).clone()
    ema_update(target, online, 0.5)
    after = next(target.parameters())
    assert torch.allclose(after, before + 0.5, atol=1e-6)
    ema_update(jepa.target_projector, jepa.online_projector, 0.5)
    assert not any(p.requires_grad for p in jepa.target_projector.parameters())


def test_rejects_future_shorter_than_longest_horizon():
    module = MultiScaleJEPA(12, predictor_dim=32, horizons=(8, 16))
    try:
        module(torch.randn(1, 32, 12), torch.randn(1, 8, 12))
    except ValueError as exc:
        assert "shorter" in str(exc)
    else:
        raise AssertionError("short target region was accepted")



def test_predictor_is_bottlenecked_and_context_masking_is_configurable():
    torch.manual_seed(41)
    module = MultiScaleJEPA(
        48, predictor_dim=64, horizons=(8, 16, 32), context_mask_prob=0.25
    )
    # The predictor receives one D-wide conditioned vector, not a 3D-wide
    # concatenation, and its hidden layer is deliberately low rank.
    linear = [m for m in module.predictor.modules() if isinstance(m, torch.nn.Linear)]
    assert len(linear) == 2
    assert linear[0].in_features == 64
    assert linear[0].out_features == 16
    assert linear[1].in_features == 16
    assert sum(p.numel() for p in module.predictor.parameters()) < 3 * 64 * 64

    context = torch.randn(2, 64, 48, requires_grad=True)
    future = torch.randn(2, 32, 48)
    loss, _ = module(context, future)
    loss.backward()
    assert context.grad is not None
    assert context.grad.abs().sum() > 0
    assert module.context_mask_prob == 0.25



def test_trunk_gradient_survives_when_predictor_is_frozen():
    torch.manual_seed(117)
    module = MultiScaleJEPA(24, predictor_dim=32, horizons=(8, 16, 32),
                            context_mask_prob=0.0)
    for parameter in module.predictor.parameters():
        parameter.requires_grad_(False)
    context = torch.randn(3, 48, 24, requires_grad=True)
    future = torch.randn(3, 32, 24)
    loss, metrics = module(context, future)
    loss.backward()
    assert context.grad is not None
    assert torch.isfinite(context.grad).all()
    assert context.grad.norm() > 0
    assert metrics["contrastive"].isfinite()
    assert metrics["contrastive"] > 0
    assert all(p.grad is None for p in module.predictor.parameters())


def test_cross_batch_objective_requires_sequence_identity():
    torch.manual_seed(9)
    target = torch.nn.functional.normalize(torch.randn(4, 3, 32), dim=-1)
    matched = target.clone()
    mismatched = target.roll(1, dims=0)
    matched_loss = _cross_batch_loss(matched, target, 0.07)
    mismatched_loss = _cross_batch_loss(mismatched, target, 0.07)
    assert matched_loss < mismatched_loss
    single = _cross_batch_loss(target[:1], target[:1], 0.07)
    assert single.item() == 0.0
