import torch
import torch.nn.functional as F

from binarylm.sscf_metric_memory import MetricEncoder, inbatch_knn_loss, project_hidden


def test_metric_encoder_shape_norm_and_params():
    enc = MetricEncoder(in_dim=608, hidden=64, out_dim=16)
    x = torch.randn(7, 608)
    z = enc(x)
    assert z.shape == (7, 16)
    assert torch.allclose(z.norm(dim=-1), torch.ones(7), atol=1e-5)
    assert enc.param_count() == 608 * 64 + 64 + 64 * 16 + 16


def test_inbatch_knn_loss_self_exclusion_and_grad():
    torch.manual_seed(0)
    x = torch.randn(16, 32, requires_grad=True)
    y = torch.tensor([0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
    loss = inbatch_knn_loss(x, y, temperature=0.1)
    assert torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0.0
    # Unique labels have no other in-batch positive and zero gradient.
    x2 = torch.randn(4, 8, requires_grad=True)
    l2 = inbatch_knn_loss(x2, torch.tensor([1, 2, 3, 4]))
    assert float(l2) == 0.0
    l2.backward()
    assert x2.grad is None or float(x2.grad.abs().sum()) == 0.0


def test_project_hidden_identity_normalization_and_chunking():
    enc = MetricEncoder(in_dim=608, hidden=32, out_dim=16)
    enc.eval()
    h = torch.randn(13, 608)
    z1 = project_hidden(enc, h, chunk=5)
    z2 = enc(h)
    assert z1.shape == (13, 16)
    assert torch.allclose(z1, z2, atol=1e-5)
    assert torch.allclose(z1.norm(dim=-1), torch.ones(13), atol=1e-5)
