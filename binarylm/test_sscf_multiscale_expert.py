"""Synthetic contract tests for the causal multi-scale expert."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sscf_multiscale_expert import MultiScalePredictiveExpert


class MultiScaleExpertTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = MultiScalePredictiveExpert().eval()

    def test_output_shape_and_finite(self):
        x = torch.randn(2, 37, 608)
        y = self.model(x)
        self.assertEqual(tuple(y.shape), (2, 37, 256))
        self.assertTrue(torch.isfinite(y).all().item())

    def test_future_hidden_cannot_change_past_logits(self):
        x = torch.randn(2, 48, 608)
        altered = x.clone()
        cut = 23
        altered[:, cut:, :] += torch.randn_like(altered[:, cut:, :]) * 4.0
        with torch.no_grad():
            a = self.model(x)
            b = self.model(altered)
        self.assertTrue(torch.equal(a[:, :cut, :], b[:, :cut, :]))

    def test_all_parameters_receive_finite_gradients(self):
        self.model.train()
        x = torch.randn(2, 32, 608)
        loss = self.model(x).square().mean()
        loss.backward()
        missing = [n for n, p in self.model.named_parameters() if p.grad is None]
        bad = [n for n, p in self.model.named_parameters()
               if p.grad is not None and not torch.isfinite(p.grad).all().item()]
        self.assertEqual(missing, [])
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
