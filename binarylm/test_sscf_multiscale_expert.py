"""Contract tests for the byte-derived autoregressive bit expert."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sscf_bitfirst_expert import (
    BitFirstPredictiveExpert, byte_logits_to_conditional_bits,
)


class BitFirstExpertTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = BitFirstPredictiveExpert().eval()

    def test_output_is_eight_conditional_bit_logits(self):
        x = torch.randn(2, 37, 608)
        target = torch.randint(0, 256, (2, 37))
        y = self.model(x, target)
        self.assertEqual(tuple(y.shape), (2, 37, 8))
        self.assertTrue(torch.isfinite(y).all().item())

    def test_future_context_cannot_change_past_bit_logits(self):
        x = torch.randn(2, 48, 608)
        target = torch.randint(0, 256, (2, 48))
        altered = x.clone()
        cut = 23
        altered[:, cut:, :] += torch.randn_like(altered[:, cut:, :]) * 4.0
        with torch.no_grad():
            a = self.model(x, target)
            b = self.model(altered, target)
        self.assertTrue(torch.equal(a[:, :cut, :], b[:, :cut, :]))

    def test_byte_factorization_matches_joint_log_probability(self):
        logits = torch.randn(2, 9, 256, dtype=torch.float64)
        target = torch.randint(0, 256, (2, 9))
        bit_logits = byte_logits_to_conditional_bits(logits, target)
        bits = ((target.unsqueeze(-1) >> torch.arange(7, -1, -1)) & 1).double()
        bit_logp = -torch.nn.functional.binary_cross_entropy_with_logits(
            bit_logits, bits, reduction="none"
        ).sum(dim=-1)
        byte_logp = torch.log_softmax(logits, dim=-1).gather(
            -1, target.unsqueeze(-1)
        ).squeeze(-1)
        self.assertTrue(torch.allclose(bit_logp, byte_logp, atol=2e-5, rtol=2e-5))


    def test_generator_emits_a_byte_and_eight_conditional_logits(self):
        hidden = torch.randn(2, 12, 608)
        prior = torch.randn(2, 8)
        with torch.no_grad():
            context, _ = self.model.encode_context(hidden)
            byte, logits = self.model.generate_byte_from_context(
                context[:, -1, :], prior, temperature=1.0
            )
        self.assertEqual(tuple(byte.shape), (2,))
        self.assertEqual(tuple(logits.shape), (2, 8))
        self.assertTrue(((byte >= 0) & (byte <= 255)).all().item())
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_all_parameters_receive_finite_gradients(self):
        self.model.train()
        x = torch.randn(2, 16, 608)
        target = torch.randint(0, 256, (2, 16))
        loss = self.model(x, target).square().mean()
        loss.backward()
        missing = [n for n, p in self.model.named_parameters() if p.grad is None]
        bad = [n for n, p in self.model.named_parameters()
               if p.grad is not None and not torch.isfinite(p.grad).all().item()]
        self.assertEqual(missing, [])
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
