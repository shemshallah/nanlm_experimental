"""Contract tests for the byte-derived autoregressive bit expert."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sscf_bitfirst_expert import (
    BitFirstPredictiveExpert, byte_logits_to_conditional_bits,
    combine_prior_and_innovation,
)


class BitFirstExpertTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = BitFirstPredictiveExpert().eval()

    def test_output_is_eight_conditional_bit_logits(self):
        x = torch.randn(2, 37, 608)
        target = torch.randint(0, 256, (2, 37))
        prior = torch.randn(2, 37, 8)
        y = self.model(x, target, prior)
        self.assertEqual(tuple(y.shape), (2, 37, 8))
        self.assertTrue(torch.isfinite(y).all().item())

    def test_trust_diagnostics_are_bit_resolved_and_match_output(self):
        x = torch.randn(2, 13, 608)
        target = torch.randint(0, 256, (2, 13))
        prior = torch.randn(2, 13, 8)
        with torch.no_grad():
            output, diagnostics = self.model(
                x, target, prior, return_diagnostics=True
            )
        self.assertEqual(tuple(diagnostics["trust"].shape), (2, 13, 8))
        self.assertEqual(tuple(diagnostics["innovation"].shape), (2, 13, 8))
        self.assertEqual(tuple(diagnostics["gated_innovation"].shape), (2, 13, 8))
        self.assertTrue(((diagnostics["trust"] >= 0) &
                         (diagnostics["trust"] <= 1)).all().item())
        self.assertTrue(torch.allclose(
            output, diagnostics["gated_innovation"], atol=1e-6, rtol=1e-6
        ))

    def test_future_context_cannot_change_past_bit_logits(self):
        x = torch.randn(2, 48, 608)
        target = torch.randint(0, 256, (2, 48))
        altered = x.clone()
        cut = 23
        altered[:, cut:, :] += torch.randn_like(altered[:, cut:, :]) * 4.0
        with torch.no_grad():
            prior = torch.randn(2, 48, 8)
            a = self.model(x, target, prior)
            b = self.model(altered, target, prior)
        self.assertTrue(torch.equal(a[:, :cut, :], b[:, :cut, :]))

    def test_future_bits_within_byte_cannot_change_earlier_bit_logits(self):
        x = torch.randn(2, 11, 608)
        target = torch.randint(0, 256, (2, 11))
        prior = torch.randn(2, 11, 8)
        changed = target.clone()
        bit_position = 3
        changed ^= (1 << (7 - bit_position))
        with torch.no_grad():
            a = self.model(x, target, prior)
            b = self.model(x, changed, prior)
        self.assertTrue(torch.equal(a[..., :bit_position + 1],
                                    b[..., :bit_position + 1]))

    def test_residual_is_conditioned_on_incumbent_prior(self):
        x = torch.randn(2, 19, 608)
        target = torch.randint(0, 256, (2, 19))
        prior_a = torch.zeros(2, 19, 8)
        prior_b = torch.ones(2, 19, 8) * 3.0
        with torch.no_grad():
            a = self.model(x, target, prior_a)
            b = self.model(x, target, prior_b)
        self.assertFalse(torch.allclose(a, b))

    def test_corrupted_prior_is_the_prediction_anchor(self):
        clean = torch.zeros(2, 3, 8)
        corrupted = torch.full((2, 3, 8), 2.0)
        innovation = torch.full((2, 3, 8), -0.25)
        composed = combine_prior_and_innovation(corrupted, innovation)
        self.assertTrue(torch.equal(composed, torch.full_like(clean, 1.75)))
        self.assertFalse(torch.equal(composed, combine_prior_and_innovation(clean, innovation)))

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

    def test_byte_logits_generator_conditions_on_sampled_prefix(self):
        tiny = BitFirstPredictiveExpert(input_dim=8, width=8, temporal_hidden=8, bit_hidden=8).eval()
        with torch.no_grad():
            tiny.bit_head.weight.zero_()
            tiny.bit_head.bias.zero_()
            hidden = torch.zeros(32, 1, 8)
            context, _ = tiny.encode_context(hidden)
            context = context[:, -1, :]
            logits = torch.randn(32, 256)
            generator = torch.Generator().manual_seed(5)
            byte, emitted = tiny.generate_byte_from_byte_logits(
                context, logits, temperature=1.0, generator=generator
            )
            probs = torch.softmax(logits.float(), dim=-1)
            for i in range(32):
                prefix = 0
                value = int(byte[i])
                for k in range(8):
                    width = 1 << (8 - k)
                    half = width >> 1
                    lo = prefix * width
                    p0 = probs[i, lo:lo + half].sum()
                    p1_mass = probs[i, lo + half:lo + width].sum()
                    p1 = ((p1_mass + 1e-9) / (p0 + p1_mass + 2e-9)).clamp(1e-7, 1.0 - 1e-7)
                    expected = (torch.log(p1) - torch.log1p(-p1)).clamp(-8.0, 8.0)
                    self.assertTrue(torch.allclose(emitted[i, k], expected, atol=1e-5))
                    prefix = (prefix << 1) | ((value >> (7 - k)) & 1)
        self.assertEqual(tuple(byte.shape), (32,))
        self.assertEqual(tuple(emitted.shape), (32, 8))

    def test_all_parameters_receive_finite_gradients(self):
        self.model.train()
        x = torch.randn(2, 16, 608)
        target = torch.randint(0, 256, (2, 16))
        prior = torch.randn(2, 16, 8)
        loss = self.model(x, target, prior).square().mean()
        loss.backward()
        missing = [n for n, p in self.model.named_parameters() if p.grad is None]
        bad = [n for n, p in self.model.named_parameters()
               if p.grad is not None and not torch.isfinite(p.grad).all().item()]
        self.assertEqual(missing, [])
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
