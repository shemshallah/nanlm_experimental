import numpy as np
import torch

from binarylm.model import BinaryLM, State


def _reference_forward(model: BinaryLM, x: torch.Tensor, state: State | None = None):
    """Small, literal implementation of the model equations."""
    b, t = x.shape
    if state is None:
        state = model.init_state(b, x.device, x.dtype)
    z, h = model.gru(x.unsqueeze(-1), state.h)
    outs = []
    final = []
    inp = z
    for i, bank in enumerate(model.banks):
        w = torch.tanh(bank.write(inp))
        a = bank.lo + bank.span * torch.sigmoid(bank.gate(inp))
        s = state.banks[i]
        seq = []
        for k in range(t):
            s = (1 - a[:, k]) * s + a[:, k] * w[:, k]
            seq.append(s)
        out = torch.stack(seq, dim=1)
        outs.append(out)
        final.append(s)
        inp = out
    logits = model.readout(torch.cat([z] + outs, dim=-1)).squeeze(-1)
    return logits, State(h, torch.stack(final, dim=0))


def test_parallel_model_matches_reference():
    torch.manual_seed(0)
    model = BinaryLM(seed=7)
    model.eval()
    x = torch.randint(0, 2, (2, 11)).float() * 2 - 1
    with torch.no_grad():
        out, state = model(x)
        ref, ref_state = _reference_forward(model, x)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(state.h, ref_state.h, atol=1e-6)
    assert torch.allclose(state.banks, ref_state.banks, atol=1e-6)


def test_state_logits_matches_first_step():
    torch.manual_seed(1)
    model = BinaryLM(seed=3)
    model.eval()
    x = torch.randint(0, 2, (2, 7)).float() * 2 - 1
    with torch.no_grad():
        _, state = model(x[:, :6])
        first = model.state_logits(state)
        expected = model.readout(
            torch.cat([state.h[0]] + [state.banks[i] for i in range(model.n_banks)], dim=-1)
        ).squeeze(-1)
    assert torch.allclose(first, expected, atol=1e-6)


def test_legacy_mapping_shapes():
    model = BinaryLM()
    sd = {}
    sd["rnn.weight_ih_l0"] = torch.randn(144, 1)
    sd["rnn.weight_hh_l0"] = torch.randn(144, 48)
    sd["rnn.bias_ih_l0"] = torch.randn(144)
    sd["rnn.bias_hh_l0"] = torch.randn(144)
    sd["readout.weight"] = torch.randn(1, 48)
    sd["readout.bias"] = torch.randn(1)
    sd["memory_read.weight"] = torch.randn(1, 16)
    sd["abstract_read.weight"] = torch.randn(1, 32)
    sd["new_read.weight"] = torch.randn(1, 32)
    for prefix, i in [("", 0), ("writes.0.", 1), ("writes.1.", 2),
                      ("new_writes.0.", 3), ("new_writes.1.", 4)]:
        sd[f"{prefix}weight"] = torch.randn(16, 48 if i == 0 else 16)
        sd[f"{prefix}bias"] = torch.randn(16)
    for prefix, i in [("gate.", 0), ("gates.0.", 1), ("gates.1.", 2),
                      ("new_gates.0.", 3), ("new_gates.1.", 4)]:
        sd[f"{prefix}weight"] = torch.randn(16, 48 if i == 0 else 16)
        sd[f"{prefix}bias"] = torch.randn(16)
    model.load_legacy_state_dict(sd)
    assert torch.equal(model.readout.weight[:, :48], sd["readout.weight"])
    assert torch.equal(model.readout.weight[:, 48:64], sd["memory_read.weight"])
    assert torch.equal(model.banks[0].write.weight, sd["weight"])
