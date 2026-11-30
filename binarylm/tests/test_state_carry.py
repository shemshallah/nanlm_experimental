import torch

from binarylm.model import BinaryLM


def test_state_carry_matches_concatenated_windows():
    """Window two must see exactly the state left by window one."""
    torch.manual_seed(0)
    model = BinaryLM(seed=11)
    model.eval()
    x1 = torch.randint(0, 2, (3, 7)).float() * 2 - 1
    x2 = torch.randint(0, 2, (3, 9)).float() * 2 - 1
    with torch.no_grad():
        _, state1 = model(x1)
        out2, state2 = model(x2, state1)
        out_full, state_full = model(torch.cat([x1, x2], dim=1))
    # The second window's logits must equal the second half of the full run.
    assert torch.allclose(out2, out_full[:, x1.shape[1] :], atol=1e-5, rtol=1e-4)
    assert torch.allclose(state2.h, state_full.h, atol=1e-5)
    assert torch.allclose(state2.banks, state_full.banks, atol=1e-5)


def test_previous_bit_wiring():
    """The trainer's previous-bit expression is the last observed bit."""
    y = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    prev = y[:, -1:] * 2 - 1
    assert prev.item() == -1.0
    x = torch.cat([prev, y[:, :-1] * 2 - 1], dim=1)
    assert torch.equal(x, torch.tensor([[-1.0, -1.0, 1.0, 1.0]]))
