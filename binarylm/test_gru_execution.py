from __future__ import annotations
import pytest
import torch
import torch.nn as nn
from binarylm.gru_execution import preprojected_gru

@pytest.mark.parametrize("batch,length,input_size,hidden,layers", [
    (1, 1, 7, 9, 1), (1, 37, 18, 24, 2), (3, 19, 32, 16, 3)])
def test_preprojected_gru_matches_native(batch, length, input_size, hidden, layers):
    torch.manual_seed(20261219 + batch + length)
    gru = nn.GRU(input_size, hidden, num_layers=layers, batch_first=True).eval()
    x = torch.randn(batch, length, input_size)
    h0 = torch.randn(layers, batch, hidden)
    with torch.no_grad():
        expected, expected_h = gru(x, h0)
        actual, actual_h = preprojected_gru(gru, x, h0)
    assert actual.shape == expected.shape
    assert actual_h.shape == expected_h.shape
    assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-5)
    assert torch.allclose(actual_h, expected_h, atol=2e-5, rtol=2e-5)

def test_zero_length_sequence():
    gru = nn.GRU(5, 8, num_layers=2, batch_first=True).eval()
    x = torch.empty(2, 0, 5)
    h0 = torch.randn(2, 2, 8)
    with torch.no_grad():
        actual, state = preprojected_gru(gru, x, h0)
    assert actual.shape == (2, 0, 8)
    assert torch.equal(state, h0)

def test_rejects_bidirectional_and_invalid_layout():
    x = torch.randn(1, 4, 5)
    with pytest.raises(ValueError):
        preprojected_gru(nn.GRU(5, 8, batch_first=True, bidirectional=True), x)
    with pytest.raises(ValueError):
        preprojected_gru(nn.GRU(5, 8, batch_first=False), x)
