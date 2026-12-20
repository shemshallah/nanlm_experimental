"""Experimental exact-semantics GRU execution alternatives.

The reference nn.GRU remains authoritative and is never modified. This candidate
precomputes all input-side gate projections for a complete sequence, then
performs only the recurrent projection inside the timestep loop. It is intended
for measurement, not automatic deployment: it may be slower on some backends.
"""
from __future__ import annotations
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.jit.script
def _preprojected_layer(x: torch.Tensor, h0: torch.Tensor,
                        weight_ih: torch.Tensor, weight_hh: torch.Tensor,
                        bias_ih: torch.Tensor, bias_hh: torch.Tensor
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
    input_gates = F.linear(x, weight_ih, bias_ih)
    outputs = torch.jit.annotate(List[torch.Tensor], [])
    h = h0
    for t in range(x.size(1)):
        hidden_gates = F.linear(h, weight_hh, bias_hh)
        ir, iz, inn = input_gates[:, t, :].chunk(3, dim=1)
        hr, hz, hn = hidden_gates.chunk(3, dim=1)
        reset = torch.sigmoid(ir + hr)
        update = torch.sigmoid(iz + hz)
        candidate = torch.tanh(inn + reset * hn)
        h = (1.0 - update) * candidate + update * h
        outputs.append(h)
    if len(outputs) == 0:
        return x.new_empty((x.size(0), 0, h0.size(1))), h
    return torch.stack(outputs, dim=1), h

def preprojected_gru(gru: nn.GRU, x: torch.Tensor,
                     h0: torch.Tensor | None = None
                     ) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a standard GRU with sequence-wide input projection and scripted recurrence."""
    if not isinstance(gru, nn.GRU):
        raise TypeError("gru must be torch.nn.GRU")
    if not gru.batch_first or gru.bidirectional or gru.proj_size:
        raise ValueError("requires batch_first, unidirectional, unprojected GRU")
    if gru.dropout != 0.0 and gru.training:
        raise ValueError("training-mode dropout is unsupported")
    if x.ndim != 3 or x.size(2) != gru.input_size:
        raise ValueError("x must have shape [batch, sequence, input_size]")
    batch = x.size(0)
    if h0 is None:
        h = x.new_zeros((gru.num_layers, batch, gru.hidden_size))
    else:
        if tuple(h0.shape) != (gru.num_layers, batch, gru.hidden_size):
            raise ValueError("h0 has incompatible shape")
        h = h0
    layer_input = x
    final_states = []
    for layer in range(gru.num_layers):
        suffix = f"_l{layer}"
        layer_output, h_layer = _preprojected_layer(
            layer_input, h[layer],
            getattr(gru, "weight_ih" + suffix),
            getattr(gru, "weight_hh" + suffix),
            getattr(gru, "bias_ih" + suffix),
            getattr(gru, "bias_hh" + suffix))
        layer_input = layer_output
        final_states.append(h_layer)
    return layer_input, torch.stack(final_states, dim=0)
