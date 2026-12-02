"""Bit-focal token language model.

The raw bit stream stays primary: a bank/GRU encoder consumes the bits of every
byte and exposes a state at each byte boundary.  A causal token Transformer then
reads the byte sequence and, at every layer, cross-attends to the sequence of
bit states.  Per-layer gates and noise rates let early layers use the raw/noisy
bit state while later layers rely more on the clean token context.

This is the byte-token version; a BPE vocabulary can replace the 256-way byte
embedding without changing the interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from binarylm.model import BinaryLM


@dataclass
class BitFocalConfig:
    vocab: int = 256
    dim: int = 384
    layers: int = 6
    heads: int = 6
    ff: int = 1536
    context: int = 1024
    bit_dim: int = 320
    bit_dropout: tuple[float, ...] = (0.20, 0.15, 0.10, 0.07, 0.04, 0.02)
    gate_init: tuple[float, ...] = (1.5, 1.2, 0.9, 0.6, 0.3, 0.0)
    use_bit_cross: bool = True
    states_per_token: int = 4
    use_byte_from_bit: bool = True
    learned_gate: bool = False
    hard_gate: bool = False


def _causal_mask(n: int, device: torch.device) -> Tensor:
    return torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)


class BitEncoder(nn.Module):
    """Existing bank/GRU binary model, exposing states at byte boundaries."""

    def __init__(self, model: BinaryLM, freeze: bool = True):
        super().__init__()
        self.model = model
        self.hidden = model.hidden
        self.state_dim = model.hidden + model.n_banks * model.bank_dim
        if freeze:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def forward(self, byte_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """byte_ids: (B, T) long. Returns bit logits, byte states, bit targets."""
        shifts = torch.arange(7, -1, -1, device=byte_ids.device)
        bits = ((byte_ids.unsqueeze(-1) >> shifts) & 1).float()
        b, t, _ = bits.shape
        flat = bits.reshape(b, t * 8)
        x = torch.cat(
            [torch.zeros(b, 1, device=flat.device), flat * 2 - 1], dim=1
        )
        captured = {}

        def hook(_m, _i, out):
            captured["z"] = out[0]

        handle = self.model.gru.register_forward_hook(hook)
        logits, _, banks = self.model(x, return_banks=True)
        handle.remove()
        z = captured["z"]
        bank = banks.permute(1, 2, 0, 3).reshape(b, x.shape[1], -1)
        feat = torch.cat([z, bank], dim=-1)
        # State after each byte: positions 8, 16, ..., 8T.
        states = feat[:, 8::8, :]
        return logits[:, : t * 8], states, flat


class BitCrossBlock(nn.Module):
    def __init__(self, cfg: BitFocalConfig, layer: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.dim)
        self.self_attn = nn.MultiheadAttention(
            cfg.dim, cfg.heads, batch_first=True
        )
        self.ln2 = nn.LayerNorm(cfg.dim)
        self.use_bit_cross = cfg.use_bit_cross
        self.cross_attn = (
            nn.MultiheadAttention(cfg.dim, cfg.heads, batch_first=True)
            if cfg.use_bit_cross
            else None
        )
        self.ln3 = nn.LayerNorm(cfg.dim)
        self.ff = nn.Sequential(
            nn.Linear(cfg.dim, cfg.ff),
            nn.GELU(),
            nn.Linear(cfg.ff, cfg.dim),
        )
        self.gate = nn.Parameter(torch.tensor(float(cfg.gate_init[layer])))
        self.bit_dropout = float(cfg.bit_dropout[layer])

    def forward(
        self,
        x: Tensor,
        bit_kv: Tensor,
        self_mask: Tensor,
        cross_mask: Tensor,
        gate: Tensor | float = 1.0,
    ) -> Tensor:
        h = self.ln1(x)
        a, _ = self.self_attn(h, h, h, attn_mask=self_mask, need_weights=False)
        x = x + a
        if self.cross_attn is not None and not (
            isinstance(gate, float) and gate == 0.0
        ):
            h = self.ln2(x)
            b, _ = self.cross_attn(
                h, bit_kv, bit_kv, attn_mask=cross_mask, need_weights=False
            )
            if self.training and self.bit_dropout > 0:
                b = F.dropout(b, p=self.bit_dropout)
            x = x + torch.sigmoid(self.gate) * gate * b
        x = x + self.ff(self.ln3(x))
        return x


class BitFocalLM(nn.Module):
    def __init__(
        self,
        cfg: BitFocalConfig,
        bit_model: BinaryLM,
        freeze_bit_encoder: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.bit_encoder = BitEncoder(bit_model, freeze=freeze_bit_encoder)
        self.emb = nn.Embedding(cfg.vocab, cfg.dim)
        self.pos = nn.Embedding(cfg.context, cfg.dim)
        self.bit_proj = (
            nn.Linear(self.bit_encoder.state_dim, cfg.dim)
            if cfg.use_bit_cross
            else None
        )
        self.noise_gate = (
            nn.Sequential(
                nn.Linear(self.bit_encoder.state_dim, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            if cfg.learned_gate
            else None
        )
        self.blocks = nn.ModuleList(
            [BitCrossBlock(cfg, i) for i in range(cfg.layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.head.weight = self.emb.weight
        self.byte_from_bit = (
            nn.Linear(self.bit_encoder.state_dim, cfg.vocab)
            if cfg.use_byte_from_bit
            else None
        )
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        if self.bit_proj is not None:
            nn.init.normal_(self.bit_proj.weight, std=0.02)
            nn.init.zeros_(self.bit_proj.bias)
        nn.init.normal_(self.head.weight, std=0.02)

    def _gather_states(
        self, states: Tensor, spans: Tensor, k: int
    ) -> Tensor:
        """states: (B, L, S); spans: (B, T, 2) byte offsets; returns (B, T*k, S)."""
        b, length, dim = states.shape
        t = spans.shape[1]
        starts = spans[..., 0].clamp(0, length - 1)
        ends = spans[..., 1].clamp(1, length)
        width = (ends - starts).clamp(min=1)
        offsets = torch.arange(k, device=states.device, dtype=width.dtype)
        pos = starts[..., None] + (width[..., None] * offsets / k).long()
        pos = pos.clamp(max=length - 1).reshape(b, t * k)
        out = states.gather(
            1, pos[..., None].expand(-1, -1, dim)
        )
        return out

    def forward(
        self,
        ids: Tensor,
        byte_ids: Tensor | None = None,
        spans: Tensor | None = None,
        gate_target: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if byte_ids is None:
            byte_ids = ids
        b, t = ids.shape
        if t > self.cfg.context:
            raise ValueError(f"sequence {t} exceeds context {self.cfg.context}")
        bit_logits, byte_states, bit_targets = self.bit_encoder(byte_ids)
        x = self.emb(ids) + self.pos(
            torch.arange(t, device=ids.device)
        ).unsqueeze(0)
        k = self.cfg.states_per_token if spans is not None else 1
        if spans is not None and k > 1:
            bit_states = self._gather_states(byte_states, spans, k)
            key = torch.arange(t * k, device=ids.device)
            end = torch.arange(t, device=ids.device) * k + (k - 1)
            cross_mask = key.unsqueeze(0) > end.unsqueeze(1)
            pooled = bit_states.reshape(b, t, k, -1).mean(2)
        else:
            bit_states = byte_states[:, :t, :]
            cross_mask = _causal_mask(t, ids.device)
            pooled = bit_states
        bit_kv = self.bit_proj(bit_states) if self.bit_proj is not None else None
        if self.noise_gate is not None:
            gate = torch.sigmoid(self.noise_gate(pooled.mean(1)))
        else:
            gate = 1.0
        gate_loss = None
        if gate_target is not None and self.noise_gate is not None:
            gate_loss = F.binary_cross_entropy(
                gate.squeeze(-1), gate_target.float()
            )
        if (
            not self.training
            and self.cfg.hard_gate
            and isinstance(gate, Tensor)
            and float(gate.mean().detach()) < 0.5
        ):
            gate_b = 0.0
        else:
            gate_b = gate.unsqueeze(-1) if isinstance(gate, Tensor) else gate
        self_mask = _causal_mask(t, ids.device)
        for block in self.blocks:
            x = block(x, bit_kv, self_mask, cross_mask, gate_b)
        logits = self.head(self.ln_f(x))
        return {
            "logits": logits,
            "bit_logits": bit_logits,
            "bit_targets": bit_targets,
            "bit_states": bit_states,
            "byte_from_bit": (
                self.byte_from_bit(pooled)
                if self.byte_from_bit is not None
                else None
            ),
            "gate": gate if isinstance(gate, Tensor) else None,
            "gate_loss": gate_loss,
        }
