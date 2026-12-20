"""SSCF Lexical-Delta Lattice: a causal byte-word research architecture.

This is an isolated, disposable candidate trunk.  It does not import, edit, or
replace the canonical ``sscf_unified.py``/``sscf_unified.pt`` artifacts and it
makes no BPB claim.  The design targets the two weaknesses left by the frozen
50M SSCF stack when extrapolating toward sub-1.0 WikiText-clean BPB:

* the frozen trunk hashes only short byte contexts and a small 64x64 delta
  memory, so lexical identity and longer-range dependencies must be learned
  indirectly inside a fixed 544-wide GRU;
* existing post-hoc sidecars change only the final scalar mixture and cannot
  add representational capacity.

The candidate adds three strictly causal components on the raw byte stream:

1. a streaming lexical state machine that tracks the current word-prefix hash,
   the previous completed word hash, and the current token length;
2. a gated multi-scale causal depthwise convolution stem;
3. multi-head chunked gated delta-rule associative memory with carried state.

Every logit at position ``t`` depends only on bytes ``<= t`` and predicts byte
``t + 1``.  ``forward`` also supports exact chunk-by-chunk state carry so a
full 2KB evaluation segment can be streamed without resetting memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from binarylm.sscf_unified import delta_rule_chunked

_HASH_MUL = 257


@dataclass(frozen=True)
class LatticeConfig:
    """Architecture hyperparameters for :class:`LexicalDeltaLattice`."""

    hidden: int = 1024
    layers: int = 8
    heads: int = 16
    head_dim: int = 64
    lex_dim: int = 112
    lex_table_size: int = 262144
    max_word_len: int = 32
    kernel: int = 5
    dilations: Tuple[int, ...] = (1, 2, 4, 8)
    chunk: int = 64

    def validate(self) -> None:
        if self.hidden < 1 or self.layers < 1 or self.heads < 1 or self.head_dim < 1:
            raise ValueError("hidden, layers, heads and head_dim must be positive")
        if self.lex_dim < 1 or self.max_word_len < 1:
            raise ValueError("lex_dim and max_word_len must be positive")
        if self.lex_table_size < 2 or (self.lex_table_size & (self.lex_table_size - 1)):
            raise ValueError("lex_table_size must be a power of two >= 2")
        if self.kernel < 1 or not self.dilations or any(d < 1 for d in self.dilations):
            raise ValueError("kernel and dilations must be positive")
        if self.chunk < 1:
            raise ValueError("chunk must be positive")


def lexical_stream_ids(
    x: torch.Tensor,
    *,
    state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    table_size: int = 65536,
    max_word_len: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Deterministic causal word-prefix state features.

    ``x`` is a ``[B, T]`` integer tensor of observed bytes.  For each position
    ``t`` the returned tensors describe the lexical state *after* consuming
    ``x[:, t]``; therefore a model using them at position ``t`` to predict
    ``x[:, t + 1]`` is strictly causal.  Delimiters end a token and move its
    hash into ``prev_ids``.  All three returned ID tensors are valid indices
    into an embedding table of size ``table_size``.
    """
    if x.ndim != 2:
        raise ValueError("x must have shape [B, T]")
    if table_size < 2 or (table_size & (table_size - 1)):
        raise ValueError("table_size must be a power of two >= 2")
    B, T = x.shape
    device = x.device
    if state is None:
        curr = torch.zeros(B, dtype=torch.long, device=device)
        prev = torch.zeros(B, dtype=torch.long, device=device)
        length = torch.zeros(B, dtype=torch.long, device=device)
    else:
        curr, prev, length = state
        if curr.numel() != B or prev.numel() != B or length.numel() != B:
            raise ValueError("lexical state batch size mismatch")
        curr = curr.to(device=device, dtype=torch.long)
        prev = prev.to(device=device, dtype=torch.long)
        length = length.to(device=device, dtype=torch.long)

    mask = table_size - 1
    cur_ids = []
    prev_ids = []
    len_ids = []
    for t in range(T):
        v = x[:, t].to(dtype=torch.long)
        is_word = (
            ((v >= 48) & (v <= 57))
            | ((v >= 65) & (v <= 90))
            | ((v >= 97) & (v <= 122))
            | (v >= 128)
        )
        old_curr = curr
        # A delimiter completes the current word only when at least one word
        # byte has been accumulated since the previous delimiter.
        prev = torch.where((~is_word) & (length > 0), old_curr, prev)
        curr = torch.where(
            is_word,
            (old_curr * _HASH_MUL + v + 1) & mask,
            torch.zeros_like(curr),
        )
        length = torch.where(
            is_word,
            torch.clamp(length + 1, max=max_word_len),
            torch.zeros_like(length),
        )
        cur_ids.append(curr)
        prev_ids.append(prev)
        len_ids.append(torch.clamp(length, max=max_word_len))
    if T == 0:
        empty = torch.zeros((B, 0), dtype=torch.long, device=device)
        return empty, empty, empty, (curr, prev, length)
    return (
        torch.stack(cur_ids, dim=1),
        torch.stack(prev_ids, dim=1),
        torch.stack(len_ids, dim=1),
        (curr, prev, length),
    )


class CausalMultiScaleConv(nn.Module):
    """Gated causal depthwise convolution with carried left context."""

    def __init__(self, hidden: int, kernel: int, dilations: Tuple[int, ...]):
        super().__init__()
        self.hidden = hidden
        self.kernel = kernel
        self.dilations = tuple(dilations)
        self.max_ctx = max((kernel - 1) * d for d in self.dilations)
        self.weight = nn.ParameterList(
            [nn.Parameter(torch.randn(hidden, 1, kernel) * 0.02) for _ in self.dilations]
        )
        self.bias = nn.ParameterList(
            [nn.Parameter(torch.zeros(hidden)) for _ in self.dilations]
        )
        self.proj = nn.Linear(hidden, hidden)
        nn.init.normal_(self.proj.weight, 0.0, 0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, history: Optional[torch.Tensor] = None):
        B, T, D = x.shape
        if T == 0:
            return x, history if history is not None else x.new_zeros((B, self.max_ctx, D))
        if history is None:
            history = x.new_zeros((B, self.max_ctx, D))
        elif tuple(history.shape) != (B, self.max_ctx, D):
            raise ValueError("conv history shape mismatch")
        ext = torch.cat((history, x), dim=1)  # [B, max_ctx + T, D]
        xt = ext.transpose(1, 2)
        acc = None
        for weight, bias, dilation in zip(self.weight, self.bias, self.dilations):
            left = (self.kernel - 1) * dilation
            y = F.conv1d(
                F.pad(xt, (left, 0)) if left else xt,
                weight,
                bias,
                dilation=dilation,
                groups=self.hidden,
            )
            y = y[:, :, -T:]
            acc = y if acc is None else acc + y
        out = self.proj(F.silu(acc.transpose(1, 2)))
        new_history = ext[:, -self.max_ctx:, :]
        return out, new_history


class CausalDeltaMemory(nn.Module):
    """Multi-head chunked gated delta-rule associative memory."""

    def __init__(self, hidden: int, heads: int, head_dim: int, chunk: int):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = head_dim
        self.inner = heads * head_dim
        self.chunk = chunk
        self.q_proj = nn.Linear(hidden, self.inner, bias=False)
        self.k_proj = nn.Linear(hidden, self.inner, bias=False)
        self.v_proj = nn.Linear(hidden, self.inner, bias=False)
        self.o_proj = nn.Linear(self.inner, hidden)
        self.decay_logit = nn.Parameter(torch.zeros(()))
        self.beta_logit = nn.Parameter(torch.tensor(-1.0))
        for proj in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(proj.weight, 0.0, 0.02)
        nn.init.normal_(self.o_proj.weight, 0.0, 0.02)
        nn.init.zeros_(self.o_proj.bias)

    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor] = None):
        B, T, _ = x.shape
        if T == 0:
            if state is None:
                state = x.new_zeros((B * self.heads, self.head_dim, self.head_dim))
            return x, state
        H, dh = self.heads, self.head_dim
        q = F.normalize(self.q_proj(x), dim=-1).reshape(B, T, H, dh).permute(0, 2, 1, 3).reshape(B * H, T, dh)
        k = F.normalize(self.k_proj(x), dim=-1).reshape(B, T, H, dh).permute(0, 2, 1, 3).reshape(B * H, T, dh)
        v = self.v_proj(x).reshape(B, T, H, dh).permute(0, 2, 1, 3).reshape(B * H, T, dh)
        decay = 0.75 + 0.249 * torch.sigmoid(self.decay_logit)
        beta = torch.sigmoid(self.beta_logit)
        if state is None:
            state = x.new_zeros((B * H, dh, dh))
        reads, new_state = delta_rule_chunked(
            q, k, v, decay, beta, state.float(), chunk=self.chunk
        )
        reads = reads.reshape(B, H, T, dh).permute(0, 2, 1, 3).reshape(B, T, H * dh)
        return self.o_proj(reads.to(dtype=x.dtype)), new_state


class LatticeBlock(nn.Module):
    def __init__(self, config: LatticeConfig):
        super().__init__()
        self.norm_conv = nn.LayerNorm(config.hidden)
        self.conv = CausalMultiScaleConv(config.hidden, config.kernel, config.dilations)
        self.norm_mem = nn.LayerNorm(config.hidden)
        self.memory = CausalDeltaMemory(
            config.hidden, config.heads, config.head_dim, config.chunk
        )
        self.mem_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        x: torch.Tensor,
        history: Optional[torch.Tensor] = None,
        delta_state: Optional[torch.Tensor] = None,
    ):
        conv_out, new_history = self.conv(self.norm_conv(x), history)
        h = x + conv_out
        mem_out, new_delta = self.memory(self.norm_mem(h), delta_state)
        h = h + self.mem_scale * mem_out
        return h, new_history, new_delta


class LexicalDeltaLattice(nn.Module):
    """Causal byte-level lexical + multi-scale delta memory candidate trunk.

    ``forward(x, state)`` returns logits ``[B, T, 256]`` for the byte following
    each position of ``x`` and the next streaming state.  To score a raw
    segment ``bytes[0..N-1]`` in the canonical protocol, pass
    ``x = segment[:-1]`` and score predictions against ``segment[1:]``; the
    first byte is deliberately unscored, matching the canonical byte-to-bit
    conversion.
    """

    def __init__(self, config: Optional[LatticeConfig] = None):
        super().__init__()
        self.config = config or LatticeConfig()
        self.config.validate()
        c = self.config
        self.byte_emb = nn.Embedding(256, c.hidden)
        self.lex_curr = nn.Embedding(c.lex_table_size, c.lex_dim)
        self.lex_prev = nn.Embedding(c.lex_table_size, c.lex_dim)
        self.lex_len = nn.Embedding(c.max_word_len + 1, c.lex_dim)
        self.lex_proj = nn.Linear(3 * c.lex_dim, c.hidden)
        for emb in (self.byte_emb, self.lex_curr, self.lex_prev, self.lex_len):
            nn.init.normal_(emb.weight, 0.0, 0.02)
        nn.init.normal_(self.lex_proj.weight, 0.0, 0.02)
        nn.init.zeros_(self.lex_proj.bias)
        self.blocks = nn.ModuleList([LatticeBlock(c) for _ in range(c.layers)])
        self.final_norm = nn.LayerNorm(c.hidden)
        self.head = nn.Linear(c.hidden, 256)
        nn.init.normal_(self.head.weight, 0.0, 0.02)
        nn.init.zeros_(self.head.bias)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor, state=None):
        if x.ndim != 2:
            raise ValueError("x must have shape [B, T]")
        c = self.config
        if state is None:
            lex_state = None
            histories = (None,) * len(self.blocks)
            deltas = (None,) * len(self.blocks)
        else:
            if not isinstance(state, (tuple, list)) or len(state) != 3:
                raise ValueError("state must be (lex_state, histories, deltas)")
            lex_state, histories, deltas = state
            if len(histories) != len(self.blocks) or len(deltas) != len(self.blocks):
                raise ValueError("state layer count mismatch")
        curr_id, prev_id, len_id, new_lex = lexical_stream_ids(
            x,
            state=lex_state,
            table_size=c.lex_table_size,
            max_word_len=c.max_word_len,
        )
        lex = torch.cat(
            (self.lex_curr(curr_id), self.lex_prev(prev_id), self.lex_len(len_id)),
            dim=-1,
        )
        h = self.byte_emb(x) + self.lex_proj(lex)
        new_histories = []
        new_deltas = []
        for i, block in enumerate(self.blocks):
            h, hist, delta = block(h, histories[i], deltas[i])
            new_histories.append(hist)
            new_deltas.append(delta)
        logits = self.head(self.final_norm(h))
        return logits, (new_lex, tuple(new_histories), tuple(new_deltas))

    @torch.no_grad()
    def stream_logits(self, chunks):
        """Score concatenated chunks while carrying state exactly."""
        state = None
        outs = []
        for chunk in chunks:
            logits, state = self(chunk, state)
            outs.append(logits)
        return outs, state
