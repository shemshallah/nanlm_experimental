"""OctoField SSCF-100M candidate: frozen lexical context embeddings + nine
warm-started dense recurrent field experts.

The canonical 50M ``HashContextStream50M_v3`` trunk mixes two very different
parameter classes: 44.57M parameters in ten shared context-hash embedding
tables + byte embedding, and 5.46M parameters in the dense recurrent delta-rule
core (3-layer GRU + 64x64 fast-weight memory + 256-way byte head).

The 100M hybrid adapter tried earlier added a random 49.25M MoE residual and
trained it from zero; each expert saw very little data and its zero-initialized
head starved the deep gradients.  OctoField instead reallocates the ~49.1M new
dense parameters to **nine complete dense field cores** (3-layer GRU +
delta-rule memory + head) that:

  * share the frozen pretrained lexical hash embeddings of the canonical base;
  * are each initialized from the pretrained canonical dense core, so every
    expert starts at the canonical predictor and receives full dense gradients
    from the first step;
  * can be trained on disjoint causal streams (sequence/expert partition) so
    the nine fields specialize/diverge instead of collapsing to one solution.

Parameter budget (canonical unified stack):
  frozen canonical 50M base                         50,032,258
  + 9 new dense field cores (9 x 5,459,074)         49,131,666
  + canonical wiki experts + m3 warm weights           640,822
  = 99,804,746 total unified parameters (~100M).

This module only defines the architecture and frozen-embedding helpers.  The
canonical base and unified checkpoint on master remain immutable.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from binarylm.sscf_unified import HashContextStream50M_v3, delta_rule_chunked
except ImportError:  # pragma: no cover - direct script import path
    from sscf_unified import HashContextStream50M_v3, delta_rule_chunked

HIDDEN = 544
LAYERS = 3
MEM_DIM = 64
IN_DIM = 374
HF_DIM = HIDDEN + MEM_DIM
EMBEDDING_KEYS = tuple(f"tables.{i}.weight" for i in range(10)) + ("byte_emb.weight",)


class DenseFieldExpert(nn.Module):
    """Canonical dense recurrent core operating on precomputed lexical embeddings.

    The module mirrors the dense submodules of ``HashContextStream50M_v3`` so
    its state dict can be warm-started exactly from the canonical base.
    """

    def __init__(self, chunk: int = 64):
        super().__init__()
        self.chunk = int(chunk)
        self.gru = nn.GRU(IN_DIM, HIDDEN, num_layers=LAYERS, batch_first=True)
        self.head = nn.Linear(HIDDEN, 256)
        self.q_proj = nn.Linear(HIDDEN, MEM_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, MEM_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, MEM_DIM, bias=False)
        self.mem_out = nn.Linear(HF_DIM, 256)
        self.mem_decay = nn.Parameter(torch.zeros(()))
        self.mem_beta = nn.Parameter(torch.tensor(-1.0))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, inp: torch.Tensor, state=None, chunk: Optional[int] = None):
        """Run one dense field over frozen lexical embeddings ``inp``.

        inp: [B, L, 374] float tensor (output of frozen base embedding tables).
        state: optional (gru_hidden, delta_memory_S) for streaming chunks.
        Returns (byte_logits [B,L,256], hf [B,L,608], new_state).
        """
        hidden, mems = (None, None) if state is None else state
        out, hidden = self.gru(inp, hidden)
        q = F.normalize(self.q_proj(out), dim=-1)
        k = F.normalize(self.k_proj(out), dim=-1)
        v = self.v_proj(out)
        decay = 0.90 + 0.098 * torch.sigmoid(self.mem_decay)
        beta = torch.sigmoid(self.mem_beta)
        reads, S = delta_rule_chunked(
            q, k, v, decay, beta, mems, chunk=self.chunk if chunk is None else int(chunk)
        )
        hf = torch.cat((out, reads), dim=-1)
        logits = self.head(out) + self.mem_out(hf)
        return logits, hf, (hidden, S)


def extract_frozen_embeddings(base: HashContextStream50M_v3, x_prev: torch.Tensor) -> torch.Tensor:
    """Compute the canonical lexical embedding input ``inp`` causally.

    Runs under ``no_grad`` because the shared embedding tables are frozen.
    Returns [B, L, 374].
    """
    with torch.no_grad():
        ids = base.context_ids(x_prev)
        embs = [tab(idx) for tab, idx in zip(base.tables, ids)]
        embs.append(base.byte_emb(x_prev))
        return torch.cat(embs, dim=-1)


def load_expert_from_base(expert: DenseFieldExpert, base_state: dict) -> None:
    """Copy the canonical dense core parameters into one field expert."""
    own = expert.state_dict()
    src = {}
    for key in own:
        if key not in base_state:
            raise KeyError(f"base checkpoint lacks dense-core key {key!r}")
        if tuple(own[key].shape) != tuple(base_state[key].shape):
            raise ValueError(f"shape mismatch for {key}: {tuple(own[key].shape)} vs {tuple(base_state[key].shape)}")
        src[key] = base_state[key].detach().clone()
    expert.load_state_dict(src, strict=True)


def build_warm_experts(
    base: HashContextStream50M_v3,
    experts: int = 9,
    init_noise: float = 0.0,
    seed: int = 101,
    chunk: int = 64,
) -> nn.ModuleList:
    """Create ``experts`` dense field cores warm-started from ``base``.

    A tiny optional Gaussian perturbation can be applied to break exact
    symmetry when experts are trained on identical batches.
    """
    if experts < 1:
        raise ValueError("experts must be >= 1")
    base_state = base.state_dict()
    out = nn.ModuleList()
    for i in range(experts):
        exp = DenseFieldExpert(chunk=chunk)
        load_expert_from_base(exp, base_state)
        if init_noise > 0.0:
            gen = torch.Generator().manual_seed(int(seed) + 1009 * i)
            with torch.no_grad():
                for name, p in exp.named_parameters():
                    if p.ndim >= 2:
                        p.add_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * float(init_noise))
        out.append(exp)
    return out


def expert_total_param_count(experts: nn.ModuleList) -> int:
    return int(sum(sum(p.numel() for p in e.parameters()) for e in experts))


def frozen_wiki_logits(hf: torch.Tensor, wiki_shared: nn.Module, wiki_delta: nn.Module) -> torch.Tensor:
    """Apply the canonical frozen wiki experts to a field expert's hf state."""
    return wiki_shared(hf) + wiki_delta(hf)
