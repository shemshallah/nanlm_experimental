"""SSCF v7: learning-optimized unified architecture (tokenizer-aware fusion head).

Parameter reallocation relative to the v6 portable unified checkpoint:
  * removed/reallocated the 50M canonical HashContextStream base + 0.67M wiki
    adapters and the 105K v6 self-extension;
  * keeps the two large byte backbones (NoTokenLM ~168.9M + bytelm ~351.3M);
  * reallocates the ~50.78M freed parameter budget to a tokenizer-aware,
    high-capacity causal fusion/router head (~50.75M params):
      - streaming causal subword (BPE-vocab) tokenizer features
      - large token/byte embeddings
      - 10-layer causal context transformer (d=512, ffn=2048)
      - per-bit dynamic expert gate/router with prefix-masked expert logits.

Everything is strictly causal: byte t is predicted from observed bytes < t
(tokenizer state/context), and output bit b of a byte uses expert logits only
for bits <= b of that byte.  The streaming subword tokenizer state is updated
after each observed byte and depends only on prior bytes.
"""
from __future__ import annotations

import base64
import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Streaming causal subword tokenizer
# ---------------------------------------------------------------------------
class StreamingSubwordTokenizer:
    """Deterministic, strictly causal streaming tokenizer over a byte vocab.

    Trie states are updated one observed byte at a time.  A token is emitted
    only once its bytes are fully observed; no future bytes can affect the
    features recorded at an earlier position.  The state at byte i depends
    only on prefix bytes 0..i.
    """

    FORMAT = "sscf-v7-stream-tokenizer-v1"

    def __init__(self, vocab_bytes: Sequence[bytes], partial_buckets: int = 16384,
                 max_pending_len: int = 32):
        self.vocab_bytes = [bytes(t) for t in vocab_bytes]
        self.partial_buckets = int(partial_buckets)
        self.max_pending_len = int(max_pending_len)
        # token id 0 is reserved for "none"; vocab ids are 1..N
        self.n_vocab = len(self.vocab_bytes)
        children: List[Dict[int, int]] = [dict()]
        terminal: List[int] = [-1]
        for tid, tok in enumerate(self.vocab_bytes, start=1):
            if not tok:
                continue
            node = 0
            for b in tok:
                nxt = children[node].get(int(b))
                if nxt is None:
                    nxt = len(children)
                    children.append({})
                    terminal.append(-1)
                    children[node][int(b)] = nxt
                node = nxt
            if terminal[node] == -1:
                terminal[node] = tid
        self.children = children
        self.terminal = terminal
        self.max_token_len = max((len(t) for t in self.vocab_bytes), default=1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": self.FORMAT,
            "partial_buckets": self.partial_buckets,
            "max_pending_len": self.max_pending_len,
            "vocab_b64": [base64.b64encode(t).decode("ascii") for t in self.vocab_bytes],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StreamingSubwordTokenizer":
        if d.get("format") != cls.FORMAT:
            raise ValueError(f"unsupported tokenizer format: {d.get('format')}")
        vocab = [base64.b64decode(s.encode("ascii")) for s in d["vocab_b64"]]
        return cls(vocab, partial_buckets=int(d.get("partial_buckets", 16384)),
                   max_pending_len=int(d.get("max_pending_len", 32)))

    @classmethod
    def from_json(cls, path: str) -> "StreamingSubwordTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_json(self, path: str) -> None:
        Path(path).write_text(json.dumps(self.to_dict()) + "\n")

    # ---- incremental state machine ----
    def new_state(self) -> Dict[str, Any]:
        return {"pending": [], "nodes": [0], "last1": 0, "last2": 0}

    def _emit_longest(self, st: Dict[str, Any]) -> List[int]:
        pending = st["pending"]
        nodes = st["nodes"]
        k = len(pending)
        tid = -1
        while k > 0:
            t = self.terminal[nodes[k]]
            if t != -1:
                tid = t
                break
            k -= 1
        if tid == -1:
            # every single byte is guaranteed in vocab by construction; this
            # is only a defensive fallback
            k = 1
            tid = self.terminal[nodes[1]] if len(nodes) > 1 else 0
        leftover = pending[k:]
        st["last2"] = st["last1"]
        st["last1"] = int(tid)
        st["pending"] = []
        st["nodes"] = [0]
        return leftover

    def _feed_one(self, st: Dict[str, Any], b: int) -> None:
        # iterative to avoid deep recursion; leftover bytes are small (<= max token len)
        work = [int(b)]
        while work:
            x = work.pop(0)
            node = st["nodes"][-1]
            nxt = self.children[node].get(x)
            if nxt is not None:
                st["pending"].append(x)
                st["nodes"].append(nxt)
                if len(st["pending"]) >= self.max_pending_len or not self.children[nxt]:
                    leftover = self._emit_longest(st)
                    if leftover:
                        work = leftover + work
            else:
                leftover = self._emit_longest(st)
                if leftover:
                    work = leftover + work
                # single-byte tokens exist, so re-feeding x will always make progress
                work.insert(0, x)

    def advance_state(self, st: Dict[str, Any], b: int) -> Tuple[int, int, int, int]:
        self._feed_one(st, int(b))
        pending = st["pending"]
        nodes = st["nodes"]
        if pending:
            node_idx = nodes[-1]
            partial_id = 1 + (node_idx % max(1, self.partial_buckets - 1))
        else:
            partial_id = 0
        partial_len = min(len(pending), self.max_pending_len - 1)
        return int(partial_id), int(partial_len), int(st["last1"]), int(st["last2"])

    def encode_features(self, seg: np.ndarray) -> Dict[str, np.ndarray]:
        """Return causal tokenizer features for predicting bytes seg[:,1:].

        seg shape [B,T] uint8.  Output arrays have shape [B,T-1] and position i
        predicts target byte seg[:, i+1] from prefix bytes seg[:, :i+1] only.
        """
        seg = np.asarray(seg, dtype=np.uint8)
        if seg.ndim != 2 or seg.shape[1] < 2:
            raise ValueError(f"expected [B,T>=2], got {seg.shape}")
        B, T = seg.shape
        L = T - 1
        out = {
            "prev_byte": np.empty((B, L), dtype=np.int64),
            "partial_id": np.empty((B, L), dtype=np.int64),
            "partial_len": np.empty((B, L), dtype=np.int64),
            "last_tok1": np.empty((B, L), dtype=np.int64),
            "last_tok2": np.empty((B, L), dtype=np.int64),
        }
        for bi in range(B):
            row = seg[bi]
            st = self.new_state()
            for t in range(T):
                b = int(row[t])
                pid, plen, l1, l2 = self.advance_state(st, b)
                if t < L:
                    out["prev_byte"][bi, t] = b
                    out["partial_id"][bi, t] = pid
                    out["partial_len"][bi, t] = plen
                    out["last_tok1"][bi, t] = l1
                    out["last_tok2"][bi, t] = l2
        return out


# ---------------------------------------------------------------------------
# Causal tokenizer-aware fusion / routing head
# ---------------------------------------------------------------------------
def default_v7_head_config(n_experts: int = 3) -> Dict[str, Any]:
    return {
        "class": "TokenizerFusionHead",
        "version": 7,
        "d_model": 512,
        "n_layers": 10,
        "n_heads": 8,
        "ffn": 2048,
        "dropout": 0.0,
        "subword_vocab_size": 16384,
        "partial_buckets": 16384,
        "max_pending_len": 32,
        "n_experts": int(n_experts),
        "bit_dim": 16,
        "gate_hidden": 1280,
        "gradient_checkpointing": False,
    }


class _CausalBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, dropout: float = 0.0):
        super().__init__()
        if d % heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.dropout = float(dropout)
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.n2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ffn, bias=False)
        self.fc2 = nn.Linear(ffn, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)   # [B,H,T,Dh]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        a = a.permute(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.out(a)
        h2 = self.n2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class TokenizerFusionHead(nn.Module):
    """High-capacity causal tokenizer-aware bit fusion and routing head.

    Inputs
    ------
    expert_bits : tensor [B,E,L,8] of conditional bit logits from the E byte
        backbones (already converted from byte logits with expert temperatures).
    features : dict of long tensors [B,L] from StreamingSubwordTokenizer.

    Output
    ------
    out_bits : [B,L,8] final conditional bit logits.  At output bit b only
        expert logits for bits <= b are visible to the gate network.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        super().__init__()
        base = default_v7_head_config()
        if cfg:
            base.update(cfg)
        self.cfg = base
        d = int(base["d_model"])
        self.d_model = d
        self.n_experts = int(base["n_experts"])
        self.subword_vocab_size = int(base["subword_vocab_size"])
        self.partial_buckets = int(base["partial_buckets"])
        self.max_pending_len = int(base["max_pending_len"])
        self.bit_dim = int(base["bit_dim"])
        self.gradient_checkpointing = bool(base.get("gradient_checkpointing", False))

        self.byte_emb = nn.Embedding(256, d)
        self.len_emb = nn.Embedding(self.max_pending_len + 1, d)
        self.subword_emb = nn.Embedding(self.subword_vocab_size + 1, d)
        self.partial_emb = nn.Embedding(self.partial_buckets, d)
        self.in_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList([
            _CausalBlock(d, int(base["n_heads"]), int(base["ffn"]), float(base.get("dropout", 0.0)))
            for _ in range(int(base["n_layers"]))
        ])
        self.final_norm = nn.LayerNorm(d)
        self.bit_emb = nn.Embedding(8, self.bit_dim)
        # trainable conversion temperatures for the E experts
        self.expert_log_temps = nn.Parameter(torch.zeros(self.n_experts))
        # per-expert per-bit affine calibration
        self.expert_scale = nn.Parameter(torch.ones(self.n_experts, 8))
        self.expert_bias = nn.Parameter(torch.zeros(self.n_experts, 8))
        inp_dim = d + self.n_experts * 8 + self.bit_dim
        H = int(base["gate_hidden"])
        self.gate_net = nn.Sequential(
            nn.Linear(inp_dim, H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, self.n_experts + 1),
        )
        # no-context first-byte distribution (needed for protocol-aligned BPB
        # which includes byte 0; conditional bits depend only on earlier bits
        # of this same byte)
        self.first_byte_logits = nn.Parameter(torch.zeros(256))
        last = self.gate_net[-1]
        nn.init.normal_(last.weight, mean=0.0, std=1e-3)
        with torch.no_grad():
            last.bias.zero_()
            # neutral initial mixture: favor the shared bytelm static expert
            if self.n_experts == 3:
                init_logits = torch.tensor([-0.36, -1.61, 0.0], dtype=torch.float32)
                last.bias[:self.n_experts].copy_(init_logits)
            elif self.n_experts == 4:
                # experts: nt_ft24, nt_ft20, bytelm56, static64
                init_logits = torch.tensor([-0.70, -0.70, -1.61, 0.0], dtype=torch.float32)
                last.bias[:self.n_experts].copy_(init_logits)
            else:
                last.bias[:self.n_experts].fill_(0.0)
            last.bias[self.n_experts] = 0.0

    def expert_temp(self, e: int) -> torch.Tensor:
        return torch.exp(self.expert_log_temps[e].clamp(-4.0, 4.0))

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)
        self.cfg["gradient_checkpointing"] = bool(enabled)

    def forward(self, expert_bits: torch.Tensor, features: Dict[str, torch.Tensor],
                return_aux: bool = False):
        if expert_bits.ndim != 4 or expert_bits.shape[1] != self.n_experts or expert_bits.shape[-1] != 8:
            raise ValueError(f"expert_bits must be [B,{self.n_experts},L,8], got {tuple(expert_bits.shape)}")
        B, E, L, _ = expert_bits.shape
        dev = expert_bits.device
        pb = features["prev_byte"].long()
        pid = features["partial_id"].long().clamp(0, self.partial_buckets - 1)
        plen = features["partial_len"].long().clamp(0, self.max_pending_len)
        l1 = features["last_tok1"].long().clamp(0, self.subword_vocab_size)
        l2 = features["last_tok2"].long().clamp(0, self.subword_vocab_size)
        x = (self.byte_emb(pb) + self.partial_emb(pid) + self.len_emb(plen) +
             self.subword_emb(l1) + self.subword_emb(l2))
        x = self.in_norm(x)
        for blk in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        h = self.final_norm(x)                       # [B,L,d]

        e = expert_bits.float()
        scale = self.expert_scale.view(1, E, 1, 8)
        bias = self.expert_bias.view(1, E, 1, 8)
        e = e * scale + bias

        # prefix mask: output bit b sees expert bits 0..b only
        pm = torch.tril(torch.ones(8, 8, device=dev, dtype=e.dtype))
        # [B,L,8out,E,8in]
        e_masked = e.permute(0, 2, 1, 3).unsqueeze(2) * pm.view(1, 1, 8, 1, 8)
        e_flat = e_masked.reshape(B, L, 8, E * 8)
        h_exp = h.unsqueeze(2).expand(-1, -1, 8, -1)
        bit_emb = self.bit_emb.weight.view(1, 1, 8, self.bit_dim).expand(B, L, -1, -1)
        gate_in = torch.cat([h_exp, e_flat, bit_emb], dim=-1)
        g = self.gate_net(gate_in)                   # [B,L,8,E+1]
        w = torch.softmax(g[..., :E], dim=-1)
        e_bits = e.permute(0, 2, 3, 1)              # [B,L,8,E]
        out = (w * e_bits).sum(-1) + g[..., E]      # residual per bit
        if return_aux:
            return out, {"gate_weights_mean": w.detach().mean(dim=(0, 1, 2)),
                         "gate_entropy": (-(w * (w.clamp_min(1e-8)).log()).sum(-1)).detach().mean()}
        return out

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))
