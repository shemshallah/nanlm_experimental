"""Decoder-only word-level LM with RoPE, 1024 context, tied 32k embeddings."""
from __future__ import annotations

import math, os
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend


@dataclass
class LMConfig:
    vocab: int = 32768
    d: int = 1024
    nhead: int = 16
    layers: int = 13
    ffn: int = 4096
    dropout: float = 0.1
    max_ctx: int = 1024
    experts: int = 0
    top_k: int = 1
    shared: bool = False
    moe_mode: str = 'ffn'
    rank: int = 256
    mtp: int = 1
    latent_mtp: int = 0
    latent_weight: float = 0.1
    recur: int = 1
    head_rank: int = 0
    extra_layers: int = 0
    latent_proj: bool = False
    sidecar_recur: int = 0
    sidecar_state: int = 0
    sidecar_place: int = 0
    verifier_dim: int = 0
    pkm_slots: int = 0
    pkm_dim: int = 32
    pkm_topk: int = 4
    pkm_layer: int = 3
    aux_weight: float = 0.01
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3


class RoPE(nn.Module):
    def __init__(self, head_dim: int, max_ctx: int):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        f = torch.outer(torch.arange(max_ctx).float(), inv)
        self.register_buffer('cos', f.cos())
        self.register_buffer('sin', f.sin())

    def forward(self, x):  # [B, H, T, Dh]
        T = x.shape[-2]
        c = self.cos[:T][None, None]
        s = self.sin[:T][None, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.h = cfg.nhead
        self.dh = cfg.d // cfg.nhead
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias=False)
        self.out = nn.Linear(cfg.d, cfg.d, bias=False)
        self.rope = RoPE(self.dh, cfg.max_ctx)
        self.drop = cfg.dropout

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q), self.rope(k)
        dp = self.drop if self.training else 0.0
        if q.is_cuda:
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            try:
                if torch.cuda.get_device_capability(q.device)[0] >= 8:
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        y = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=True)
                else:
                    # T4/sm75: the forced efficient kernel can abort in backward;
                    # the default SDPA math path is stable (slower).
                    y = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=True)
            except RuntimeError:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class MoE(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.E, self.k = cfg.experts, cfg.top_k
        self.router = nn.Linear(cfg.d, self.E, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(cfg.d, cfg.ffn), nn.GELU(),
                          nn.Linear(cfg.ffn, cfg.d)) for _ in range(self.E)])
        self.shared = None
        if cfg.shared:
            self.shared = nn.Sequential(nn.Linear(cfg.d, cfg.ffn), nn.GELU(),
                                        nn.Linear(cfg.ffn, cfg.d))

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(B * T, D)
        logits = self.router(flat)
        w, idx = logits.topk(self.k, dim=-1)
        w = w.softmax(-1)
        pieces = []
        for e in range(self.E):
            mask = (idx == e)
            rows = torch.nonzero(mask.any(1)).squeeze(1)
            if rows.numel() == 0:
                continue
            wi = w[rows][mask[rows]].unsqueeze(1)
            pieces.append((rows, self.experts[e](flat[rows]) * wi))
        out = torch.zeros_like(flat)
        for rows, val in pieces:
            out = out.index_add(0, rows, val.to(out.dtype))
        if self.shared is not None:
            out = out + self.shared(flat)
        f = torch.stack([(idx == e).sum() for e in range(self.E)]).float()
        f = f / (flat.shape[0] * self.k)
        p = logits.softmax(-1).mean(0)
        aux = self.E * (f * p).sum()
        return out.reshape(B, T, D), aux


class LowRankMoE(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.E, self.k, self.r = cfg.experts, cfg.top_k, cfg.rank
        self.router = nn.Linear(cfg.d, self.E, bias=False)
        self.down = nn.ModuleList([nn.Linear(cfg.d, self.r, bias=False)
                                   for _ in range(self.E)])
        self.up = nn.ModuleList([nn.Linear(self.r, cfg.d, bias=False)
                                 for _ in range(self.E)])
        for u in self.up:
            nn.init.zeros_(u.weight)

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(B * T, D)
        logits = self.router(flat)
        w, idx = logits.topk(self.k, dim=-1)
        w = w.softmax(-1)
        pieces = []
        for e in range(self.E):
            mask = (idx == e)
            rows = torch.nonzero(mask.any(1)).squeeze(1)
            if rows.numel() == 0:
                continue
            wi = w[rows][mask[rows]].unsqueeze(1)
            z = F.gelu(self.down[e](flat[rows]))
            pieces.append((rows, self.up[e](z) * wi))
        out = torch.zeros_like(flat)
        for rows, val in pieces:
            out = out.index_add(0, rows, val.to(out.dtype))
        f = torch.stack([(idx == e).sum() for e in range(self.E)]).float()
        f = f / (flat.shape[0] * self.k)
        p = logits.softmax(-1).mean(0)
        aux = self.E * (f * p).sum()
        return out.reshape(B, T, D), aux


class HashMoE(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.E = cfg.experts
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(cfg.d, cfg.ffn), nn.GELU(),
                          nn.Linear(cfg.ffn, cfg.d)) for _ in range(self.E)])

    def forward(self, x, ids, pos):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        e = torch.remainder(ids.reshape(-1) * 131 + pos.reshape(-1) * 17, self.E)
        out = torch.zeros_like(flat)
        for k in range(self.E):
            rows = torch.nonzero(e == k).squeeze(1)
            if rows.numel():
                out = out.index_add(0, rows, self.experts[k](flat[rows]).to(out.dtype))
        return out.reshape(B, T, D), 0.0


class PKM(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        S, D, k = cfg.pkm_slots, cfg.pkm_dim, cfg.pkm_topk
        self.S, self.D, self.k = S, D, k
        self.k1 = nn.Parameter(torch.randn(S, D) * 0.02)
        self.k2 = nn.Parameter(torch.randn(S, D) * 0.02)
        self.v = nn.Parameter(torch.randn(S, S, D) * 0.02)
        self.q = nn.Linear(cfg.d, 2 * D, bias=False)
        self.o = nn.Linear(D, cfg.d, bias=False)
        nn.init.zeros_(self.o.weight)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, 2, self.D)
        q1, q2 = q[..., 0, :], q[..., 1, :]
        s1 = q1 @ self.k1.T
        s2 = q2 @ self.k2.T
        t1 = s1.topk(self.k, dim=-1).indices
        t2 = s2.topk(self.k, dim=-1).indices
        cand = (s1.gather(-1, t1)[..., :, None] +
                s2.gather(-1, t2)[..., None, :])
        w = cand.softmax(-1)
        vals = self.v[t1[..., :, None], t2[..., None, :]]
        out = (w[..., None] * vals).sum((-3, -2))
        return self.o(out)


class Block(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d)
        mode = cfg.moe_mode if cfg.experts > 0 else 'dense'
        self.moe = MoE(cfg) if mode == 'ffn' else None
        self.lowrank = LowRankMoE(cfg) if mode == 'lowrank' else None
        self.hashmoe = HashMoE(cfg) if mode == 'hash' else None
        self.mlp = None if mode in ('ffn', 'hash') else nn.Sequential(
            nn.Linear(cfg.d, cfg.ffn), nn.GELU(), nn.Linear(cfg.ffn, cfg.d))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, ids=None, pos=None):
        x = x + self.drop(self.attn(self.ln1(x)))
        h = self.ln2(x)
        if self.moe:
            y, aux = self.moe(h)
            return x + self.drop(y), aux
        if self.hashmoe:
            y, aux = self.hashmoe(h, ids, pos)
            return x + self.drop(y), aux
        y = self.mlp(h)
        if self.lowrank:
            d, aux = self.lowrank(h)
            return x + self.drop(y + d), aux
        return x + self.drop(y), 0.0


class CausalLM(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d, padding_idx=cfg.pad_id)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)]
                                    + [Block(cfg) for _ in range(cfg.extra_layers)])
        self.ln = nn.LayerNorm(cfg.d)
        if cfg.head_rank > 0:
            self.head = nn.Sequential(
                nn.Linear(cfg.d, cfg.head_rank, bias=False), nn.GELU(),
                nn.Linear(cfg.head_rank, cfg.vocab, bias=False))
        else:
            self.head = nn.Linear(cfg.d, cfg.vocab, bias=False)
            self.head.weight = self.emb.weight
        self.pkm = PKM(cfg) if cfg.pkm_slots > 0 else None
        self.horizon = nn.Parameter(torch.zeros(cfg.mtp, cfg.d)) if cfg.mtp > 1 else None
        if cfg.latent_mtp > 0:
            self.latent_horizons = [2 ** i for i in range(cfg.latent_mtp)]
            self.latent_heads = nn.ModuleList(
                [nn.Linear(cfg.d, cfg.d, bias=False) for _ in self.latent_horizons])
        else:
            self.latent_horizons = []
            self.latent_heads = None
        self.pass_emb = (nn.Parameter(torch.zeros(cfg.recur, cfg.d))
                         if cfg.recur > 1 else None)
        if cfg.latent_proj:
            self.latent_proj = nn.Linear(cfg.d, cfg.d, bias=False)
            nn.init.normal_(self.latent_proj.weight, std=0.002)
        else:
            self.latent_proj = None
        # --- symbiotic reasoning sidecar (v2): shared recurrent blocks +
        # --- tied state/place/digit embeddings + verifier head.
        self.sidecar_blocks = None
        self.state_emb = None
        self.place_emb = None
        self.digit_emb = None
        self.verifier = None
        if cfg.sidecar_recur > 0:
            nb = max(1, cfg.extra_layers // max(cfg.sidecar_recur, 1)) if cfg.extra_layers else 3
            self.sidecar_blocks = nn.ModuleList([Block(cfg) for _ in range(nb)])
            if cfg.sidecar_state > 0:
                self.state_emb = nn.Embedding(cfg.sidecar_state, cfg.d)
                nn.init.normal_(self.state_emb.weight, std=0.02)
            if cfg.sidecar_place > 0:
                self.place_emb = nn.Embedding(cfg.sidecar_place, cfg.d)
                nn.init.normal_(self.place_emb.weight, std=0.02)
            self.digit_emb = nn.Embedding(10, cfg.d)
            nn.init.normal_(self.digit_emb.weight, std=0.02)
            if cfg.verifier_dim > 0:
                self.verifier = nn.Sequential(
                    nn.Linear(cfg.d, cfg.verifier_dim), nn.GELU(),
                    nn.Linear(cfg.verifier_dim, 1))
                nn.init.zeros_(self.verifier[-1].weight)
                nn.init.zeros_(self.verifier[-1].bias)
        self.apply(self._init)
        nn.init.normal_(self.emb.weight, std=0.02)
        if cfg.extra_layers or self.sidecar_blocks is not None:
            self._zero_extra()

    def _zero_extra(self):
        """Make the extra blocks identity at init: x + 0."""
        for b in self.blocks[self.cfg.layers:]:
            with torch.no_grad():
                b.attn.out.weight.zero_()
                if b.mlp is not None:
                    b.mlp[2].weight.zero_()
        if self.sidecar_blocks is not None:
            for b in self.sidecar_blocks:
                with torch.no_grad():
                    b.attn.out.weight.zero_()
                    if b.mlp is not None:
                        b.mlp[2].weight.zero_()

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def trunk(self, idx):
        return self.trunk_from_emb(self.emb(idx), idx)

    def trunk_from_emb(self, x, idx):
        aux = 0.0
        pos = torch.arange(idx.shape[1], device=idx.device).expand_as(idx)
        for r in range(self.cfg.recur):
            if self.pass_emb is not None and r > 0:
                x = x + self.pass_emb[r]
            for i, b in enumerate(self.blocks):
                x, a = b(x, idx, pos)
                aux = aux + a
                if self.pkm is not None and i == self.cfg.pkm_layer - 1:
                    x = x + self.pkm(x)
        if self.cfg.experts:
            aux = aux / (len(self.blocks) * self.cfg.recur)
        return self.ln(x), aux

    def latent_prefix(self, idx, k):
        """k continuous thoughts: feed the last hidden state back as the next
        token embedding (Coconut-style), projected to token scale."""
        prefix_ids = idx
        prefix_emb = self.emb(idx)
        latents = []
        for _ in range(k):
            h, _ = self.trunk_from_emb(prefix_emb, prefix_ids)
            last = h[:, -1]
            z = self.latent_proj(last) if self.latent_proj is not None else last
            latents.append(z)
            prefix_emb = torch.cat([prefix_emb, z.unsqueeze(1)], 1)
            pad = torch.full_like(prefix_ids[:, :1], self.cfg.pad_id)
            prefix_ids = torch.cat([prefix_ids, pad], 1)
        if latents:
            return torch.stack(latents, 1)
        return prefix_emb.new_empty((idx.shape[0], 0, idx.shape[2]))

    def forward_latent_answer(self, prompt_ids, answer_ids, k):
        lat = self.latent_prefix(prompt_ids, k)
        seq_emb = torch.cat([self.emb(prompt_ids), lat, self.emb(answer_ids)], 1)
        pads = torch.full_like(prompt_ids[:, :1].expand(-1, k), self.cfg.pad_id) \
            if k else prompt_ids.new_empty((prompt_ids.shape[0], 0))
        seq_ids = torch.cat([prompt_ids, pads, answer_ids], 1)
        h, _ = self.trunk_from_emb(seq_emb, seq_ids)
        return self.head(h), lat

    def sidecar_trunk(self, x, idx, loops=None):
        """Base blocks once, then the shared sidecar blocks `loops` times.

        Uses only the first `cfg.layers` blocks so the frozen base path is
        bit-identical to the plain model; `extra_layers` blocks are ignored.
        """
        h = x
        for b in self.blocks[:self.cfg.layers]:
            h, _ = b(h, idx, None)
        h = self.ln(h)
        if self.sidecar_blocks is None:
            return h
        n = loops if loops is not None else self.cfg.sidecar_recur
        for _ in range(max(1, n)):
            for b in self.sidecar_blocks:
                h, _ = b(h, idx, None)
        return h

    def sidecar_logits(self, idx, loops=None):
        return self.head(self.sidecar_trunk(self.emb(idx), idx, loops))

    def verifier_logits(self, idx, loops=None):
        if self.verifier is None:
            return None
        h = self.sidecar_trunk(self.emb(idx), idx, loops)
        return self.verifier(h[:, -1]).squeeze(-1)

    def forward(self, idx, targets=None):
        h, aux = self.trunk(idx)
        logits = self.head(h)
        if targets is None:
            return (logits, aux) if self.cfg.experts else logits
        loss = F.cross_entropy(logits.reshape(-1, self.cfg.vocab),
                               targets.reshape(-1), ignore_index=self.cfg.pad_id)
        return (logits, loss, aux) if self.cfg.experts else (logits, loss)

    def forward_latent(self, idx):
        """Dense inference path + auxiliary self-prediction of future hidden states."""
        h, aux = self.trunk(idx)
        logits = self.head(h)
        T = h.shape[1]
        lat = 0.0
        for k, head in zip(self.latent_horizons, self.latent_heads):
            if T <= k:
                continue
            pred = head(h[:, :-k])
            tgt = h[:, k:].detach()
            lat = lat + (1.0 - F.cosine_similarity(pred, tgt, dim=-1)).mean()
        lat = lat / max(len(self.latent_horizons), 1)
        return logits, lat, aux

    def mtp_logits(self, idx):
        h, aux = self.trunk(idx)
        return [self.head(h + self.horizon[k]) for k in range(self.cfg.mtp)], aux

    @torch.no_grad()
    def generate(self, idx, steps=128, temperature=0.85, top_p=0.9,
                 repetition_penalty=1.2, no_repeat_ngram=4, greedy=True):
        cfg = self.cfg
        for _ in range(steps):
            ctx = idx[:, -cfg.max_ctx:]
            out = self(ctx)
            logits = (out[0] if self.cfg.experts else out)[:, -1]
            if repetition_penalty != 1.0 and idx.shape[1] > 1:
                for b in range(idx.shape[0]):
                    seen = torch.unique(idx[b, -cfg.max_ctx:])
                    seen = seen[(seen != cfg.bos_id) & (seen != cfg.eos_id)]
                    vals = logits[b, seen]
                    logits[b, seen] = torch.where(vals > 0, vals / repetition_penalty,
                                                  vals * repetition_penalty)
            if no_repeat_ngram > 1 and idx.shape[1] >= no_repeat_ngram - 1:
                for b in range(idx.shape[0]):
                    seq = idx[b].tolist()
                    pre = seq[-(no_repeat_ngram - 1):]
                    ban = {seq[i + no_repeat_ngram - 1]
                           for i in range(len(seq) - no_repeat_ngram + 1)
                           if seq[i:i + no_repeat_ngram - 1] == pre}
                    if ban:
                        logits[b, list(ban)] = -1e9
            if greedy:
                nxt = logits.argmax(-1)
            else:
                logits = logits / max(temperature, 1e-5)
                probs = logits.softmax(-1)
                if top_p < 1.0:
                    sp, si = probs.sort(-1, descending=True)
                    cum = sp.cumsum(-1)
                    cut = cum > top_p
                    cut[:, 1:] = cut[:, :-1].clone()
                    cut[:, 0] = False
                    sp = sp.masked_fill(cut, 0.0)
                    probs = torch.zeros_like(probs).scatter(1, si, sp)
                probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12)
                nxt = torch.multinomial(probs, 1).squeeze(1)
            idx = torch.cat([idx, nxt[:, None]], 1)
        return idx


def save_lm(path, model, optimizer=None, extra=None):
    obj = {'model': model.state_dict(), 'config': asdict(model.cfg)}
    if optimizer is not None:
        obj['optimizer'] = optimizer.state_dict()
    if extra:
        obj.update(extra)
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)
