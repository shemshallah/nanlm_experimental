"""Hybrid non-transformer LM v2: gated linear recurrence + causal conv GLU +
RoPE attention, interleaved, with residual-scaled initialization.

Design after the v1 comparison (11.0M hybrid at 2.65 bpb vs 13.1M transformer at
1.90 bpb, 12.3M tokens):
  - residual branches zero-initialized (v1 had step-0 loss 214 from default init)
  - gated linear recurrence (diagonal SSM-like, parallel prefix scan, O(1) state)
    replaces most of the fixed-kernel dilated convs
  - short causal depthwise conv GLU for local mixing
  - RoPE attention every 3rd layer for global routing
  - wider d to match the transformer parameter budget
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RoPE(nn.Module):
    def __init__(self, head_dim, max_ctx):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        f = torch.outer(torch.arange(max_ctx).float(), inv)
        self.register_buffer('cos', f.cos())
        self.register_buffer('sin', f.sin())

    def forward(self, x):  # B,H,T,Dh
        T = x.shape[-2]
        c, s = self.cos[:T][None, None], self.sin[:T][None, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class MLP(nn.Module):
    """Residual channel mixer (SwiGLU or GELU) with zero-initialized output."""

    def __init__(self, d, mult=2, swiglu=True):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.swiglu = swiglu
        self.fc1 = nn.Linear(d, (2 if swiglu else 1) * mult * d)
        self.fc2 = nn.Linear(mult * d, d)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        y = self.ln(x)
        if self.swiglu:
            v, g = self.fc1(y).chunk(2, -1)
            y = F.silu(g) * v
        else:
            y = F.gelu(self.fc1(y))
        return x + self.fc2(y)


class GatedLinearRec(nn.Module):
    """h_t = a_t * h_{t-1} + b_t with a parallel prefix scan (inclusive)."""

    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.inp = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.mlp = MLP(d)

    def forward(self, x):
        a, b = self.inp(self.ln(x)).chunk(2, -1)
        A, B = torch.sigmoid(a), b
        off = 1
        T = x.shape[1]
        while off < T:
            A2 = A[:, :-off] * A[:, off:]
            B2 = B[:, off:] + A[:, off:] * B[:, :-off]
            A = torch.cat([A[:, :off], A2], 1)
            B = torch.cat([B[:, :off], B2], 1)
            off *= 2
        return self.mlp(x + self.out(B))


class ConvGLU(nn.Module):
    def __init__(self, d, kernel=4):
        super().__init__()
        self.kernel = kernel
        self.ln = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, 2 * d, kernel, groups=d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.mlp = MLP(d)

    def forward(self, x):
        y = self.ln(x).transpose(1, 2)
        y = F.pad(y, (self.kernel - 1, 0))
        y = self.conv(y).transpose(1, 2)
        v, g = y.chunk(2, -1)
        return self.mlp(x + self.out(v * torch.sigmoid(g)))


class AttnBlock(nn.Module):
    def __init__(self, d, heads, max_ctx, window=0):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.window = window
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.q_norm = nn.LayerNorm(self.dh)
        self.k_norm = nn.LayerNorm(self.dh)
        self.rope = RoPE(self.dh, max_ctx)
        self.mlp = MLP(d)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.rope(q), self.rope(k)
        if self.window:
            T = x.shape[1]
            ones = torch.ones(T, T, dtype=torch.bool, device=x.device)
            band = torch.tril(ones) & torch.triu(ones, diagonal=-(self.window - 1))
            attn_mask = torch.zeros(T, T, device=x.device).masked_fill(~band, float('-inf'))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, -1))
        return self.mlp(x)


def chunk_gla(q, k, v, alpha, chunk=64):
    """Chunked gated linear attention: S_t = a_t S_{t-1} + k_t v_t^T, o_t = q_t^T S_t.

    q,k: (B,H,T,D); v: (B,H,T,Dv); alpha: (B,H,T) in (0,1). Returns o: (B,H,T,Dv).
    """
    B, H, T, D = q.shape
    Dv = v.shape[-1]
    s = torch.cumsum(torch.log(alpha.clamp(min=1e-4)), dim=-1)  # B,H,T
    S = torch.zeros(B, H, D, Dv, device=q.device, dtype=q.dtype)
    out = torch.empty(B, H, T, Dv, device=q.device, dtype=q.dtype)
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        qc, kc, vc = q[:, :, t0:t1], k[:, :, t0:t1], v[:, :, t0:t1]
        sc = s[:, :, t0:t1]
        s_prev = s[:, :, t0 - 1:t0] if t0 > 0 else torch.zeros_like(sc[:, :, :1])
        r = sc - s_prev  # relative cumulative log decay inside the chunk
        att = torch.matmul(qc, kc.transpose(-1, -2))  # B,H,C,C
        causal = torch.tril(torch.ones(t1 - t0, t1 - t0, dtype=torch.bool, device=q.device))
        expo = r[:, :, :, None] - r[:, :, None, :]  # B,H,C,C (t,u)
        expo = expo.masked_fill(~causal, float('-inf'))
        rel = torch.exp(expo)
        o_intra = torch.matmul(att * rel, vc)
        er = torch.exp(r)  # B,H,C
        o_inter = torch.matmul(er[:, :, :, None] * qc, S)
        out[:, :, t0:t1] = o_intra + o_inter
        w = torch.exp(r[:, :, -1:] - r)  # B,H,C
        S = torch.exp(r[:, :, -1:])[:, :, :, None] * S + torch.matmul(
            (kc * w[:, :, :, None]).transpose(-1, -2), vc)
    return out


class GatedLinearAttention(nn.Module):
    """Frontier-style linear attention: matrix state per head, data-dependent decay."""

    def __init__(self, d, heads=8, chunk=64):
        super().__init__()
        self.h, self.dh, self.chunk = heads, d // heads, chunk
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.decay = nn.Linear(d, heads)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.mlp = MLP(d)

    def forward(self, x):
        B, T, _ = x.shape
        y = self.ln(x)
        q, k, v = self.qkv(y).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q = q * (self.dh ** -0.5)
        alpha = torch.sigmoid(self.decay(y)).transpose(1, 2)  # B,H,T
        o = chunk_gla(q, k, v, alpha, self.chunk)
        o = o.transpose(1, 2).reshape(B, T, -1)
        return self.mlp(x + self.out(o))


def chunk_delta(q, k, v, beta, chunk=64):
    """Chunked delta rule: S_t = S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T, o_t = S_t q_t.

    q,k: (B,H,T,Dk); v: (B,H,T,Dv); beta: (B,H,T) in (0,1). S is (Dv x Dk).
    Uses the WY representation: (I + tril(K K^T, -1) diag(beta)) W = V - K S_0^T.
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    S = torch.zeros(B, H, Dv, Dk, device=q.device, dtype=q.dtype)
    out = torch.empty(B, H, T, Dv, device=q.device, dtype=q.dtype)
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        Q, K, V, Bt = q[:, :, t0:t1], k[:, :, t0:t1], v[:, :, t0:t1], beta[:, :, t0:t1]
        C = t1 - t0
        KK = torch.matmul(K, K.transpose(-1, -2))
        M = torch.tril(KK, diagonal=-1) * Bt[:, :, None, :]
        eye = torch.eye(C, device=q.device, dtype=q.dtype).expand_as(M)
        KS = torch.matmul(K, S.transpose(-1, -2))  # (S k_t)^T rows
        W = torch.linalg.solve_triangular((eye + M).float(), (V - KS).float(),
                                          upper=False).to(q.dtype)
        U = Bt[:, :, :, None] * W
        QS = torch.matmul(Q, S.transpose(-1, -2))
        QK = torch.tril(torch.matmul(Q, K.transpose(-1, -2)))
        out[:, :, t0:t1] = QS + torch.matmul(QK, U)
        S = S + torch.matmul(U.transpose(-1, -2), K)
    return out


class DeltaRule(nn.Module):
    """Error-correcting associative memory (delta rule) with matrix state per head."""

    def __init__(self, d, heads=6, chunk=64):
        super().__init__()
        self.h, self.dh, self.chunk = heads, d // heads, chunk
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.beta = nn.Linear(d, heads)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.mlp = MLP(d)

    def forward(self, x):
        B, T, _ = x.shape
        y = self.ln(x)
        q, k, v = self.qkv(y).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q = F.normalize(q, dim=-1) * (self.dh ** -0.5)
        k = F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.beta(y)).transpose(1, 2)
        o = chunk_delta(q, k, v, beta, self.chunk)
        return self.mlp(x + self.out(o.transpose(1, 2).reshape(B, T, -1)))


def zeropower_via_newtonschulz5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Momentum + Newton-Schulz orthogonalized updates for hidden matrices.

    Default optimizer for hidden 2-D parameters; AdamW stays on embeddings,
    the tied head, norms and biases (see build_optimizers).
    """

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
        super().__init__(params, defaults=dict(lr=lr, momentum=momentum,
                                               nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu = group['lr'], group['momentum']
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(mu).add_(g)
                upd = g.add(buf, alpha=mu) if group['nesterov'] else buf
                upd = zeropower_via_newtonschulz5(upd, group['ns_steps'])
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(upd, alpha=-lr * scale)


def build_optimizers(model, muon_lr=0.02, aux_lr=3e-2, aux_wd=0.0):
    """Default optimizer pair: Muon on hidden matrices, AdamW on the rest."""
    hidden = [p for n, p in model.named_parameters() if p.ndim == 2 and 'emb' not in n]
    aux = [p for n, p in model.named_parameters() if not (p.ndim == 2 and 'emb' not in n)]
    return [Muon(hidden, lr=muon_lr),
            torch.optim.AdamW(aux, lr=aux_lr, betas=(0.9, 0.95), weight_decay=aux_wd)]


class HybridLM(nn.Module):
    def __init__(self, vocab, d=288, layers=6, heads=6, max_ctx=384, pattern=None, window=0):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        if pattern is None:
            pattern = [('R', 'C', 'A')[i % 3] for i in range(layers)]
        blocks = []
        for kind in pattern[:layers]:
            if kind == 'R':
                blocks.append(GatedLinearRec(d))
            elif kind == 'L':
                blocks.append(GatedLinearAttention(d, heads=max(1, d // 48)))
            elif kind == 'D':
                blocks.append(DeltaRule(d, heads=max(1, d // 48)))
            elif kind == 'C':
                blocks.append(ConvGLU(d))
            else:
                blocks.append(AttnBlock(d, heads, max_ctx, window=window))
        self.blocks = nn.ModuleList(blocks)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))
