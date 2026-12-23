"""Fused Triton kernels for NoTokenLM hot paths (with graceful fallback).

Currently implements RMSNorm (forward + backward) in float32 accumulation with
bf16/fp32 I/O matching the native ``rms_norm`` semantics, drastically reducing
kernel launches and transient memory traffic.
"""
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    _HAS_TRITON = False


def triton_available():
    return _HAS_TRITON and torch.cuda.is_available()


if _HAS_TRITON:
    @triton.jit
    def _rms_fwd_kernel(x_ptr, w_ptr, y_ptr, rstd_ptr, n_cols, eps,
                        BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        offs = row * n_cols + cols
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / n_cols
        r = tl.rsqrt(ms + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * r * w
        tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)
        tl.store(rstd_ptr + row, r)

    @triton.jit
    def _rms_bwd_dx_kernel(x_ptr, w_ptr, dy_ptr, rstd_ptr, dx_ptr, n_cols,
                           BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        offs = row * n_cols + cols
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(rstd_ptr + row)
        dot = tl.sum(dy * x * w, axis=0) / n_cols
        dx = r * (dy * w - x * r * r * dot)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_bwd_dw_kernel(x_ptr, dy_ptr, rstd_ptr, dw_ptr, n_rows, n_cols,
                           BD: tl.constexpr, BR: tl.constexpr):
        pid_c = tl.program_id(0)
        pid_r = tl.program_id(1)
        cols = pid_c * BD + tl.arange(0, BD)
        mask = cols < n_cols
        r0 = pid_r * BR
        r1 = tl.minimum(r0 + BR, n_rows)
        acc = tl.zeros((BD,), dtype=tl.float32)
        for row in range(r0, r1):
            offs = row * n_cols + cols
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(rstd_ptr + row)
            acc += dy * x * r
        tl.atomic_add(dw_ptr + cols, acc, mask=mask)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        D = x.shape[-1]
        x2 = x.contiguous().view(-1, D)
        rows = x2.shape[0]
        y = torch.empty_like(x2)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(D)
        _rms_fwd_kernel[(rows,)](x2, w, y, rstd, D, eps, BLOCK=BLOCK,
                                 num_warps=4)
        ctx.save_for_backward(x2, w, rstd)
        ctx.orig_shape = x.shape
        ctx.D = D
        ctx.rows = rows
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        x, w, rstd = ctx.saved_tensors
        D, rows = ctx.D, ctx.rows
        dy2 = dy.contiguous().view(-1, D)
        dx = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(D)
        _rms_bwd_dx_kernel[(rows,)](x, w, dy2, rstd, dx, D, BLOCK=BLOCK,
                                    num_warps=4)
        dw = torch.zeros_like(w, dtype=torch.float32)
        BD = 128
        BR = 64
        grid = (triton.cdiv(D, BD), triton.cdiv(rows, BR))
        _rms_bwd_dw_kernel[grid](x, dy2, rstd, dw, rows, D, BD=BD, BR=BR,
                                 num_warps=4)
        return dx.view(ctx.orig_shape), dw, None


def _rms_norm_fallback(x, w, eps=1e-6):
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    return y.to(x.dtype)


def triton_rms_norm(x, w, eps=1e-6):
    if (not triton_available()) or x.shape[-1] > 4096 or \
       not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16, torch.float32) or \
       w.dtype != torch.float32 or w.stride(-1) != 1 or w.numel() != x.shape[-1]:
        return _rms_norm_fallback(x, w, eps)
    return _TritonRMSNormFn.apply(x, w, eps)


if _HAS_TRITON:
    @triton.jit
    def _wkv7_recur_fwd_kernel(
        r_ptr, lw_ptr, k_ptr, v_ptr, kk_ptr, a_ptr, y_ptr,
        reset_ptr, len_ptr, chk_ptr,
        T, H,
        N: tl.constexpr, BI: tl.constexpr, SAVE_STATES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_ib = N // BI
        hb = pid // n_ib
        ib = pid % n_ib
        b = hb // H
        h = hb % H
        i_idx = ib * BI + tl.arange(0, BI)
        n_idx = tl.arange(0, N)
        stride_t = H * N
        base = b * T * stride_t + h * N
        length = tl.load(len_ptr + b)
        S = tl.zeros((BI, N), dtype=tl.float32)
        for t in range(length):
            off = base + t * stride_t
            rst = tl.load(reset_ptr + b * T + t).to(tl.float32)
            S = S * (1.0 - rst)
            if SAVE_STATES:
                chk_base = ((b * H + h) * T + t) * N * N
                tl.store(chk_ptr + chk_base + i_idx[:, None] * N + n_idx[None, :], S)
            r = tl.load(r_ptr + off + n_idx).to(tl.float32)
            kk = tl.load(kk_ptr + off + n_idx).to(tl.float32)
            k = tl.load(k_ptr + off + n_idx).to(tl.float32)
            a = tl.load(a_ptr + off + n_idx).to(tl.float32)
            lw = tl.load(lw_ptr + off + n_idx).to(tl.float32)
            v_i = tl.load(v_ptr + off + i_idx).to(tl.float32)
            d = tl.exp(lw)
            bvec = kk * a
            Q = tl.sum(S * kk[None, :], axis=1)
            S = S * d[None, :] - Q[:, None] * bvec[None, :] + v_i[:, None] * k[None, :]
            yv = tl.sum(S * r[None, :], axis=1)
            tl.store(y_ptr + off + i_idx, yv)

    @triton.jit
    def _wkv7_recur_bwd_kernel(
        r_ptr, lw_ptr, k_ptr, v_ptr, kk_ptr, a_ptr, dy_ptr,
        reset_ptr, len_ptr, chk_ptr,
        gr_ptr, glw_ptr, gk_ptr, gv_ptr, gkk_ptr, ga_ptr,
        T, H, N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H
        i_idx = tl.arange(0, N)[:, None]
        j_idx = tl.arange(0, N)[None, :]
        vec_idx = tl.arange(0, N)
        stride_t = H * N
        base = b * T * stride_t + h * N
        length = tl.load(len_ptr + b)
        chk_base_bh = (b * H + h) * T
        G_next = tl.zeros((N, N), dtype=tl.float32)
        for rev in range(length):
            t = length - 1 - rev
            off = base + t * stride_t
            r = tl.load(r_ptr + off + vec_idx).to(tl.float32)
            lw = tl.load(lw_ptr + off + vec_idx).to(tl.float32)
            k = tl.load(k_ptr + off + vec_idx).to(tl.float32)
            v = tl.load(v_ptr + off + vec_idx).to(tl.float32)
            kk = tl.load(kk_ptr + off + vec_idx).to(tl.float32)
            a = tl.load(a_ptr + off + vec_idx).to(tl.float32)
            dy = tl.load(dy_ptr + off + vec_idx).to(tl.float32)
            rst = tl.load(reset_ptr + b * T + t).to(tl.float32)
            chk_off = (chk_base_bh + t) * N * N + i_idx * N + j_idx
            S_pre = tl.load(chk_ptr + chk_off)
            d = tl.exp(lw)
            bvec = kk * a
            Q = tl.sum(S_pre * kk[None, :], axis=1)
            S_post = S_pre * d[None, :] - Q[:, None] * bvec[None, :] + v[:, None] * k[None, :]
            G = G_next + dy[:, None] * r[None, :]
            dv = tl.sum(G * k[None, :], axis=1)
            dr = tl.sum(dy[:, None] * S_post, axis=0)
            dQ = -tl.sum(G * bvec[None, :], axis=1)
            db = -tl.sum(G * Q[:, None], axis=0)
            dkk = tl.sum(dQ[:, None] * S_pre, axis=0) + db * a
            da = db * kk
            dk = tl.sum(G * v[:, None], axis=0)
            dlw = d * tl.sum(G * S_pre, axis=0)
            G_pre = G * d[None, :] + dQ[:, None] * kk[None, :]
            G_next = G_pre * (1.0 - rst)
            tl.store(gv_ptr + off + vec_idx, dv)
            tl.store(gr_ptr + off + vec_idx, dr)
            tl.store(gk_ptr + off + vec_idx, dk)
            tl.store(gkk_ptr + off + vec_idx, dkk)
            tl.store(ga_ptr + off + vec_idx, da)
            tl.store(glw_ptr + off + vec_idx, dlw)


def triton_wkv7_recur_fwd(r, lw, k, v, kk, a, reset, lengths, BI=8, num_warps=2):
    """Standalone forward for parity tests (no checkpoint saving)."""
    if not triton_available():
        return None
    B, T, H, N = r.shape
    y = torch.zeros_like(r)
    rst = reset.to(torch.float32).contiguous()
    lens = lengths.to(torch.int32).contiguous()
    dummy = torch.empty(0, device=r.device, dtype=torch.float32)
    grid = (B * H * (N // BI),)
    _wkv7_recur_fwd_kernel[grid](
        r.contiguous(), lw.contiguous(), k.contiguous(), v.contiguous(),
        kk.contiguous(), a.contiguous(), y, rst, lens, dummy,
        T, H, N=N, BI=BI, SAVE_STATES=False, num_warps=num_warps,
    )
    return y


class _TritonWKV7RecurFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, lw, k, v, kk, a, reset, lengths, save_states):
        B, T, H, N = r.shape
        r, lw, k, v, kk, a = (x.contiguous() for x in (r, lw, k, v, kk, a))
        rst = reset.to(torch.float32).contiguous()
        lens = lengths.to(torch.int32).contiguous()
        y = torch.zeros_like(r)
        if save_states:
            chk = torch.empty((B, H, T, N, N), device=r.device, dtype=torch.float32)
        else:
            chk = torch.empty(0, device=r.device, dtype=torch.float32)
        BI = 8
        grid = (B * H * (N // BI),)
        _wkv7_recur_fwd_kernel[grid](
            r, lw, k, v, kk, a, y, rst, lens, chk,
            T, H, N=N, BI=BI, SAVE_STATES=bool(save_states), num_warps=2,
        )
        ctx.save_for_backward(r, lw, k, v, kk, a, rst, lens, chk)
        ctx.save_states = bool(save_states)
        ctx.shape = (B, T, H, N)
        return y

    @staticmethod
    def backward(ctx, dy):
        r, lw, k, v, kk, a, rst, lens, chk = ctx.saved_tensors
        B, T, H, N = ctx.shape
        dy = dy.contiguous()
        gbuffer = torch.zeros((6, B, T, H, N), device=r.device, dtype=torch.float32)
        gr, glw, gk, gv, gkk, ga = gbuffer[0], gbuffer[1], gbuffer[2], gbuffer[3], gbuffer[4], gbuffer[5]
        grid = (B * H,)
        _wkv7_recur_bwd_kernel[grid](
            r, lw, k, v, kk, a, dy, rst, lens, chk,
            gr, glw, gk, gv, gkk, ga,
            T, H, N=N, num_warps=8,
        )
        return gr, glw, gk, gv, gkk, ga, None, None, None


def triton_wkv7_recur(r, lw, k, v, kk, a, reset, lengths):
    """Autograd-enabled RWKV-7 token recurrence on CUDA (N=64 fast path)."""
    if (not triton_available()) or not r.is_cuda or r.shape[-1] != 64 or r.dtype != torch.float32:
        return None
    return _TritonWKV7RecurFn.apply(r, lw, k, v, kk, a, reset, lengths, torch.is_grad_enabled())
