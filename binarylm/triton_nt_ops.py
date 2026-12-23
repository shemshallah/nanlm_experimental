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
        x2 = x.contiguous()
        rows = x2.numel() // D
        y = torch.empty_like(x2)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(D)
        _rms_fwd_kernel[(rows,)](x2, w, y, rstd, D, eps, BLOCK=BLOCK,
                                 num_warps=4)
        ctx.save_for_backward(x2, w, rstd)
        ctx.D = D
        ctx.rows = rows
        return y.view_as(x)

    @staticmethod
    def backward(ctx, dy):
        x, w, rstd = ctx.saved_tensors
        D, rows = ctx.D, ctx.rows
        dy2 = dy.contiguous()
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
        return dx.view_as(dy), dw, None


def triton_rms_norm(x, w, eps=1e-6):
    if (not triton_available()) or x.dim() != 3 or x.shape[-1] > 4096 or \
       not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16, torch.float32) or \
       w.dtype != torch.float32 or w.stride(-1) != 1:
        from .notokenlm_gen55_native import rms_norm as _fallback
        return _fallback(x, w, eps)
    return _TritonRMSNormFn.apply(x, w, eps)


if _HAS_TRITON:
    @triton.jit
    def _wkv7_recur_fwd_kernel(
        r_ptr, lw_ptr, k_ptr, v_ptr, kk_ptr, a_ptr, y_ptr,
        reset_ptr, len_ptr,
        T, H,
        N: tl.constexpr, BI: tl.constexpr,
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
            r = tl.load(r_ptr + off + n_idx).to(tl.float32)
            kk = tl.load(kk_ptr + off + n_idx).to(tl.float32)
            k = tl.load(k_ptr + off + n_idx).to(tl.float32)
            a = tl.load(a_ptr + off + n_idx).to(tl.float32)
            lw_i = tl.load(lw_ptr + off + i_idx).to(tl.float32)
            v_i = tl.load(v_ptr + off + i_idx).to(tl.float32)
            rst = tl.load(reset_ptr + b * T + t).to(tl.float32)
            S = S * (1.0 - rst)
            d_i = tl.exp(lw_i)
            bvec = kk * a
            dot = tl.sum(S * kk[None, :], axis=1)
            S = S * d_i[:, None] - dot[:, None] * bvec[None, :] + v_i[:, None] * k[None, :]
            yv = tl.sum(S * r[None, :], axis=1)
            tl.store(y_ptr + off + i_idx, yv)


def triton_wkv7_recur_fwd(r, lw, k, v, kk, a, reset, lengths, BI=16, num_warps=4):
    """Row-parallel token recurrence forward for RWKV-7.

    Inputs are contiguous fp32 (B,T,H,N) tensors (r,lw,k,v,kk,a); reset is
    (B,T) integer/bool marking document starts; lengths is (B,) real token
    counts (tokens beyond length are treated as padded and left unwritten).
    Returns y (B,T,H,N) float32.
    """
    if not triton_available():
        return None
    B, T, H, N = r.shape
    assert N % BI == 0
    y = torch.zeros_like(r)
    rst = reset.to(torch.float32).contiguous()
    lens = lengths.to(torch.int32).contiguous()
    grid = (B * H * (N // BI),)
    _wkv7_recur_fwd_kernel[grid](
        r, lw, k, v, kk, a, y, rst, lens,
        T, H, N=N, BI=BI, num_warps=num_warps,
    )
    return y
