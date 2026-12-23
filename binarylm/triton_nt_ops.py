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
