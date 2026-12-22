from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _plastic_sram_scan_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        ALPHA_ptr,
        ETA_ptr,
        W_ptr,
        OUT_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_ab, stride_ah, stride_at,
        stride_wb, stride_wh, stride_wi, stride_wj,
        T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):

        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_i = tl.arange(0, BLOCK_D)
        offs_j = tl.arange(0, BLOCK_D)

        w_base = W_ptr + pid_b * stride_wb + pid_h * stride_wh
        w_ptrs = w_base + offs_i[:, None] * stride_wi + offs_j[None, :] * stride_wj
        W = tl.load(w_ptrs).to(tl.float32)

        q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
        k_base = K_ptr + pid_b * stride_qb + pid_h * stride_qh
        v_base = V_ptr + pid_b * stride_qb + pid_h * stride_qh
        o_base = OUT_ptr + pid_b * stride_qb + pid_h * stride_qh
        a_base = ALPHA_ptr + pid_b * stride_ab + pid_h * stride_ah
        e_base = ETA_ptr + pid_b * stride_ab + pid_h * stride_ah

        for t in range(T):
            q = tl.load(q_base + t * stride_qt + offs_i * stride_qd).to(tl.float32)
            k = tl.load(k_base + t * stride_qt + offs_i * stride_qd).to(tl.float32)
            v = tl.load(v_base + t * stride_qt + offs_i * stride_qd).to(tl.float32)
            alpha = tl.load(a_base + t * stride_at).to(tl.float32)
            eta = tl.load(e_base + t * stride_at).to(tl.float32)

            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-12)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-12)

            W = alpha * W
            pred = tl.sum(W * k[None, :], axis=1)
            u = (v - pred) * eta
            W = W + u[:, None] * k[None, :]
            out = tl.sum(W * q[None, :], axis=1)

            tl.store(o_base + t * stride_qt + offs_i * stride_qd, out.to(OUT_ptr.dtype.element_ty))

        tl.store(w_ptrs, W.to(W_ptr.dtype.element_ty))

def plastic_sram_scan_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    eta: torch.Tensor,
    W: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:

    assert HAS_TRITON and q.is_cuda, "Hàm này chạy trên GPU NVIDIA có cài thư viện `triton`."
    B, H, T, dh = q.shape
    assert dh in (32, 64, 128), f"dh phải là lũy thừa của 2 trong (32, 64, 128), nhận được {dh}"

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    alpha = alpha.contiguous()
    eta = eta.contiguous()
    W_out = W.contiguous().clone()
    out = torch.empty_like(q)

    grid = (B, H)
    _plastic_sram_scan_fwd_kernel[grid](
        q, k, v, alpha, eta, W_out, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        alpha.stride(0), alpha.stride(1), alpha.stride(2),
        W_out.stride(0), W_out.stride(1), W_out.stride(2), W_out.stride(3),
        T=T,
        BLOCK_D=dh,
    )
    return out, W_out
