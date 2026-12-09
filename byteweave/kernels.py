"""Custom zero-Python-overhead Triton kernels for ByteWeave & ByteWeave-H2.

Carbon-audited & GB10-optimized kernel suite (ALL zero-graph-break / compile-safe):
1. `triton_varlen_conv4_silu`: Static-grid varlen 4-tap depthwise causal conv1d + SiLU (Fwd + Exact Bwd).
   Replaces `fla_conv1d` to eliminate BOTH the `torch.compile` freed-memory crash AND 19 syncs / graph breaks!
2. `triton_moe_combine_top2`: Zero-atomic coalesced Top-2 MoE unpermute + FP32 weighted reduce (Fwd + Exact Bwd).
   Eliminates 2.85M random BF16 `atomicAdd`s per micro-batch across GB10's 273 GB/s LPDDR5X!
3. `safe_grouped_mm`: Blackwell (`sm_121`) PyTorch #172439 guard zeroing `dW` for zero-token experts.
4. `triton_flat_ema`: 2-level parallel chunked EMA scan (Fwd + Exact 2-level Bwd, zero cross-seq bleed).
5. `triton_causal_chunk_plan`: Single-launch strictly-causal chunk planner (max_chunk_len + EOS flush).
6. `fast_byte_ce_zloss`: L2-resident 32K tiled `torch.compile` byte LM head + CE + z-loss.
"""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


# ======================================================================================
# 1. Static-Grid Varlen 4-Tap Depthwise Causal Conv1d + SiLU (Forward + Exact Backward)
#    Zero chunk_indices, zero CPU syncs, zero Dynamo graph breaks, single SRAM tile load!
# ======================================================================================

if HAS_TRITON:
    @triton.jit
    def _varlen_conv4_silu_fwd_kernel(
        X_ptr, W_ptr, S_ptr, Y_ptr,
        T, C,
        stride_xt, stride_xc,
        stride_wc, stride_wk,
        BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        w0 = tl.load(W_ptr + offs_c * stride_wc + 0 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + offs_c * stride_wc + 1 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + offs_c * stride_wc + 2 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + offs_c * stride_wc + 3 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)

        t_start = pid_t * BLOCK_T
        # Preload 3-step history before t_start (only valid within same sequence!)
        x_m3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        x_m2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        x_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        if t_start < T:
            s0 = tl.load(S_ptr + t_start)
            if t_start - 3 >= s0:
                x_m3 = tl.load(X_ptr + (t_start - 3) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)
            if t_start - 2 >= s0:
                x_m2 = tl.load(X_ptr + (t_start - 2) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)
            if t_start - 1 >= s0:
                x_m1 = tl.load(X_ptr + (t_start - 1) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)

        for i in range(BLOCK_T):
            t = t_start + i
            if t < T:
                st = tl.load(S_ptr + t)
                # Reset history registers whenever a new sequence begins at t!
                if t == st:
                    x_m3 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    x_m2 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    x_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                x0 = tl.load(X_ptr + t * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)
                pre = w0 * x_m3 + w1 * x_m2 + w2 * x_m1 + w3 * x0
                y = pre * tl.sigmoid(pre)
                tl.store(Y_ptr + t * stride_xt + offs_c * stride_xc, y.to(tl.bfloat16), mask=mask_c)
                x_m3 = x_m2
                x_m2 = x_m1
                x_m1 = x0

    @triton.jit
    def _varlen_conv4_silu_bwd_kernel(
        X_ptr, W_ptr, S_ptr, DY_ptr, DX_ptr, DW_part_ptr,
        T, C,
        stride_xt, stride_xc,
        stride_wc, stride_wk,
        stride_dwt, stride_dwc, stride_dwk,
        BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        # Compute exact dpre[t] = dy[t] * dsilu(pre[t]) for t in [t_start..t_start+BLOCK_T+3),
        # accumulate local dW[0..3] over [t_start..t_start+BLOCK_T), and write exact dx[t] in ONE pass!
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        w0 = tl.load(W_ptr + offs_c * stride_wc + 0 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + offs_c * stride_wc + 1 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + offs_c * stride_wc + 2 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + offs_c * stride_wc + 3 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)

        t_start = pid_t * BLOCK_T
        x_m3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        x_m2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        x_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        if t_start < T:
            s0 = tl.load(S_ptr + t_start)
            if t_start - 3 >= s0:
                x_m3 = tl.load(X_ptr + (t_start - 3) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)
            if t_start - 2 >= s0:
                x_m2 = tl.load(X_ptr + (t_start - 2) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)
            if t_start - 1 >= s0:
                x_m1 = tl.load(X_ptr + (t_start - 1) * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        # Rolling dx accumulators for t-3, t-2, t-1, t:
        # We process i = 0 .. BLOCK_T + 2; at step i (time t = t_start + i):
        #   dpre(t) contributes:
        #     w3 * dpre(t) -> dx[t]
        #     w2 * dpre(t) -> dx[t-1] (only if t - 1 >= st)
        #     w1 * dpre(t) -> dx[t-2] (only if t - 2 >= st)
        #     w0 * dpre(t) -> dx[t-3] (only if t - 3 >= st)
        #   When i >= 3, dx[t - 3] has received ALL 4 contributions -> store dx[t - 3]!
        dx_m3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dx_m2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dx_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for i in range(BLOCK_T + 3):
            t = t_start + i
            if t < T:
                st = tl.load(S_ptr + t)
                if t == st:
                    x_m3 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    x_m2 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    x_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                x0 = tl.load(X_ptr + t * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)
                dy = tl.load(DY_ptr + t * stride_xt + offs_c * stride_xc, mask=mask_c, other=0.0).to(tl.float32)
                pre = w0 * x_m3 + w1 * x_m2 + w2 * x_m1 + w3 * x0
                sig = tl.sigmoid(pre)
                dpre = dy * (sig * (1.0 + pre * (1.0 - sig)))

                if i < BLOCK_T:
                    dw0 += dpre * x_m3
                    dw1 += dpre * x_m2
                    dw2 += dpre * x_m1
                    dw3 += dpre * x0

                # Backprop dpre(t) into valid past positions within the same sequence
                if t - 3 >= st:
                    dx_m3 += w0 * dpre
                if t - 2 >= st:
                    dx_m2 += w1 * dpre
                if t - 1 >= st:
                    dx_m1 += w2 * dpre
                dx_cur = w3 * dpre

                x_m3 = x_m2
                x_m2 = x_m1
                x_m1 = x0
            else:
                dx_cur = tl.zeros([BLOCK_C], dtype=tl.float32)

            if i >= 3:
                t_out = t - 3
                if t_out < T:
                    tl.store(DX_ptr + t_out * stride_xt + offs_c * stride_xc, dx_m3.to(tl.bfloat16), mask=mask_c)
            dx_m3 = dx_m2
            dx_m2 = dx_m1
            dx_m1 = dx_cur

        base_dw = DW_part_ptr + pid_t * stride_dwt + offs_c * stride_dwc
        tl.store(base_dw + 0 * stride_dwk, dw0, mask=mask_c)
        tl.store(base_dw + 1 * stride_dwk, dw1, mask=mask_c)
        tl.store(base_dw + 2 * stride_dwk, dw2, mask=mask_c)
        tl.store(base_dw + 3 * stride_dwk, dw3, mask=mask_c)


@torch.library.custom_op("pixel2b::varlen_conv4_silu_fwd", mutates_args=())
def _conv4_silu_fwd_op(x: torch.Tensor, w: torch.Tensor, seq_start: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    w_c = w.contiguous()
    s_c = seq_start.to(torch.int32).contiguous()
    T, C = x_c.shape
    y = torch.empty_like(x_c)
    BT, BC = 128, 64
    grid = (triton.cdiv(T, BT), triton.cdiv(C, BC))
    _varlen_conv4_silu_fwd_kernel[grid](
        x_c, w_c, s_c, y, T, C,
        x_c.stride(0), x_c.stride(1), w_c.stride(0), w_c.stride(1),
        BLOCK_T=BT, BLOCK_C=BC, num_warps=4,
    )
    return y


@_conv4_silu_fwd_op.register_fake
def _conv4_silu_fwd_fake(x: torch.Tensor, w: torch.Tensor, seq_start: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("pixel2b::varlen_conv4_silu_bwd", mutates_args=())
def _conv4_silu_bwd_op(
    x: torch.Tensor, w: torch.Tensor, seq_start: torch.Tensor, dy: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    w_c = w.contiguous()
    s_c = seq_start.to(torch.int32).contiguous()
    dy_c = dy.contiguous()
    T, C = x_c.shape
    BT, BC = 128, 64
    n_t = triton.cdiv(T, BT)
    dx = torch.empty_like(x_c)
    dw_part = torch.empty((n_t, C, 4), device=x_c.device, dtype=torch.float32)
    grid = (n_t, triton.cdiv(C, BC))
    _varlen_conv4_silu_bwd_kernel[grid](
        x_c, w_c, s_c, dy_c, dx, dw_part, T, C,
        x_c.stride(0), x_c.stride(1), w_c.stride(0), w_c.stride(1),
        dw_part.stride(0), dw_part.stride(1), dw_part.stride(2),
        BLOCK_T=BT, BLOCK_C=BC, num_warps=4,
    )
    return dx, dw_part.sum(dim=0).to(w.dtype)


@_conv4_silu_bwd_op.register_fake
def _conv4_silu_bwd_fake(
    x: torch.Tensor, w: torch.Tensor, seq_start: torch.Tensor, dy: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(w)


def _conv4_setup_context(ctx, inputs, output):
    x, w, seq_start = inputs
    ctx.save_for_backward(x, w, seq_start)


def _conv4_backward(ctx, dy):
    x, w, seq_start = ctx.saved_tensors
    dx, dw = _conv4_silu_bwd_op(x, w, seq_start, dy)
    return dx, dw, None


_conv4_silu_fwd_op.register_autograd(_conv4_backward, setup_context=_conv4_setup_context)


def triton_varlen_conv4_silu(x: torch.Tensor, weight: torch.Tensor, seq_start: torch.Tensor) -> torch.Tensor:
    """Zero-graph-break varlen 4-tap depthwise causal conv1d + SiLU (CUDA Triton + exact CPU fallback)."""
    if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and weight.size(1) == 4:
        return _conv4_silu_fwd_op(x, weight, seq_start)
    # Exact CPU / generic fallback
    T, C = x.shape
    pos = torch.arange(T, device=x.device, dtype=torch.int64) - seq_start.long()
    v1 = (pos >= 1).unsqueeze(-1)
    v2 = (pos >= 2).unsqueeze(-1)
    v3 = (pos >= 3).unsqueeze(-1)
    x1 = torch.where(v1, torch.roll(x, 1, 0), 0.0)
    x2 = torch.where(v2, torch.roll(x, 2, 0), 0.0)
    x3 = torch.where(v3, torch.roll(x, 3, 0), 0.0)
    pre = (
        x3.float() * weight[:, 0].float()
        + x2.float() * weight[:, 1].float()
        + x1.float() * weight[:, 2].float()
        + x.float() * weight[:, 3].float()
    )
    return F.silu(pre).to(x.dtype)


# ======================================================================================
# 2. Zero-Atomic Coalesced Top-2 MoE Combine (Forward + Exact Zero-Atomic Backward)
#    Eliminates 2.85M random BF16 atomicAdds/micro-batch across GB10's LPDDR5X!
# ======================================================================================

if HAS_TRITON:
    @triton.jit
    def _moe_combine_top2_fwd_kernel(
        YP_ptr, INV_ptr, W_ptr, OUT_ptr,
        T, D,
        stride_yt, stride_yd,
        stride_wt, stride_wk,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_t >= T:
            return
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        idx0 = tl.load(INV_ptr + pid_t * 2 + 0)
        idx1 = tl.load(INV_ptr + pid_t * 2 + 1)
        w0 = tl.load(W_ptr + pid_t * stride_wt + 0 * stride_wk).to(tl.float32)
        w1 = tl.load(W_ptr + pid_t * stride_wt + 1 * stride_wk).to(tl.float32)

        y0 = tl.load(YP_ptr + idx0 * stride_yt + offs_d * stride_yd, mask=mask_d, other=0.0).to(tl.float32)
        y1 = tl.load(YP_ptr + idx1 * stride_yt + offs_d * stride_yd, mask=mask_d, other=0.0).to(tl.float32)
        out = w0 * y0 + w1 * y1
        tl.store(OUT_ptr + pid_t * stride_yt + offs_d * stride_yd, out.to(tl.bfloat16), mask=mask_d)

    @triton.jit
    def _moe_combine_top2_bwd_kernel(
        DOUT_ptr, YP_ptr, INV_ptr, W_ptr, DYP_ptr, DW_part_ptr,
        T, D,
        stride_yt, stride_yd,
        stride_wt, stride_wk,
        stride_dwd, stride_dwt, stride_dwk,
        BLOCK_D: tl.constexpr,
    ):
        # Zero-atomic backward: each slot idx0=inv[2t], idx1=inv[2t+1] is a unique bijection,
        # so writing DYP[idx0] and DYP[idx1] has ZERO collisions and ZERO atomics!
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_t >= T:
            return
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        idx0 = tl.load(INV_ptr + pid_t * 2 + 0)
        idx1 = tl.load(INV_ptr + pid_t * 2 + 1)
        w0 = tl.load(W_ptr + pid_t * stride_wt + 0 * stride_wk).to(tl.float32)
        w1 = tl.load(W_ptr + pid_t * stride_wt + 1 * stride_wk).to(tl.float32)

        dout = tl.load(DOUT_ptr + pid_t * stride_yt + offs_d * stride_yd, mask=mask_d, other=0.0).to(tl.float32)
        y0 = tl.load(YP_ptr + idx0 * stride_yt + offs_d * stride_yd, mask=mask_d, other=0.0).to(tl.float32)
        y1 = tl.load(YP_ptr + idx1 * stride_yt + offs_d * stride_yd, mask=mask_d, other=0.0).to(tl.float32)

        tl.store(DYP_ptr + idx0 * stride_yt + offs_d * stride_yd, (w0 * dout).to(tl.bfloat16), mask=mask_d)
        tl.store(DYP_ptr + idx1 * stride_yt + offs_d * stride_yd, (w1 * dout).to(tl.bfloat16), mask=mask_d)

        dw0 = tl.sum(dout * y0, axis=0)
        dw1 = tl.sum(dout * y1, axis=0)
        tl.store(DW_part_ptr + pid_d * stride_dwd + pid_t * stride_dwt + 0 * stride_dwk, dw0)
        tl.store(DW_part_ptr + pid_d * stride_dwd + pid_t * stride_dwt + 1 * stride_dwk, dw1)


@torch.library.custom_op("pixel2b::moe_combine_top2_fwd", mutates_args=())
def _moe_combine_top2_fwd_op(y_perm: torch.Tensor, inv_order: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
    yp = y_perm.contiguous()
    inv = inv_order.to(torch.int32).contiguous()
    w = top_w.contiguous()
    T = w.size(0)
    D = yp.size(1)
    out = torch.empty((T, D), device=yp.device, dtype=yp.dtype)
    BD = 256 if D >= 256 else 128
    grid = (T, triton.cdiv(D, BD))
    _moe_combine_top2_fwd_kernel[grid](
        yp, inv, w, out, T, D,
        yp.stride(0), yp.stride(1), w.stride(0), w.stride(1),
        BLOCK_D=BD, num_warps=4,
    )
    return out


@_moe_combine_top2_fwd_op.register_fake
def _moe_combine_top2_fwd_fake(y_perm: torch.Tensor, inv_order: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
    return torch.empty((top_w.size(0), y_perm.size(1)), device=y_perm.device, dtype=y_perm.dtype)


@torch.library.custom_op("pixel2b::moe_combine_top2_bwd", mutates_args=())
def _moe_combine_top2_bwd_op(
    dout: torch.Tensor, y_perm: torch.Tensor, inv_order: torch.Tensor, top_w: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    do = dout.contiguous()
    yp = y_perm.contiguous()
    inv = inv_order.to(torch.int32).contiguous()
    w = top_w.contiguous()
    T = w.size(0)
    D = yp.size(1)
    BD = 256 if D >= 256 else 128
    n_d = triton.cdiv(D, BD)
    dyp = torch.empty_like(yp)
    dw_part = torch.empty((n_d, T, 2), device=yp.device, dtype=torch.float32)
    grid = (T, n_d)
    _moe_combine_top2_bwd_kernel[grid](
        do, yp, inv, w, dyp, dw_part, T, D,
        yp.stride(0), yp.stride(1), w.stride(0), w.stride(1),
        dw_part.stride(0), dw_part.stride(1), dw_part.stride(2),
        BLOCK_D=BD, num_warps=4,
    )
    return dyp, dw_part.sum(dim=0).to(top_w.dtype)


@_moe_combine_top2_bwd_op.register_fake
def _moe_combine_top2_bwd_fake(
    dout: torch.Tensor, y_perm: torch.Tensor, inv_order: torch.Tensor, top_w: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(y_perm), torch.empty_like(top_w)


def _moe_combine_setup_context(ctx, inputs, output):
    y_perm, inv_order, top_w = inputs
    ctx.save_for_backward(y_perm, inv_order, top_w)


def _moe_combine_backward(ctx, dout):
    y_perm, inv_order, top_w = ctx.saved_tensors
    dyp, dw = _moe_combine_top2_bwd_op(dout, y_perm, inv_order, top_w)
    return dyp, None, dw


_moe_combine_top2_fwd_op.register_autograd(_moe_combine_backward, setup_context=_moe_combine_setup_context)


def triton_moe_combine_top2(y_perm: torch.Tensor, order: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
    """Zero-atomic coalesced Top-2 MoE unpermute + weighted combine (Fwd + Bwd)."""
    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    if HAS_TRITON and y_perm.is_cuda and y_perm.dtype == torch.bfloat16 and top_w.size(1) == 2:
        return _moe_combine_top2_fwd_op(y_perm, inv_order, top_w)
    T, K = top_w.shape
    D = y_perm.size(1)
    return (y_perm[inv_order.long()].view(T, K, D).float() * top_w.float().unsqueeze(-1)).sum(dim=1).to(y_perm.dtype)


# ======================================================================================
# 3. Blackwell (sm_121) Zero-Token-Expert Safe torch._grouped_mm (PyTorch #172439 fix!)
# ======================================================================================

class _SafeGroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, zero_mask: torch.Tensor):
        # x: (M, K), w: (E, N, K) -> y = grouped_mm(x, w.transpose(1, 2), offs) : (M, N)
        ctx.save_for_backward(x, w, offs, zero_mask)
        return torch._grouped_mm(x, w.transpose(1, 2), offs=offs)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w, offs, zero_mask = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch._grouped_mm(dy_c, w, offs=offs)
        # dW[e] = dy_e^T @ x_e : (E, N, K)
        dw = torch._grouped_mm(dy_c.transpose(0, 1), x, offs=offs)
        # PyTorch #172439 Blackwell guard: explicitly zero dW for zero-token experts!
        dw = torch.where(zero_mask.view(-1, 1, 1), torch.zeros_like(dw), dw)
        return dx, dw, None, None


def safe_grouped_mm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, zero_mask: torch.Tensor) -> torch.Tensor:
    return _SafeGroupedMM.apply(x, w, offs, zero_mask)


# ======================================================================================
# 4. 2-Level Parallel Chunked Triton EMA Scan (Forward + Exact 2-Level Backward)
# ======================================================================================

if HAS_TRITON:
    @triton.jit
    def _flat_ema_fwd_p1(
        X_ptr, P_ptr, H_ptr, CA_ptr, CH_ptr,
        N, D,
        stride_xn, stride_xd,
        stride_cn, stride_cd,
        CHUNK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        t_start = pid_c * CHUNK_T

        h = tl.zeros([BLOCK_D], dtype=tl.float32)
        a_prod = 1.0
        for i in range(CHUNK_T):
            t = t_start + i
            if t < N:
                p = tl.load(P_ptr + t).to(tl.float32)
                a = 1.0 - p
                x = tl.load(X_ptr + t * stride_xn + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
                h = a * h + p * x
                a_prod = a_prod * a
                tl.store(H_ptr + t * stride_xn + offs_d * stride_xd, h.to(tl.bfloat16), mask=mask_d)
        if pid_d == 0:
            tl.store(CA_ptr + pid_c, a_prod)
        tl.store(CH_ptr + pid_c * stride_cn + offs_d * stride_cd, h, mask=mask_d)

    @triton.jit
    def _flat_ema_fwd_p2(
        P_ptr, H_ptr, PRE_ptr,
        N, D,
        stride_xn, stride_xd,
        stride_cn, stride_cd,
        CHUNK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_c == 0:
            return
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        t_start = pid_c * CHUNK_T

        pre = tl.load(PRE_ptr + pid_c * stride_cn + offs_d * stride_cd, mask=mask_d, other=0.0).to(tl.float32)
        a_prod = 1.0
        for i in range(CHUNK_T):
            t = t_start + i
            if t < N:
                p = tl.load(P_ptr + t).to(tl.float32)
                a_prod = a_prod * (1.0 - p)
                if a_prod > 1e-12:
                    h_loc = tl.load(H_ptr + t * stride_xn + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
                    tl.store(H_ptr + t * stride_xn + offs_d * stride_xd, (h_loc + a_prod * pre).to(tl.bfloat16), mask=mask_d)

    @triton.jit
    def _flat_ema_bwd_p1(
        DH_ptr, P_ptr, GLOC_ptr, RA_ptr, RG_ptr,
        N, D,
        stride_xn, stride_xd,
        stride_cn, stride_cd,
        CHUNK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        t_start = pid_c * CHUNK_T

        g = tl.zeros([BLOCK_D], dtype=tl.float32)
        p_next = 1.0
        a_prod = 1.0
        for inv_i in range(CHUNK_T):
            i = CHUNK_T - 1 - inv_i
            t = t_start + i
            if t < N:
                dh = tl.load(DH_ptr + t * stride_xn + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
                p_t = tl.load(P_ptr + t).to(tl.float32)
                g = dh + (1.0 - p_next) * g
                tl.store(GLOC_ptr + t * stride_xn + offs_d * stride_xd, g.to(tl.bfloat16), mask=mask_d)
                a_prod = a_prod * (1.0 - p_t)
                p_next = p_t
        carry = (1.0 - p_next) * g
        if pid_d == 0:
            tl.store(RA_ptr + pid_c, a_prod)
        tl.store(RG_ptr + pid_c * stride_cn + offs_d * stride_cd, carry, mask=mask_d)

    @triton.jit
    def _flat_ema_bwd_p2(
        X_ptr, H_ptr, P_ptr, GLOC_ptr, SUF_ptr, DX_ptr, DP_part_ptr,
        N, D,
        stride_xn, stride_xd,
        stride_cn, stride_cd,
        stride_dpd, stride_dpn,
        CHUNK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        t_start = pid_c * CHUNK_T

        suf = tl.load(SUF_ptr + pid_c * stride_cn + offs_d * stride_cd, mask=mask_d, other=0.0).to(tl.float32)
        a_suf = 1.0
        for inv_i in range(CHUNK_T):
            i = CHUNK_T - 1 - inv_i
            t = t_start + i
            if t < N:
                p_t = tl.load(P_ptr + t).to(tl.float32)
                g_loc = tl.load(GLOC_ptr + t * stride_xn + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
                g = g_loc + a_suf * suf
                x_t = tl.load(X_ptr + t * stride_xn + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
                has_prev = t > 0
                prev_off = tl.where(has_prev, (t - 1) * stride_xn, 0)
                h_prev = tl.where(
                    has_prev,
                    tl.load(H_ptr + prev_off + offs_d * stride_xd, mask=mask_d & has_prev, other=0.0).to(tl.float32),
                    0.0,
                )
                dx_t = p_t * g
                tl.store(DX_ptr + t * stride_xn + offs_d * stride_xd, dx_t.to(tl.bfloat16), mask=mask_d)
                dp_val = tl.sum(g * (x_t - h_prev), axis=0)
                tl.store(DP_part_ptr + pid_d * stride_dpd + t * stride_dpn, dp_val)
                a_suf = a_suf * (1.0 - p_t)

    @triton.jit
    def _prefix_carry_kernel(CA_ptr, CH_ptr, PRE_ptr, n_chunks, D, stride_cn, stride_cd, BLOCK_D: tl.constexpr):
        pid_d = tl.program_id(0)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        cur = tl.zeros([BLOCK_D], dtype=tl.float32)
        tl.store(PRE_ptr + 0 * stride_cn + offs_d * stride_cd, cur, mask=mask_d)
        for c in range(1, n_chunks):
            a = tl.load(CA_ptr + (c - 1)).to(tl.float32)
            ch = tl.load(CH_ptr + (c - 1) * stride_cn + offs_d * stride_cd, mask=mask_d, other=0.0).to(tl.float32)
            cur = a * cur + ch
            tl.store(PRE_ptr + c * stride_cn + offs_d * stride_cd, cur, mask=mask_d)

    @triton.jit
    def _suffix_carry_kernel(RA_ptr, RG_ptr, SUF_ptr, n_chunks, D, stride_cn, stride_cd, BLOCK_D: tl.constexpr):
        pid_d = tl.program_id(0)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        cur = tl.zeros([BLOCK_D], dtype=tl.float32)
        tl.store(SUF_ptr + (n_chunks - 1) * stride_cn + offs_d * stride_cd, cur, mask=mask_d)
        for inv_c in range(1, n_chunks):
            c = n_chunks - 1 - inv_c
            a = tl.load(RA_ptr + (c + 1)).to(tl.float32)
            rg = tl.load(RG_ptr + (c + 1) * stride_cn + offs_d * stride_cd, mask=mask_d, other=0.0).to(tl.float32)
            cur = a * cur + rg
            tl.store(SUF_ptr + c * stride_cn + offs_d * stride_cd, cur, mask=mask_d)

    # ==================================================================================
    # 5. Single-Launch Triton Strictly-Causal Chunk Planner
    # ==================================================================================
    @triton.jit
    def _causal_chunk_plan_kernel(
        B_RAW_ptr, EOS_MASK_ptr, PAD_MASK_ptr, CU_IN_ptr,
        B_OUT_ptr, POS_OUT_ptr, LOC_CID_ptr, COUNTS_ptr,
        n_seqs, max_chunk_len, max_pos_emb,
        has_eos_flush: tl.constexpr, has_pad_mask: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= n_seqs:
            return
        start = tl.load(CU_IN_ptr + pid)
        end = tl.load(CU_IN_ptr + pid + 1)
        run_len = 0
        cid = -1
        prev_was_eos = 0
        for t in range(start, end):
            raw_b = tl.load(B_RAW_ptr + t)
            is_pad = (tl.load(PAD_MASK_ptr + t) != 0) if has_pad_mask else False
            is_first = 1 if (t == start) else 0
            # Never spawn forced max_chunk_len or after-EOS boundaries inside right-padded PAD tails (Carbon P0 D-1)
            hit_max = 1 if ((run_len >= max_chunk_len) and (not is_pad)) else 0
            force_after_eos = (prev_was_eos if (not is_pad) else 0) if has_eos_flush else 0
            b_now = 1 if ((raw_b != 0) or (is_first != 0) or (hit_max != 0) or (force_after_eos != 0)) else 0
            if b_now != 0:
                cid += 1
                run_len = 1
                pos = 0
            else:
                pos = run_len if run_len < max_pos_emb else (max_pos_emb - 1)
                run_len += 1
            tl.store(B_OUT_ptr + t, b_now.to(tl.uint8))
            tl.store(POS_OUT_ptr + t, pos.to(tl.int32))
            tl.store(LOC_CID_ptr + t, cid.to(tl.int32))
            if has_eos_flush:
                prev_was_eos = 1 if ((tl.load(EOS_MASK_ptr + t) != 0) and (not is_pad)) else 0
        tl.store(COUNTS_ptr + pid, (cid + 1).to(tl.int32))


def _flat_ema_pytorch_ref(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    N, D = x.shape
    pf = p.float()
    xf = x.float()
    hs = []
    cur = torch.zeros(D, device=x.device, dtype=torch.float32)
    for t in range(N):
        pt = pf[t]
        cur = (1.0 - pt) * cur + pt * xf[t]
        hs.append(cur)
    return torch.stack(hs, dim=0).to(x.dtype)


class _TritonFlatEMA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, p: torch.Tensor):
        x = x.contiguous()
        p = p.float().contiguous()
        N, D = x.shape
        CHUNK_T = 256
        n_c = triton.cdiv(N, CHUNK_T)
        BD = 128 if D >= 128 else 64
        n_d = triton.cdiv(D, BD)

        h = torch.empty_like(x)
        ca = torch.empty((n_c,), device=x.device, dtype=torch.float32)
        ch = torch.empty((n_c, D), device=x.device, dtype=torch.float32)
        pre = torch.empty((n_c, D), device=x.device, dtype=torch.float32)

        _flat_ema_fwd_p1[(n_c, n_d)](
            x, p, h, ca, ch, N, D,
            x.stride(0), x.stride(1), ch.stride(0), ch.stride(1),
            CHUNK_T=CHUNK_T, BLOCK_D=BD, num_warps=4,
        )
        _prefix_carry_kernel[(n_d,)](
            ca, ch, pre, n_c, D, ch.stride(0), ch.stride(1),
            BLOCK_D=BD, num_warps=4,
        )
        _flat_ema_fwd_p2[(n_c, n_d)](
            p, h, pre, N, D,
            x.stride(0), x.stride(1), pre.stride(0), pre.stride(1),
            CHUNK_T=CHUNK_T, BLOCK_D=BD, num_warps=4,
        )
        ctx.save_for_backward(x, h, p)
        ctx.CHUNK_T = CHUNK_T
        ctx.BD = BD
        return h

    @staticmethod
    def backward(ctx, dh: torch.Tensor):
        x, h, p = ctx.saved_tensors
        dh = dh.contiguous()
        N, D = x.shape
        CHUNK_T = ctx.CHUNK_T
        BD = ctx.BD
        n_c = triton.cdiv(N, CHUNK_T)
        n_d = triton.cdiv(D, BD)

        gloc = torch.empty_like(x)
        ra = torch.empty((n_c,), device=x.device, dtype=torch.float32)
        rg = torch.empty((n_c, D), device=x.device, dtype=torch.float32)
        suf = torch.empty((n_c, D), device=x.device, dtype=torch.float32)
        dx = torch.empty_like(x)
        dp_part = torch.empty((n_d, N), device=x.device, dtype=torch.float32)

        _flat_ema_bwd_p1[(n_c, n_d)](
            dh, p, gloc, ra, rg, N, D,
            dh.stride(0), dh.stride(1), rg.stride(0), rg.stride(1),
            CHUNK_T=CHUNK_T, BLOCK_D=BD, num_warps=4,
        )
        _suffix_carry_kernel[(n_d,)](
            ra, rg, suf, n_c, D, rg.stride(0), rg.stride(1),
            BLOCK_D=BD, num_warps=4,
        )
        _flat_ema_bwd_p2[(n_c, n_d)](
            x, h, p, gloc, suf, dx, dp_part, N, D,
            x.stride(0), x.stride(1), suf.stride(0), suf.stride(1),
            dp_part.stride(0), dp_part.stride(1),
            CHUNK_T=CHUNK_T, BLOCK_D=BD, num_warps=4,
        )
        return dx, dp_part.sum(dim=0)


def triton_flat_ema(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16:
        return _TritonFlatEMA.apply(x, p)
    return _flat_ema_pytorch_ref(x, p)


@torch.no_grad()
def triton_causal_chunk_plan(
    b_raw: torch.Tensor,
    cu_seqlens_in: torch.Tensor,
    max_chunk_len: int = 32,
    max_pos_emb: int = 16,
    eos_mask: Optional[torch.Tensor] = None,
    pad_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N = b_raw.numel()
    n_seqs = cu_seqlens_in.numel() - 1
    b_u8 = b_raw.to(torch.uint8).contiguous()
    cu_i32 = cu_seqlens_in.to(torch.int32).contiguous()

    if HAS_TRITON and b_u8.is_cuda:
        b_out = torch.empty((N,), device=b_u8.device, dtype=torch.uint8)
        pos_out = torch.empty((N,), device=b_u8.device, dtype=torch.int32)
        loc_cid = torch.empty((N,), device=b_u8.device, dtype=torch.int32)
        counts = torch.empty((n_seqs,), device=b_u8.device, dtype=torch.int32)
        has_eos = eos_mask is not None
        has_pad = pad_mask is not None
        eos_u8 = eos_mask.to(torch.uint8).contiguous() if has_eos else b_u8
        pad_u8 = pad_mask.to(torch.uint8).contiguous() if has_pad else b_u8
        _causal_chunk_plan_kernel[(n_seqs,)](
            b_u8, eos_u8, pad_u8, cu_i32,
            b_out, pos_out, loc_cid, counts,
            n_seqs, int(max_chunk_len), int(max_pos_emb),
            has_eos_flush=has_eos,
            has_pad_mask=has_pad,
            num_warps=1,
        )
        return b_out.bool(), pos_out, loc_cid, counts

    b_list = b_u8.cpu().tolist()
    cu_list = cu_i32.cpu().tolist()
    eos_list = eos_mask.to(torch.uint8).cpu().tolist() if eos_mask is not None else None
    pad_list = pad_mask.to(torch.uint8).cpu().tolist() if pad_mask is not None else None
    b_out = [False] * N
    pos_out = [0] * N
    loc_cid = [0] * N
    counts = [0] * n_seqs
    for s in range(n_seqs):
        st, ed = cu_list[s], cu_list[s + 1]
        run_len = 0
        cid = -1
        prev_eos = False
        for t in range(st, ed):
            is_pad = bool(pad_list[t]) if pad_list is not None else False
            b_now = bool(b_list[t]) or (t == st) or ((run_len >= max_chunk_len) and not is_pad) or (prev_eos and not is_pad)
            if b_now:
                cid += 1
                run_len = 1
                pos = 0
            else:
                pos = min(run_len, max_pos_emb - 1)
                run_len += 1
            b_out[t] = b_now
            pos_out[t] = pos
            loc_cid[t] = cid
            prev_eos = (bool(eos_list[t]) and not is_pad) if eos_list is not None else False
        counts[s] = cid + 1
    dev = b_raw.device
    return (
        torch.tensor(b_out, device=dev, dtype=torch.bool),
        torch.tensor(pos_out, device=dev, dtype=torch.int32),
        torch.tensor(loc_cid, device=dev, dtype=torch.int32),
        torch.tensor(counts, device=dev, dtype=torch.int32),
    )


# ======================================================================================
# 6. L2-Resident 32K Tiled Byte LM Head + Cross-Entropy + Z-Loss (Saves ~550 MB LPDDR5X)
# ======================================================================================

def _tile_ce_zloss_unmasked(h_tile: torch.Tensor, w: torch.Tensor, y_tile: torch.Tensor, z_coef: float):
    logits = F.linear(h_tile, w).float()
    lse = torch.logsumexp(logits, dim=-1)
    nll = lse - logits.gather(-1, y_tile.unsqueeze(-1)).squeeze(-1)
    ce_sum = nll.sum()
    if z_coef > 0.0:
        z_sum = lse.pow(2).sum()
        return ce_sum + z_coef * z_sum, ce_sum.detach()
    return ce_sum, ce_sum.detach()


def _tile_ce_zloss_masked(
    h_tile: torch.Tensor,
    w: torch.Tensor,
    y_tile: torch.Tensor,
    z_coef: float,
    ignore_index: int,
    extra_ignore_index: int,
):
    logits = F.linear(h_tile, w).float()
    valid = (y_tile != ignore_index) & (y_tile != extra_ignore_index)
    # Safe index replacement (never maps -100 -> 0 with valid=True! Fixes Carbon P0 D-1)
    y_safe = torch.where(valid, y_tile, torch.zeros_like(y_tile))
    lse = torch.logsumexp(logits, dim=-1)
    nll = lse - logits.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)
    vf = valid.float()
    ce_sum = (nll * vf).sum()
    denom = vf.sum()
    if z_coef > 0.0:
        z_sum = (lse.pow(2) * vf).sum()
        return ce_sum + z_coef * z_sum, ce_sum.detach(), denom
    return ce_sum, ce_sum.detach(), denom


_COMPILED_TILE_UNMASKED = None
_COMPILED_TILE_MASKED = None


def fast_byte_ce_zloss(
    h: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    z_loss_coef: float = 1e-4,
    ignore_index: Optional[int] = None,
    extra_ignore_index: Optional[int] = None,
    use_compile: bool = True,
    tile_size: int = 32768,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """L2-resident tiled byte CE + z-loss.

    - ignore_index=None and extra_ignore_index=None: fast unmasked pretraining path (0% overhead).
    - Otherwise: compiled masked path safely supporting SFT (-100) + PAD_BYTE simultaneously (Carbon P0 D-1).
    """
    global _COMPILED_TILE_UNMASKED, _COMPILED_TILE_MASKED
    h2 = h.reshape(-1, h.size(-1))
    y = targets.reshape(-1)
    N = h2.size(0)

    if ignore_index is None and extra_ignore_index is None:
        fn = _tile_ce_zloss_unmasked
        if use_compile and h.is_cuda:
            if _COMPILED_TILE_UNMASKED is None:
                _COMPILED_TILE_UNMASKED = torch.compile(_tile_ce_zloss_unmasked)
            fn = _COMPILED_TILE_UNMASKED
        if N <= tile_size:
            tot, ce = fn(h2, lm_weight, y, z_loss_coef)
            return tot / N, ce / N
        tot_acc = h2.new_zeros((), dtype=torch.float32)
        ce_acc = h2.new_zeros((), dtype=torch.float32)
        for i in range(0, N, tile_size):
            t_loss, t_ce = fn(h2[i : i + tile_size], lm_weight, y[i : i + tile_size], z_loss_coef)
            tot_acc = tot_acc + t_loss
            ce_acc = ce_acc + t_ce
        return tot_acc / N, ce_acc / N

    ign1 = int(ignore_index) if ignore_index is not None else int(extra_ignore_index)
    ign2 = int(extra_ignore_index) if extra_ignore_index is not None else ign1
    fn_m = _tile_ce_zloss_masked
    if use_compile and h.is_cuda:
        if _COMPILED_TILE_MASKED is None:
            _COMPILED_TILE_MASKED = torch.compile(_tile_ce_zloss_masked, dynamic=True)
        fn_m = _COMPILED_TILE_MASKED

    tot_acc = h2.new_zeros((), dtype=torch.float32)
    ce_acc = h2.new_zeros((), dtype=torch.float32)
    den_acc = h2.new_zeros((), dtype=torch.float32)
    for i in range(0, N, tile_size):
        t_loss, t_ce, t_den = fn_m(h2[i : i + tile_size], lm_weight, y[i : i + tile_size], z_loss_coef, ign1, ign2)
        tot_acc = tot_acc + t_loss
        ce_acc = ce_acc + t_ce
        den_acc = den_acc + t_den
    denom = den_acc.clamp(min=1.0)
    return tot_acc / denom, ce_acc / denom
