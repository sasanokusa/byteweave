"""Custom zero-Python-overhead Triton kernels for ByteWeave.

Carbon & V6 kernel suite (ALL zero-graph-break / compile-safe):
1. `triton_varlen_conv4_silu`: Static-grid varlen 4-tap depthwise causal conv1d + SiLU (Fwd + Exact Bwd).
2. `triton_moe_counting_sort_top2`: 2-pass 64-expert block-histogram counting sort (eliminates `histc` +
   64-bit `argsort` + `inv_order` scatter -> 2 tiny kernels, zero host sync!).
3. `triton_moe_gather_top2`: Coalesced MoE input gather with ZERO-atomic deterministic Top-2 backward `dx`
   and ZERO saved `x`/`x_perm` activations!
4. `triton_swiglu_checkpointed`: Fused BF16 SwiGLU forward + recomputing backward (eliminates intermediate
   `silu(g)` / `sigmoid(g)` HBM allocations and cuts SwiGLU HBM IO in half).
5. `triton_moe_combine_top2`: Zero-atomic coalesced Top-2 MoE unpermute + FP32 weighted reduce (Fwd + Bwd).
6. `safe_grouped_mm`: Blackwell (`sm_120`/`sm_121`) PyTorch #172439 guard zeroing `dW` for zero-token experts.
7. `triton_flat_ema`: 2-level parallel chunked EMA scan (Fwd + Exact 2-level Bwd, zero cross-seq bleed).
8. `triton_causal_chunk_plan`: Single-launch strictly-causal chunk planner (max_chunk_len + EOS flush).
9. `fast_byte_ce_zloss`: SRAM/L2-resident `V=260` (`256+16` register subtiles) Triton Fused Linear + CE +
   z-loss autograd op — ZERO `[N, 260]` logits written to HBM in forward or backward (saves ~10 GB HBM/step).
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
    """Zero-graph-break varlen causal depthwise conv1d + SiLU (fast K=4 CUDA Triton + exact general-K fallback)."""
    K = weight.size(1)
    if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and K == 4:
        return _conv4_silu_fwd_op(x, weight, seq_start)
    T, _ = x.shape
    pos = torch.arange(T, device=x.device, dtype=torch.int64) - seq_start.long()
    pre = x.float() * weight[:, K - 1].float()
    for lag in range(1, K):
        v = (pos >= lag).unsqueeze(-1)
        x_lag = torch.where(v, torch.roll(x, lag, 0), 0.0)
        pre = pre + x_lag.float() * weight[:, K - 1 - lag].float()
    return F.silu(pre).to(x.dtype)


# ======================================================================================
# 2. MoE Fast Counting-Sort Permute, Zero-Atomic Input Gather & Checkpointed Fused SwiGLU
# ======================================================================================

if HAS_TRITON:
    @triton.jit
    def _moe_block_hist_kernel(
        IDX_ptr, BLK_CNT_ptr,
        M, E: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base = pid * BLOCK_M
        offs = base + tl.arange(0, BLOCK_M)
        mask = offs < M
        ids = tl.load(IDX_ptr + offs, mask=mask, other=-1).to(tl.int32)
        for e in range(E):
            c = tl.sum((ids == e).to(tl.int32), axis=0)
            tl.store(BLK_CNT_ptr + pid * E + e, c)

    @triton.jit
    def _moe_block_scatter_map_kernel(
        IDX_ptr, BASE_ptr, TOK_OUT_ptr, INV_OUT_ptr,
        M, E: tl.constexpr, TOP_K: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        # Disjoint per-(block, expert) base offsets -> zero cross-block atomic contention!
        pid = tl.program_id(0)
        offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = offs < M
        ids = tl.load(IDX_ptr + offs, mask=mask, other=0).to(tl.int32)
        dst = tl.atomic_add(BASE_ptr + pid * E + ids, 1, mask=mask)
        tok = offs // TOP_K
        tl.store(TOK_OUT_ptr + dst, tok.to(tl.int32), mask=mask)
        tl.store(INV_OUT_ptr + offs, dst.to(tl.int32), mask=mask)

    @triton.jit
    def _moe_gather_fwd_kernel(
        X_ptr, TOK_ptr, XP_ptr,
        M, D,
        stride_xt, stride_xd,
        stride_xpm, stride_xpd,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_m >= M:
            return
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        t = tl.load(TOK_ptr + pid_m)
        val = tl.load(X_ptr + t * stride_xt + offs_d * stride_xd, mask=mask_d, other=0.0)
        tl.store(XP_ptr + pid_m * stride_xpm + offs_d * stride_xpd, val, mask=mask_d)

    @triton.jit
    def _moe_gather_top2_bwd_kernel(
        DXP_ptr, INV_ptr, DX_ptr,
        T, D,
        stride_dxpm, stride_dxpd,
        stride_dxt, stride_dxd,
        BLOCK_D: tl.constexpr,
    ):
        # Zero-atomic deterministic sum: dx[t] = dx_perm[inv[2t]] + dx_perm[inv[2t+1]]
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_t >= T:
            return
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        idx0 = tl.load(INV_ptr + pid_t * 2 + 0)
        idx1 = tl.load(INV_ptr + pid_t * 2 + 1)
        g0 = tl.load(DXP_ptr + idx0 * stride_dxpm + offs_d * stride_dxpd, mask=mask_d, other=0.0).to(tl.float32)
        g1 = tl.load(DXP_ptr + idx1 * stride_dxpm + offs_d * stride_dxpd, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(DX_ptr + pid_t * stride_dxt + offs_d * stride_dxd, (g0 + g1).to(tl.bfloat16), mask=mask_d)

    @triton.jit
    def _swiglu_fwd_kernel(
        GU_ptr, ACT_ptr,
        M, I,
        stride_gum, stride_gui,
        stride_am, stride_ai,
        BLOCK_I: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        if pid_m >= M:
            return
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I
        g = tl.load(GU_ptr + pid_m * stride_gum + offs_i * stride_gui, mask=mask_i, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + pid_m * stride_gum + (I + offs_i) * stride_gui, mask=mask_i, other=0.0).to(tl.float32)
        act = (g * tl.sigmoid(g)) * u
        tl.store(ACT_ptr + pid_m * stride_am + offs_i * stride_ai, act.to(tl.bfloat16), mask=mask_i)

    @triton.jit
    def _swiglu_bwd_kernel(
        DACT_ptr, GU_ptr, DGU_ptr,
        M, I,
        stride_dam, stride_dai,
        stride_gum, stride_gui,
        stride_dgum, stride_dgui,
        BLOCK_I: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_i = tl.program_id(1)
        if pid_m >= M:
            return
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I
        da = tl.load(DACT_ptr + pid_m * stride_dam + offs_i * stride_dai, mask=mask_i, other=0.0).to(tl.float32)
        g = tl.load(GU_ptr + pid_m * stride_gum + offs_i * stride_gui, mask=mask_i, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + pid_m * stride_gum + (I + offs_i) * stride_gui, mask=mask_i, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        dg = da * u * dsilu
        du = da * silu_g
        tl.store(DGU_ptr + pid_m * stride_dgum + offs_i * stride_dgui, dg.to(tl.bfloat16), mask=mask_i)
        tl.store(DGU_ptr + pid_m * stride_dgum + (I + offs_i) * stride_dgui, du.to(tl.bfloat16), mask=mask_i)


@torch.no_grad()
def triton_moe_counting_sort_top2(
    flat_idx: torch.Tensor,
    n_experts: int,
    top_k: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync O(M) 2-pass Counting Sort returning (counts_i32 [E], offs_i32 [E], tok_ids_i32 [M], inv_order_i32 [M])."""
    M = flat_idx.numel()
    if HAS_TRITON and flat_idx.is_cuda and n_experts in (8, 16, 32, 64) and M > 0:
        idx_i32 = flat_idx.to(torch.int32).contiguous()
        BLOCK_M = 512
        n_blk = triton.cdiv(M, BLOCK_M)
        blk_cnt = torch.empty((n_blk, n_experts), device=flat_idx.device, dtype=torch.int32)
        _moe_block_hist_kernel[(n_blk,)](idx_i32, blk_cnt, M, E=n_experts, BLOCK_M=BLOCK_M, num_warps=4)
        counts = blk_cnt.sum(dim=0, dtype=torch.int32)
        offs = counts.cumsum(0, dtype=torch.int32)
        exp_starts = offs - counts
        blk_bases = (exp_starts.unsqueeze(0) + blk_cnt.cumsum(0, dtype=torch.int32) - blk_cnt).contiguous()
        tok_ids = torch.empty((M,), device=flat_idx.device, dtype=torch.int32)
        inv_order = torch.empty((M,), device=flat_idx.device, dtype=torch.int32)
        _moe_block_scatter_map_kernel[(n_blk,)](
            idx_i32, blk_bases, tok_ids, inv_order, M, E=n_experts, TOP_K=top_k, BLOCK_M=BLOCK_M, num_warps=4,
        )
        return counts, offs, tok_ids, inv_order

    counts_f = torch.histc(flat_idx.float(), bins=n_experts, min=0, max=n_experts - 1)
    counts = counts_f.to(torch.int32)
    offs = counts.cumsum(0).to(torch.int32)
    order = torch.argsort(flat_idx.to(torch.int32), stable=False)
    tok_ids = (order // top_k).to(torch.int32)
    inv_order = torch.empty_like(order, dtype=torch.int32)
    inv_order[order] = torch.arange(M, device=flat_idx.device, dtype=torch.int32)
    return counts, offs, tok_ids, inv_order


@torch.library.custom_op("pixel2b::moe_gather_top2_fwd", mutates_args=())
def _moe_gather_top2_fwd_op(x: torch.Tensor, tok_ids: torch.Tensor, inv_order: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    tok_c = tok_ids.to(torch.int32).contiguous()
    M = tok_c.numel()
    D = x_c.size(1)
    xp = torch.empty((M, D), device=x_c.device, dtype=x_c.dtype)
    if M == 0:
        return xp
    BD = 256 if D >= 256 else 128
    _moe_gather_fwd_kernel[(M, triton.cdiv(D, BD))](
        x_c, tok_c, xp, M, D,
        x_c.stride(0), x_c.stride(1), xp.stride(0), xp.stride(1),
        BLOCK_D=BD, num_warps=4,
    )
    return xp


@_moe_gather_top2_fwd_op.register_fake
def _moe_gather_top2_fwd_fake(x: torch.Tensor, tok_ids: torch.Tensor, inv_order: torch.Tensor) -> torch.Tensor:
    return torch.empty((tok_ids.numel(), x.size(1)), device=x.device, dtype=x.dtype)


@torch.library.custom_op("pixel2b::moe_gather_top2_bwd", mutates_args=())
def _moe_gather_top2_bwd_op(dx_perm: torch.Tensor, inv_order: torch.Tensor, n_tokens: int) -> torch.Tensor:
    dxp = dx_perm.contiguous()
    inv = inv_order.to(torch.int32).contiguous()
    D = dxp.size(1)
    dx = torch.empty((n_tokens, D), device=dxp.device, dtype=dxp.dtype)
    if n_tokens == 0:
        return dx
    BD = 256 if D >= 256 else 128
    _moe_gather_top2_bwd_kernel[(n_tokens, triton.cdiv(D, BD))](
        dxp, inv, dx, n_tokens, D,
        dxp.stride(0), dxp.stride(1), dx.stride(0), dx.stride(1),
        BLOCK_D=BD, num_warps=4,
    )
    return dx


@_moe_gather_top2_bwd_op.register_fake
def _moe_gather_top2_bwd_fake(dx_perm: torch.Tensor, inv_order: torch.Tensor, n_tokens: int) -> torch.Tensor:
    return torch.empty((n_tokens, dx_perm.size(1)), device=dx_perm.device, dtype=dx_perm.dtype)


def _moe_gather_setup_context(ctx, inputs, output):
    x, _tok_ids, inv_order = inputs
    # Notice: we do NOT save `x` or `x_perm` (output) — ONLY int32 `inv_order`! Saves 6*T*D bytes/layer!
    ctx.save_for_backward(inv_order)
    ctx.n_tokens = x.size(0)


def _moe_gather_backward(ctx, dx_perm):
    (inv_order,) = ctx.saved_tensors
    dx = _moe_gather_top2_bwd_op(dx_perm, inv_order, ctx.n_tokens)
    return dx, None, None


_moe_gather_top2_fwd_op.register_autograd(_moe_gather_backward, setup_context=_moe_gather_setup_context)


def triton_moe_gather_top2(x: torch.Tensor, tok_ids: torch.Tensor, inv_order: torch.Tensor) -> torch.Tensor:
    """Zero-atomic MoE input gather saving 0 B of activation tensors for backward."""
    if HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and inv_order.numel() == 2 * x.size(0):
        return _moe_gather_top2_fwd_op(x, tok_ids, inv_order)
    return x[tok_ids.long()]


@torch.library.custom_op("pixel2b::swiglu_ckpt_fwd", mutates_args=())
def _swiglu_ckpt_fwd_op(gu: torch.Tensor) -> torch.Tensor:
    gu_c = gu.contiguous()
    M, two_I = gu_c.shape
    I = two_I // 2
    act = torch.empty((M, I), device=gu_c.device, dtype=gu_c.dtype)
    if M == 0:
        return act
    BI = 256 if I >= 256 else 128
    _swiglu_fwd_kernel[(M, triton.cdiv(I, BI))](
        gu_c, act, M, I,
        gu_c.stride(0), gu_c.stride(1), act.stride(0), act.stride(1),
        BLOCK_I=BI, num_warps=4,
    )
    return act


@_swiglu_ckpt_fwd_op.register_fake
def _swiglu_ckpt_fwd_fake(gu: torch.Tensor) -> torch.Tensor:
    return torch.empty((gu.size(0), gu.size(1) // 2), device=gu.device, dtype=gu.dtype)


@torch.library.custom_op("pixel2b::swiglu_ckpt_bwd", mutates_args=())
def _swiglu_ckpt_bwd_op(d_act: torch.Tensor, gu: torch.Tensor) -> torch.Tensor:
    da_c = d_act.contiguous()
    gu_c = gu.contiguous()
    M, two_I = gu_c.shape
    I = two_I // 2
    dgu = torch.empty_like(gu_c)
    if M == 0:
        return dgu
    BI = 256 if I >= 256 else 128
    _swiglu_bwd_kernel[(M, triton.cdiv(I, BI))](
        da_c, gu_c, dgu, M, I,
        da_c.stride(0), da_c.stride(1),
        gu_c.stride(0), gu_c.stride(1),
        dgu.stride(0), dgu.stride(1),
        BLOCK_I=BI, num_warps=4,
    )
    return dgu


@_swiglu_ckpt_bwd_op.register_fake
def _swiglu_ckpt_bwd_fake(d_act: torch.Tensor, gu: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(gu)


def _swiglu_setup_context(ctx, inputs, output):
    (gu,) = inputs
    ctx.save_for_backward(gu)


def _swiglu_backward(ctx, d_act):
    (gu,) = ctx.saved_tensors
    return _swiglu_ckpt_bwd_op(d_act, gu)


_swiglu_ckpt_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_context)


def triton_swiglu_checkpointed(gu: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU forward/backward saving `gu` and eliminating intermediate `silu`/`sigmoid` HBM buffers."""
    if HAS_TRITON and gu.is_cuda and gu.dtype == torch.bfloat16:
        return _swiglu_ckpt_fwd_op(gu)
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


# ======================================================================================
# 3. Zero-Atomic Coalesced Top-2 MoE Combine (Forward + Exact Zero-Atomic Backward)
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
    if T == 0:
        return out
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
    if T == 0:
        return torch.empty_like(yp), torch.empty_like(w)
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


def triton_moe_combine_top2(
    y_perm: torch.Tensor,
    order: Optional[torch.Tensor],
    top_w: torch.Tensor,
    inv_order: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-atomic coalesced Top-2 MoE unpermute + weighted combine (accepts precomputed `inv_order` to skip scatter!)."""
    if inv_order is None:
        assert order is not None, "Either `order` or `inv_order` must be provided"
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    if HAS_TRITON and y_perm.is_cuda and y_perm.dtype == torch.bfloat16 and top_w.size(1) == 2:
        return _moe_combine_top2_fwd_op(y_perm, inv_order, top_w)
    T, K = top_w.shape
    D = y_perm.size(1)
    return (y_perm[inv_order.long()].view(T, K, D).float() * top_w.float().unsqueeze(-1)).sum(dim=1).to(y_perm.dtype)


# ======================================================================================
# 4. Blackwell (sm_120/sm_121) Zero-Token-Expert Safe torch._grouped_mm (PyTorch #172439 fix!)
# ======================================================================================

class _SafeGroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, zero_mask: torch.Tensor):
        ctx.save_for_backward(x, w, offs, zero_mask)
        if x.size(0) == 0:
            return x.new_zeros((0, w.size(1)))
        return torch._grouped_mm(x, w.transpose(1, 2), offs=offs)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w, offs, zero_mask = ctx.saved_tensors
        if x.size(0) == 0:
            return torch.zeros_like(x), torch.zeros_like(w), None, None
        dy_c = dy.contiguous()
        dx = torch._grouped_mm(dy_c, w, offs=offs)
        dw = torch._grouped_mm(dy_c.transpose(0, 1), x, offs=offs)
        dw = torch.where(zero_mask.view(-1, 1, 1), torch.zeros_like(dw), dw)
        return dx, dw, None, None


def safe_grouped_mm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, zero_mask: torch.Tensor) -> torch.Tensor:
    return _SafeGroupedMM.apply(x, w, offs, zero_mask)


# ======================================================================================
# 5. 2-Level Parallel Chunked Triton EMA Scan (Forward + Exact 2-Level Backward)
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
    # 6. Single-Launch Triton Strictly-Causal Chunk Planner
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
# 7. SRAM/L2-Resident V=260 Fused Linear + Cross-Entropy + Z-Loss (Zero Logit HBM Traffic!)
# ======================================================================================

if HAS_TRITON:
    @triton.jit
    def _byte_linear_ce_zloss_fwd_kernel(
        H_ptr, W_ptr, Y_ptr, LSE_ptr,
        CE_part_ptr, ZL_part_ptr, DEN_part_ptr,
        N, V, D,
        stride_hn, stride_hd,
        stride_wv, stride_wd,
        ign1, ign2,
        has_ignore: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """Computes exact FP32 logits [BLOCK_N, 256] + [BLOCK_N, 16] in registers, storing ONLY 1D LSE[N]."""
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        offs_vm = tl.arange(0, 256)
        offs_vt = 256 + tl.arange(0, 16)
        mask_vm = offs_vm < V
        mask_vt = offs_vt < V

        z_main = tl.zeros((BLOCK_N, 256), dtype=tl.float32)
        z_tail = tl.zeros((BLOCK_N, 16), dtype=tl.float32)

        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            h_c = tl.load(
                H_ptr + offs_n[:, None] * stride_hn + offs_d[None, :] * stride_hd,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )
            wm_c = tl.load(
                W_ptr + offs_vm[:, None] * stride_wv + offs_d[None, :] * stride_wd,
                mask=mask_vm[:, None] & mask_d[None, :],
                other=0.0,
            )
            z_main = tl.dot(h_c, tl.trans(wm_c), z_main)
            if V > 256:
                wt_c = tl.load(
                    W_ptr + offs_vt[:, None] * stride_wv + offs_d[None, :] * stride_wd,
                    mask=mask_vt[:, None] & mask_d[None, :],
                    other=0.0,
                )
                z_tail = tl.dot(h_c, tl.trans(wt_c), z_tail)

        z_main_m = tl.where(mask_vm[None, :], z_main, -float("inf"))
        z_tail_m = tl.where(mask_vt[None, :], z_tail, -float("inf"))

        m_val = tl.maximum(tl.max(z_main_m, axis=1), tl.max(z_tail_m, axis=1))
        sum_exp = tl.sum(tl.exp(z_main_m - m_val[:, None]), axis=1) + tl.sum(tl.exp(z_tail_m - m_val[:, None]), axis=1)
        lse = m_val + tl.log(sum_exp)
        tl.store(LSE_ptr + offs_n, lse, mask=mask_n)

        y = tl.load(Y_ptr + offs_n, mask=mask_n, other=ign1).to(tl.int32)
        if has_ignore:
            valid = mask_n & (y != ign1) & (y != ign2)
        else:
            valid = mask_n

        oh_m = (offs_vm[None, :] == y[:, None]) & mask_vm[None, :]
        oh_t = (offs_vt[None, :] == y[:, None]) & mask_vt[None, :]
        zy = tl.sum(tl.where(oh_m, z_main, 0.0), axis=1) + tl.sum(tl.where(oh_t, z_tail, 0.0), axis=1)

        nll = tl.where(valid, lse - zy, 0.0)
        z2 = tl.where(valid, lse * lse, 0.0)

        tl.store(CE_part_ptr + pid, tl.sum(nll, axis=0))
        tl.store(ZL_part_ptr + pid, tl.sum(z2, axis=0))
        tl.store(DEN_part_ptr + pid, tl.sum(valid.to(tl.float32), axis=0))

    @triton.jit
    def _byte_linear_ce_zloss_bwd_kernel(
        H_ptr, W_ptr, Y_ptr, LSE_ptr,
        DLOSS_ptr, DCE_ptr, DENOM_ptr,
        DH_ptr, DW_part_ptr,
        N, V, D,
        stride_hn, stride_hd,
        stride_wv, stride_wd,
        stride_dhn, stride_dhd,
        stride_dwp, stride_dwv, stride_dwd,
        z_coef, ign1, ign2,
        has_ignore: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """Persistent zero-atomic backward using 64-wide V subtiles (<=36 KiB SRAM; Blackwell sm_120/sm_121 safe!)."""
        pid = tl.program_id(0)
        n_progs = tl.num_programs(0)
        num_tiles = tl.cdiv(N, BLOCK_N)

        d_loss = tl.load(DLOSS_ptr).to(tl.float32)
        d_ce = tl.load(DCE_ptr).to(tl.float32)
        denom = tl.maximum(tl.load(DENOM_ptr).to(tl.float32), 1.0)
        ce_scale = (d_loss + d_ce) / denom
        z2_scale = (2.0 * z_coef * d_loss) / denom

        offs_v0 = tl.arange(0, 64)
        offs_v1 = 64 + tl.arange(0, 64)
        offs_v2 = 128 + tl.arange(0, 64)
        offs_v3 = 192 + tl.arange(0, 64)
        offs_vt = 256 + tl.arange(0, 16)
        mask_v0 = offs_v0 < V
        mask_v1 = offs_v1 < V
        mask_v2 = offs_v2 < V
        mask_v3 = offs_v3 < V
        mask_vt = offs_vt < V

        for tile_id in range(pid, num_tiles, n_progs):
            offs_n = tile_id * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N
            y = tl.load(Y_ptr + offs_n, mask=mask_n, other=ign1).to(tl.int32)
            if has_ignore:
                valid = mask_n & (y != ign1) & (y != ign2)
            else:
                valid = mask_n

            lse = tl.load(LSE_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            prob_mult = ce_scale + z2_scale * lse

            z0 = tl.zeros((BLOCK_N, 64), dtype=tl.float32)
            z1 = tl.zeros((BLOCK_N, 64), dtype=tl.float32)
            z2 = tl.zeros((BLOCK_N, 64), dtype=tl.float32)
            z3 = tl.zeros((BLOCK_N, 64), dtype=tl.float32)
            zt = tl.zeros((BLOCK_N, 16), dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                mask_d = offs_d < D
                h_c = tl.load(
                    H_ptr + offs_n[:, None] * stride_hn + offs_d[None, :] * stride_hd,
                    mask=mask_n[:, None] & mask_d[None, :],
                    other=0.0,
                )
                w0 = tl.load(W_ptr + offs_v0[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_v0[:, None] & mask_d[None, :], other=0.0)
                z0 = tl.dot(h_c, tl.trans(w0), z0)
                w1 = tl.load(W_ptr + offs_v1[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_v1[:, None] & mask_d[None, :], other=0.0)
                z1 = tl.dot(h_c, tl.trans(w1), z1)
                w2 = tl.load(W_ptr + offs_v2[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_v2[:, None] & mask_d[None, :], other=0.0)
                z2 = tl.dot(h_c, tl.trans(w2), z2)
                w3 = tl.load(W_ptr + offs_v3[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_v3[:, None] & mask_d[None, :], other=0.0)
                z3 = tl.dot(h_c, tl.trans(w3), z3)
                if V > 256:
                    wt = tl.load(W_ptr + offs_vt[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_vt[:, None] & mask_d[None, :], other=0.0)
                    zt = tl.dot(h_c, tl.trans(wt), zt)

            g0 = tl.where(valid[:, None] & mask_v0[None, :], tl.exp(z0 - lse[:, None]) * prob_mult[:, None] - tl.where((offs_v0[None, :] == y[:, None]) & mask_v0[None, :], ce_scale, 0.0), 0.0).to(tl.bfloat16)
            g1 = tl.where(valid[:, None] & mask_v1[None, :], tl.exp(z1 - lse[:, None]) * prob_mult[:, None] - tl.where((offs_v1[None, :] == y[:, None]) & mask_v1[None, :], ce_scale, 0.0), 0.0).to(tl.bfloat16)
            g2 = tl.where(valid[:, None] & mask_v2[None, :], tl.exp(z2 - lse[:, None]) * prob_mult[:, None] - tl.where((offs_v2[None, :] == y[:, None]) & mask_v2[None, :], ce_scale, 0.0), 0.0).to(tl.bfloat16)
            g3 = tl.where(valid[:, None] & mask_v3[None, :], tl.exp(z3 - lse[:, None]) * prob_mult[:, None] - tl.where((offs_v3[None, :] == y[:, None]) & mask_v3[None, :], ce_scale, 0.0), 0.0).to(tl.bfloat16)
            gt = tl.where(valid[:, None] & mask_vt[None, :], tl.exp(zt - lse[:, None]) * prob_mult[:, None] - tl.where((offs_vt[None, :] == y[:, None]) & mask_vt[None, :], ce_scale, 0.0), 0.0).to(tl.bfloat16)

            # BF16 Tensor Core dgrad & wgrad with FP32 accumulators over 64-wide V subtiles (<=40 KiB SRAM, 2x TC throughput!)
            for d0 in range(0, D, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                mask_d = offs_d < D
                h_c = tl.load(
                    H_ptr + offs_n[:, None] * stride_hn + offs_d[None, :] * stride_hd,
                    mask=mask_n[:, None] & mask_d[None, :],
                    other=0.0,
                )

                w0 = tl.load(W_ptr + offs_v0[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_v0[:, None] & mask_d[None, :], other=0.0)
                dh_c = tl.dot(g0, w0, out_dtype=tl.float32)
                dw0_p = tl.load(DW_part_ptr + pid * stride_dwp + offs_v0[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, mask=mask_v0[:, None] & mask_d[None, :], other=0.0)
                tl.store(DW_part_ptr + pid * stride_dwp + offs_v0[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, tl.dot(tl.trans(g0), h_c, dw0_p, out_dtype=tl.float32), mask=mask_v0[:, None] & mask_d[None, :])

                w1 = tl.load(W_ptr + offs_v1[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_v1[:, None] & mask_d[None, :], other=0.0)
                dh_c = tl.dot(g1, w1, dh_c, out_dtype=tl.float32)
                dw1_p = tl.load(DW_part_ptr + pid * stride_dwp + offs_v1[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, mask=mask_v1[:, None] & mask_d[None, :], other=0.0)
                tl.store(DW_part_ptr + pid * stride_dwp + offs_v1[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, tl.dot(tl.trans(g1), h_c, dw1_p, out_dtype=tl.float32), mask=mask_v1[:, None] & mask_d[None, :])

                w2 = tl.load(W_ptr + offs_v2[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_v2[:, None] & mask_d[None, :], other=0.0)
                dh_c = tl.dot(g2, w2, dh_c, out_dtype=tl.float32)
                dw2_p = tl.load(DW_part_ptr + pid * stride_dwp + offs_v2[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, mask=mask_v2[:, None] & mask_d[None, :], other=0.0)
                tl.store(DW_part_ptr + pid * stride_dwp + offs_v2[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, tl.dot(tl.trans(g2), h_c, dw2_p, out_dtype=tl.float32), mask=mask_v2[:, None] & mask_d[None, :])

                w3 = tl.load(W_ptr + offs_v3[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_v3[:, None] & mask_d[None, :], other=0.0)
                dh_c = tl.dot(g3, w3, dh_c, out_dtype=tl.float32)
                dw3_p = tl.load(DW_part_ptr + pid * stride_dwp + offs_v3[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, mask=mask_v3[:, None] & mask_d[None, :], other=0.0)
                tl.store(DW_part_ptr + pid * stride_dwp + offs_v3[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, tl.dot(tl.trans(g3), h_c, dw3_p, out_dtype=tl.float32), mask=mask_v3[:, None] & mask_d[None, :])

                if V > 256:
                    wt = tl.load(W_ptr + offs_vt[:, None] * stride_wv + offs_d[None, :] * stride_wd, mask=mask_vt[:, None] & mask_d[None, :], other=0.0)
                    dh_c = tl.dot(gt, wt, dh_c, out_dtype=tl.float32)
                    dwt_p = tl.load(DW_part_ptr + pid * stride_dwp + offs_vt[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, mask=mask_vt[:, None] & mask_d[None, :], other=0.0)
                    tl.store(DW_part_ptr + pid * stride_dwp + offs_vt[:, None] * stride_dwv + offs_d[None, :] * stride_dwd, tl.dot(tl.trans(gt), h_c, dwt_p, out_dtype=tl.float32), mask=mask_vt[:, None] & mask_d[None, :])

                tl.store(
                    DH_ptr + offs_n[:, None] * stride_dhn + offs_d[None, :] * stride_dhd,
                    dh_c.to(tl.bfloat16),
                    mask=mask_n[:, None] & mask_d[None, :],
                )


class _FusedByteLinearCEZLossFn(torch.autograd.Function):
    """SRAM/L2-resident Triton Fused Linear-CE-ZLoss (CUDA BF16) + zero-logit-leak tiled recomputing fallback."""

    @staticmethod
    def forward(
        ctx,
        h2: torch.Tensor,
        w: torch.Tensor,
        y: torch.Tensor,
        z_coef: float,
        ign1: int,
        ign2: int,
        has_ignore: bool,
        tile_size: int,
    ):
        N, D = h2.shape
        V = w.size(0)
        use_triton_fused = (
            HAS_TRITON
            and h2.is_cuda
            and h2.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and V <= 272
            and (D % 64 == 0)
            and N > 0
        )
        ctx.use_triton_fused = use_triton_fused
        ctx.z_coef = float(z_coef)
        ctx.ign1 = int(ign1)
        ctx.ign2 = int(ign2)
        ctx.has_ignore = bool(has_ignore)
        ctx.tile_size = int(tile_size)

        if use_triton_fused:
            hc = h2.contiguous()
            wc = w.contiguous()
            yc = y.contiguous()
            BLOCK_N, BLOCK_D = 32, 64
            n_tiles = triton.cdiv(N, BLOCK_N)
            lse = torch.empty((N,), device=hc.device, dtype=torch.float32)
            ce_part = torch.empty((n_tiles,), device=hc.device, dtype=torch.float32)
            zl_part = torch.empty((n_tiles,), device=hc.device, dtype=torch.float32)
            den_part = torch.empty((n_tiles,), device=hc.device, dtype=torch.float32)
            _byte_linear_ce_zloss_fwd_kernel[(n_tiles,)](
                hc, wc, yc, lse, ce_part, zl_part, den_part,
                N, V, D,
                hc.stride(0), hc.stride(1), wc.stride(0), wc.stride(1),
                ctx.ign1, ctx.ign2,
                has_ignore=ctx.has_ignore,
                BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, num_warps=4, num_stages=1,
            )
            ce_sum = ce_part.sum()
            zl_sum = zl_part.sum()
            denom = den_part.sum().clamp(min=1.0) if ctx.has_ignore else torch.tensor(float(N), device=hc.device, dtype=torch.float32)
            ctx.save_for_backward(hc, wc, yc, lse, denom)
            tot_loss = (ce_sum + ctx.z_coef * zl_sum) / denom
            ce_loss = (ce_sum / denom).detach()
            return tot_loss, ce_loss

        # Exact memory-bounded tiled forward in FP32 logits (matches backward logit precision exactly!)
        ce_acc = h2.new_zeros((), dtype=torch.float32)
        zl_acc = h2.new_zeros((), dtype=torch.float32)
        den_acc = h2.new_zeros((), dtype=torch.float32)
        wf = w.float()
        for i in range(0, N, tile_size):
            ht = h2[i : i + tile_size].float()
            yt = y[i : i + tile_size].long()
            logits = F.linear(ht, wf)
            lse_t = torch.logsumexp(logits, dim=-1)
            if has_ignore:
                valid = (yt != ign1) & (yt != ign2)
                y_safe = torch.where(valid, yt, torch.zeros_like(yt))
                vf = valid.float()
                nll = (lse_t - logits.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)) * vf
                ce_acc = ce_acc + nll.sum()
                if z_coef > 0.0:
                    zl_acc = zl_acc + (lse_t.pow(2) * vf).sum()
                den_acc = den_acc + vf.sum()
            else:
                nll = lse_t - logits.gather(-1, yt.unsqueeze(-1)).squeeze(-1)
                ce_acc = ce_acc + nll.sum()
                if z_coef > 0.0:
                    zl_acc = zl_acc + lse_t.pow(2).sum()
        denom = den_acc.clamp(min=1.0) if has_ignore else torch.tensor(float(max(N, 1)), device=h2.device, dtype=torch.float32)
        ctx.save_for_backward(h2, w, y, denom)
        return (ce_acc + z_coef * zl_acc) / denom, (ce_acc / denom).detach()

    @staticmethod
    def backward(ctx, d_loss: torch.Tensor, d_ce: torch.Tensor):
        if ctx.use_triton_fused:
            hc, wc, yc, lse, denom = ctx.saved_tensors
            N, D = hc.shape
            V = wc.size(0)
            BLOCK_N, BLOCK_D = 64, 64
            n_tiles = triton.cdiv(N, BLOCK_N)
            # Keep DW_part compact (~12-19 MB) so it stays L2-resident on both GB10 (24 MB) and PRO 6000 (96 MB)
            n_workers = min(n_tiles, 32 if D >= 384 else 48)
            dh = torch.empty_like(hc)
            dw_part = torch.zeros((n_workers, V, D), device=hc.device, dtype=torch.float32)
            dl_c = d_loss.detach().to(torch.float32).contiguous()
            dc_c = (d_ce.detach().to(torch.float32) if d_ce is not None else torch.zeros_like(dl_c)).contiguous()
            _byte_linear_ce_zloss_bwd_kernel[(n_workers,)](
                hc, wc, yc, lse, dl_c, dc_c, denom, dh, dw_part,
                N, V, D,
                hc.stride(0), hc.stride(1), wc.stride(0), wc.stride(1),
                dh.stride(0), dh.stride(1),
                dw_part.stride(0), dw_part.stride(1), dw_part.stride(2),
                ctx.z_coef, ctx.ign1, ctx.ign2,
                has_ignore=ctx.has_ignore,
                BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, num_warps=4, num_stages=1,
            )
            dw = dw_part.sum(dim=0).to(wc.dtype)
            return dh, dw, None, None, None, None, None, None

        h2, w, y, denom = ctx.saved_tensors
        N, D = h2.shape
        V = w.size(0)
        tile_size = ctx.tile_size
        dl = d_loss.float() + (d_ce.float() if d_ce is not None else 0.0)
        ce_scale = dl / denom
        z2_scale = (2.0 * ctx.z_coef * d_loss.float()) / denom

        dh = torch.empty_like(h2)
        dw_acc = torch.zeros((V, D), device=w.device, dtype=torch.float32)
        wf = w.float()
        for i in range(0, N, tile_size):
            ht = h2[i : i + tile_size].float()
            yt = y[i : i + tile_size].long()
            logits = F.linear(ht, wf)
            lse_t = torch.logsumexp(logits, dim=-1, keepdim=True)
            probs = torch.exp(logits - lse_t)
            if ctx.has_ignore:
                valid = (yt != ctx.ign1) & (yt != ctx.ign2)
                y_safe = torch.where(valid, yt, torch.zeros_like(yt))
                g = probs * (ce_scale + z2_scale * lse_t)
                g.scatter_add_(1, y_safe.unsqueeze(-1), -ce_scale.expand(ht.size(0), 1))
                g = g * valid.float().unsqueeze(-1)
            else:
                g = probs * (ce_scale + z2_scale * lse_t)
                g.scatter_add_(1, yt.unsqueeze(-1), -ce_scale.expand(ht.size(0), 1))
            dh[i : i + tile_size] = (g @ wf).to(h2.dtype)
            dw_acc.addmm_(g.t(), ht)
        return dh, dw_acc.to(w.dtype), None, None, None, None, None, None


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
    """SRAM/L2-resident fused byte Linear + CE + z-loss (zero `[N, 260]` logit materialization!)."""
    h2 = h.reshape(-1, h.size(-1))
    y = targets.reshape(-1)
    has_ignore = (ignore_index is not None) or (extra_ignore_index is not None)
    ign1 = int(ignore_index) if ignore_index is not None else (int(extra_ignore_index) if extra_ignore_index is not None else -100)
    ign2 = int(extra_ignore_index) if extra_ignore_index is not None else ign1
    return _FusedByteLinearCEZLossFn.apply(
        h2, lm_weight, y, float(z_loss_coef), ign1, ign2, has_ignore, int(tile_size),
    )


# ======================================================================================
# 8. Triton Varlen Causal / Sliding-Window FlashAttention-2 (Windows & PyTorch 2.10+ Safe!)
#    Zero Python loops, zero host syncs, zero LxL masks, native GQA + arbitrary window!
# ======================================================================================

if HAS_TRITON:
    @triton.jit
    def _varlen_fa_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr, LSE_ptr, SS_ptr,
        T,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        stride_ot, stride_oh, stride_od,
        stride_lt, stride_lh,
        sm_scale,
        WINDOW: tl.constexpr,
        GQA_REP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_REP

        q0 = pid_m * BLOCK_M
        offs_m = q0 + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T

        q = tl.load(
            Q_ptr + offs_m[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )
        q_ss = tl.load(SS_ptr + offs_m, mask=mask_m, other=0)
        # Since seq_start is monotonically non-decreasing, seq_start[q0] lower-bounds all queries in tile
        first_ss = tl.load(SS_ptr + tl.minimum(q0, T - 1))
        if WINDOW > 0:
            k_lo = tl.maximum(first_ss, q0 - WINDOW)
        else:
            k_lo = first_ss
        k_hi = tl.minimum(T, q0 + BLOCK_M)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        qk_scale = sm_scale * 1.4426950408889634  # 1 / ln(2) for exp2

        for k0 in range(k_lo, k_hi, BLOCK_N):
            offs_n = k0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < k_hi
            k = tl.load(
                K_ptr + offs_n[:, None] * stride_kt + kv_h * stride_kh + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                V_ptr + offs_n[:, None] * stride_vt + kv_h * stride_vh + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            # Exact varlen causality: seq_start[t_q] <= t_k <= t_q (and t_q - t_k <= WINDOW if SWA)
            valid = mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= q_ss[:, None])
            if WINDOW > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW)
            qk = tl.where(valid, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            has_val = m_ij > -1e30
            m_safe = tl.where(has_val, m_ij, 0.0)
            p = tl.where(valid, tl.math.exp2(tl.where(valid, qk - m_safe[:, None], -1e9)), 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(tl.where(m_i > -1e30, m_i - m_safe, -1e9)), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v, out_dtype=tl.float32)
            m_i = m_ij

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = (acc * inv_l[:, None]).to(q.dtype)
        lse = m_i + tl.math.log2(tl.maximum(l_i, 1e-20))
        tl.store(
            O_ptr + offs_m[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :] * stride_od,
            out,
            mask=mask_m[:, None],
        )
        tl.store(LSE_ptr + offs_m * stride_lt + pid_h * stride_lh, lse, mask=mask_m)

    @triton.jit
    def _varlen_fa_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, DO_ptr, LSE_ptr, DELTA_ptr, DQ_ptr, SS_ptr,
        T,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        stride_dot, stride_doh, stride_dod,
        stride_lt, stride_lh,
        stride_dqt, stride_dqh, stride_dqd,
        sm_scale,
        WINDOW: tl.constexpr,
        GQA_REP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_REP

        q0 = pid_m * BLOCK_M
        offs_m = q0 + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T

        q = tl.load(Q_ptr + offs_m[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(DO_ptr + offs_m[:, None] * stride_dot + pid_h * stride_doh + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0)
        lse = tl.load(LSE_ptr + offs_m * stride_lt + pid_h * stride_lh, mask=mask_m, other=0.0)
        delta = tl.load(DELTA_ptr + offs_m * stride_lt + pid_h * stride_lh, mask=mask_m, other=0.0)
        q_ss = tl.load(SS_ptr + offs_m, mask=mask_m, other=0)

        first_ss = tl.load(SS_ptr + tl.minimum(q0, T - 1))
        if WINDOW > 0:
            k_lo = tl.maximum(first_ss, q0 - WINDOW)
        else:
            k_lo = first_ss
        k_hi = tl.minimum(T, q0 + BLOCK_M)

        dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        qk_scale = sm_scale * 1.4426950408889634

        for k0 in range(k_lo, k_hi, BLOCK_N):
            offs_n = k0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < k_hi
            k = tl.load(K_ptr + offs_n[:, None] * stride_kt + kv_h * stride_kh + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
            v = tl.load(V_ptr + offs_n[:, None] * stride_vt + kv_h * stride_vh + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            valid = mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= q_ss[:, None])
            if WINDOW > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW)
            p = tl.where(valid, tl.math.exp2(tl.where(valid, qk - lse[:, None], -1e9)), 0.0)
            dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
            ds = (p * (dp - delta[:, None]) * sm_scale).to(q.dtype)
            dq = tl.dot(ds, k, dq, out_dtype=tl.float32)

        tl.store(
            DQ_ptr + offs_m[:, None] * stride_dqt + pid_h * stride_dqh + offs_d[None, :] * stride_dqd,
            dq.to(q.dtype),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _varlen_fa_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, DO_ptr, LSE_ptr, DELTA_ptr, DK_ptr, DV_ptr, SS_ptr, SE_ptr,
        T,
        stride_qt, stride_qh, stride_qd,
        stride_kt, stride_kh, stride_kd,
        stride_vt, stride_vh, stride_vd,
        stride_dot, stride_doh, stride_dod,
        stride_lt, stride_lh,
        stride_dkt, stride_dkh, stride_dkd,
        stride_dvt, stride_dvh, stride_dvd,
        sm_scale,
        WINDOW: tl.constexpr,
        GQA_REP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # Zero-atomic dK/dV per query head (reduced across GQA_REP afterwards!)
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_REP

        k0 = pid_n * BLOCK_N
        offs_n = k0 + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < T

        k = tl.load(K_ptr + offs_n[:, None] * stride_kt + kv_h * stride_kh + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        v = tl.load(V_ptr + offs_n[:, None] * stride_vt + kv_h * stride_vh + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)

        # Since seq_end is monotonically non-decreasing, seq_end[min(T-1, k0+BN-1)] upper-bounds all attending queries
        last_se = tl.load(SE_ptr + tl.minimum(k0 + BLOCK_N - 1, T - 1))
        q_lo = k0
        if WINDOW > 0:
            q_hi = tl.minimum(last_se, k0 + BLOCK_N + WINDOW)
        else:
            q_hi = last_se
        q_hi = tl.minimum(T, q_hi)

        dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        qk_scale = sm_scale * 1.4426950408889634

        for q0 in range(q_lo, q_hi, BLOCK_M):
            offs_m = q0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < q_hi
            q = tl.load(Q_ptr + offs_m[:, None] * stride_qt + pid_h * stride_qh + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
            do = tl.load(DO_ptr + offs_m[:, None] * stride_dot + pid_h * stride_doh + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0)
            lse = tl.load(LSE_ptr + offs_m * stride_lt + pid_h * stride_lh, mask=mask_m, other=0.0)
            delta = tl.load(DELTA_ptr + offs_m * stride_lt + pid_h * stride_lh, mask=mask_m, other=0.0)
            q_ss = tl.load(SS_ptr + offs_m, mask=mask_m, other=0)

            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= q_ss[:, None])
            if WINDOW > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW)
            p = tl.where(valid, tl.math.exp2(tl.where(valid, qk - lse[:, None], -1e9)), 0.0)
            dv = tl.dot(tl.trans(p.to(q.dtype)), do, dv, out_dtype=tl.float32)
            dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
            ds = (p * (dp - delta[:, None]) * sm_scale).to(q.dtype)
            dk = tl.dot(tl.trans(ds), q, dk, out_dtype=tl.float32)

        tl.store(DK_ptr + offs_n[:, None] * stride_dkt + pid_h * stride_dkh + offs_d[None, :] * stride_dkd, dk.to(k.dtype), mask=mask_n[:, None])
        tl.store(DV_ptr + offs_n[:, None] * stride_dvt + pid_h * stride_dvh + offs_d[None, :] * stride_dvd, dv.to(v.dtype), mask=mask_n[:, None])


@torch.library.custom_op("byteweave::varlen_fa_fwd", mutates_args=())
def _varlen_fa_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_i32: torch.Tensor,
    window: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    T, nh, hd = qc.shape
    nkv = kc.size(1)
    rep = nh // nkv
    out = torch.empty_like(qc)
    lse = torch.empty((T, nh), device=qc.device, dtype=torch.float32)
    lens = (cu_i32[1:] - cu_i32[:-1]).long()
    ss = torch.repeat_interleave(cu_i32[:-1], lens, output_size=T).to(torch.int32).contiguous()
    se = torch.repeat_interleave(cu_i32[1:], lens, output_size=T).to(torch.int32).contiguous()
    if T == 0:
        return out, lse, ss, se
    BM = 64
    BN = 32 if hd >= 128 else 64
    sm_scale = hd ** -0.5
    grid = (triton.cdiv(T, BM), nh)
    _varlen_fa_fwd_kernel[grid](
        qc, kc, vc, out, lse, ss,
        T,
        qc.stride(0), qc.stride(1), qc.stride(2),
        kc.stride(0), kc.stride(1), kc.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        sm_scale,
        WINDOW=int(window),
        GQA_REP=int(rep),
        BLOCK_M=BM,
        BLOCK_N=BN,
        BLOCK_D=hd,
        num_warps=4,
        num_stages=1,
    )
    return out, lse, ss, se


@_varlen_fa_fwd_op.register_fake
def _varlen_fa_fwd_fake(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_i32: torch.Tensor, window: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T, nh, _ = q.shape
    return (
        torch.empty_like(q),
        torch.empty((T, nh), device=q.device, dtype=torch.float32),
        torch.empty((T,), device=q.device, dtype=torch.int32),
        torch.empty((T,), device=q.device, dtype=torch.int32),
    )


@torch.library.custom_op("byteweave::varlen_fa_bwd", mutates_args=())
def _varlen_fa_bwd_op(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    ss: torch.Tensor,
    se: torch.Tensor,
    window: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    doc = do.contiguous()
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    oc = o.contiguous()
    lsec = lse.contiguous()
    T, nh, hd = qc.shape
    nkv = kc.size(1)
    rep = nh // nkv
    dq = torch.empty_like(qc)
    if T == 0:
        return dq, torch.empty_like(kc), torch.empty_like(vc)
    delta = (oc.float() * doc.float()).sum(dim=-1).contiguous()
    dk_h = torch.empty((T, nh, hd), device=qc.device, dtype=qc.dtype)
    dv_h = torch.empty((T, nh, hd), device=qc.device, dtype=qc.dtype)

    BM = 64
    BN = 32 if hd >= 128 else 64
    sm_scale = hd ** -0.5

    _varlen_fa_bwd_dq_kernel[(triton.cdiv(T, BM), nh)](
        qc, kc, vc, doc, lsec, delta, dq, ss,
        T,
        qc.stride(0), qc.stride(1), qc.stride(2),
        kc.stride(0), kc.stride(1), kc.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2),
        doc.stride(0), doc.stride(1), doc.stride(2),
        lsec.stride(0), lsec.stride(1),
        dq.stride(0), dq.stride(1), dq.stride(2),
        sm_scale,
        WINDOW=int(window),
        GQA_REP=int(rep),
        BLOCK_M=BM,
        BLOCK_N=BN,
        BLOCK_D=hd,
        num_warps=4,
        num_stages=1,
    )
    _varlen_fa_bwd_dkv_kernel[(triton.cdiv(T, BN), nh)](
        qc, kc, vc, doc, lsec, delta, dk_h, dv_h, ss, se,
        T,
        qc.stride(0), qc.stride(1), qc.stride(2),
        kc.stride(0), kc.stride(1), kc.stride(2),
        vc.stride(0), vc.stride(1), vc.stride(2),
        doc.stride(0), doc.stride(1), doc.stride(2),
        lsec.stride(0), lsec.stride(1),
        dk_h.stride(0), dk_h.stride(1), dk_h.stride(2),
        dv_h.stride(0), dv_h.stride(1), dv_h.stride(2),
        sm_scale,
        WINDOW=int(window),
        GQA_REP=int(rep),
        BLOCK_M=BM,
        BLOCK_N=BN,
        BLOCK_D=hd,
        num_warps=4,
        num_stages=1,
    )
    if rep > 1:
        dk = dk_h.view(T, nkv, rep, hd).float().sum(dim=2).to(kc.dtype)
        dv = dv_h.view(T, nkv, rep, hd).float().sum(dim=2).to(vc.dtype)
    else:
        dk, dv = dk_h, dv_h
    return dq, dk, dv


@_varlen_fa_bwd_op.register_fake
def _varlen_fa_bwd_fake(
    do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    o: torch.Tensor, lse: torch.Tensor, ss: torch.Tensor, se: torch.Tensor, window: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _varlen_fa_setup_context(ctx, inputs, output):
    q, k, v, _cu_i32, window = inputs
    o, lse, ss, se = output
    ctx.save_for_backward(q, k, v, o, lse, ss, se)
    ctx.window = int(window)


def _varlen_fa_backward(ctx, do, _dlse, _dss, _dse):
    q, k, v, o, lse, ss, se = ctx.saved_tensors
    dq, dk, dv = _varlen_fa_bwd_op(do, q, k, v, o, lse, ss, se, ctx.window)
    return dq, dk, dv, None, None


_varlen_fa_fwd_op.register_autograd(_varlen_fa_backward, setup_context=_varlen_fa_setup_context)


def triton_varlen_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_i32: torch.Tensor,
    window: int = -1,
) -> torch.Tensor:
    """Zero-sync Triton Varlen Causal / Sliding-Window FlashAttention-2 (CUDA BF16, hd in {32,64,128})."""
    out, _, _, _ = _varlen_fa_fwd_op(q, k, v, cu_i32, int(window))
    return out
