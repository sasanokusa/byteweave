"""ByteWeave: Tokenizer-Free 2-Stage H-Net x Gated DeltaNet / Sparse MoE x MoD x Varlen JEPA.

All P0/P1/P2 audit fixes & extreme speedups integrated:
- Static-grid Triton `triton_varlen_conv4_silu` (zero fla_conv1d compile bug, zero 19 graph breaks/syncs).
- Zero-atomic coalesced Triton `triton_moe_combine_top2` + Blackwell `#172439` `safe_grouped_mm`.
- Static compile-time `max_out` + multi-segment small dummy tail (`K_tail=16`) + `mark_dynamic(chunk_idx, 0)`
  so `torch.compile` compiles ONCE and NEVER drops to eager mode.
- Precomputed RoPE `(cos, sin)` tables + `output_size=` on every `repeat_interleave` + zero `ce.item()` in forward.
- Unit-RMS manifold everywhere (`RMS(x0) = RMS(h_enc) = RMS(z1) = RMS(z2) = RMS(g_up) = 1.0`),
  depthwise conv init `1/sqrt(4) = 0.5`, proper per-stack residual scaling.
- Hard EMA reset (`p=1.0`, excluded from ratio_loss) after `EOS_BYTE` + STE clamp `>= 0.5` on `max_chunk_len`
  forced boundaries + mixed-batch `ratio_loss` (zero forced mid-Kanji splits!).
- Carbon sweet-spot `preset_2b_h2`: asymmetric `1+2L` local decoders (`d0=384, d1=512`, `3.0 x 2.35 = ~7.05 B/chk`)
  plus `preset_2b_h2_fast` (`d0=256 1+1L, ~7.95 B/chk`) and `preset_2b_h1` (`1-Stage, ~4.5 B/chk`).
"""
import inspect as _inspect
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import EOS_BYTE, PAD_BYTE, VOCAB_SIZE
from .kernels import (
    fast_byte_ce_zloss,
    safe_grouped_mm,
    triton_causal_chunk_plan,
    triton_flat_ema,
    triton_moe_combine_top2,
    triton_varlen_conv4_silu,
)

try:
    from torch.nn.attention.varlen import varlen_attn as _torch_varlen_attn
    HAS_VARLEN_ATTN = "window_size" in _inspect.signature(_torch_varlen_attn).parameters
except Exception:
    _torch_varlen_attn = None
    HAS_VARLEN_ATTN = False

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdr
    from fla.ops.utils import prepare_chunk_indices as _prepare_chunk_indices
    HAS_FLA = True
except Exception:
    _fla_gdr = None
    _prepare_chunk_indices = None
    HAS_FLA = False

K_TAIL_SEGS = 16  # Split dummy tail [total_m, m_cap) into 16 small segments so FlashAttn cost is negligible!


@dataclass
class ByteWeaveConfig:
    stages: int = 2
    vocab_size: int = VOCAB_SIZE
    eos_byte: int = EOS_BYTE

    # Stage 0 (Byte level)
    d0: int = 384
    n_enc0: int = 1
    n_dec0: int = 2
    swa_win0: int = 128
    target_bpc0: float = 3.0
    max_chunk0: int = 16

    # Stage 1 (Subword level, used when stages == 2)
    d1: int = 512
    n_enc1: int = 1
    n_dec1: int = 2
    swa_win1: int = 256
    target_bpc1: float = 2.35    # combined ~3.0 x 2.35 = ~7.05 B/chk
    max_chunk1: int = 16

    # Stage 2 (Main 2B-A0.18B Qwen3.5-MoE Backbone)
    d_model: int = 1024
    n_layers: int = 20
    full_attn_interval: int = 4  # 15 GDN + 5 Gated Full Attn
    n_attn_heads: int = 16
    n_kv_heads: int = 2
    head_dim: int = 64
    gdn_nk: int = 8
    gdn_nv: int = 16
    gdn_kd: int = 64
    gdn_vd: int = 64
    conv_kernel: int = 4
    partial_rotary_factor: float = 0.25
    rope_theta: float = 500000.0
    n_experts: int = 64
    top_k: int = 2
    moe_inter: int = 480
    shared_inter: int = 384

    # Regularization / Routing / Bucketing
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    ratio_weight: float = 0.25
    z_loss_coef: float = 1e-4
    use_utf8_prior: bool = True
    flush_on_eos: bool = True
    bucket_align: int = 256
    bucket_headroom: float = 1.12
    max_pos_cache: int = 16384

    # Pixel-V5 extensions (all default OFF -> 100% backward-compatible with Pixel-V4 checkpoints!)
    jepa_weight: float = 0.0          # Varlen chunk-space auxiliary JEPA weight (e.g. 0.05)
    jepa_horizon: int = 2             # Predict latent chunk z[t + horizon] from z[t]
    mod_mode: str = "none"            # "none" | "ffn_topk" (GDN-Preserving Selective MoD on SparseMoE)
    mod_capacity: float = 0.6875      # Top-K fraction (11/16 default Pareto sweet spot)
    mod_layers: str = "gdn"           # "gdn" (non-Full-Attn layers) | "all" | "even"
    mod_aux_weight: float = 0.01      # Causal aux_router BCE weight for inference-time sparse MoD
    mod_force_full_eval: bool = False # If True, eval runs dense-gated MLP; if False, causal aux_router sparse MoD
    mod_use_causal_mask_in_train: bool = False  # Set True during GRPO so train() matches eval() rollout bitwise!
    use_fp8: bool = False             # Optional torchao FP8 conversion (backbone mixer linears only)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ByteWeaveConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def preset_2b_h2(cls) -> "ByteWeaveConfig":
        """Carbon sweet-spot: 2-Stage H-Net (~7.05 B/chk) with asymmetric 1+2L local decoders (~15.5M shell)."""
        return cls(
            stages=2,
            d0=384, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=3.0, max_chunk0=16,
            d1=512, n_enc1=1, n_dec1=2, swa_win1=256, target_bpc1=2.35, max_chunk1=16,
        )

    @classmethod
    def preset_2b_h2_turbo(cls) -> "ByteWeaveConfig":
        """Extreme speed + asymmetric byte decoder: 2-Stage H-Net (~8.4 B/chk, d0=256 1+2L, d1=512 1+1L)."""
        return cls(
            stages=2,
            d0=256, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=3.0, max_chunk0=16,
            d1=512, n_enc1=1, n_dec1=1, swa_win1=256, target_bpc1=2.8, max_chunk1=16,
        )

    @classmethod
    def preset_2b_h2_fast(cls) -> "ByteWeaveConfig":
        """Maximum raw KB/s 2-Stage H-Net (~8.4 B/chk, lightweight 1+1L shells)."""
        return cls(
            stages=2,
            d0=256, n_enc0=1, n_dec0=1, swa_win0=128, target_bpc0=3.0, max_chunk0=16,
            d1=512, n_enc1=1, n_dec1=1, swa_win1=256, target_bpc1=2.8, max_chunk1=16,
        )

    @classmethod
    def preset_2b_h1(cls) -> "ByteWeaveConfig":
        """1-Stage H-Net (~4.5 B/chk) with asymmetric 1+2L byte decoder."""
        return cls(
            stages=1,
            d0=384, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=4.5, max_chunk0=32,
        )

    @classmethod
    def preset_2b_v5(
        cls,
        target_bpc: float = 12.0,
        jepa_weight: float = 0.15,
        mod_mode: str = "ffn_topk",
        mod_capacity: float = 0.5,
        mod_layers: str = "gdn",
        use_fp8: bool = False,
    ) -> "ByteWeaveConfig":
        """Pixel-V5 2B-A0.18B: 2-Stage H-Net + Varlen JEPA + GDN-Preserving Selective MoD."""
        if target_bpc <= 9.0:
            bpc0, bpc1, mc0, mc1 = 3.0, 2.8, 16, 16
        elif target_bpc <= 13.5:
            bpc0, bpc1, mc0, mc1 = 3.0, 4.0, 16, 24
        else:
            bpc0, bpc1, mc0, mc1 = 4.0, 4.0, 24, 24
        return cls(
            stages=2,
            d0=256, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=bpc0, max_chunk0=mc0,
            d1=512, n_enc1=1, n_dec1=1, swa_win1=256, target_bpc1=bpc1, max_chunk1=mc1,
            jepa_weight=jepa_weight, jepa_horizon=2,
            mod_mode=mod_mode, mod_capacity=mod_capacity, mod_layers=mod_layers,
            use_fp8=use_fp8,
        )

    @classmethod
    def preset_8b_v5(
        cls,
        target_bpc: float = 12.0,
        jepa_weight: float = 0.15,
        mod_mode: str = "ffn_topk",
        mod_capacity: float = 0.5,
        mod_layers: str = "gdn",
        use_fp8: bool = False,
    ) -> "ByteWeaveConfig":
        """Pixel-V5 ~7.9B-A0.88B Sparse MoE for 96 GB Blackwell (RTX PRO 6000)."""
        if target_bpc <= 9.0:
            bpc0, bpc1, mc0, mc1 = 3.0, 2.8, 16, 16
        elif target_bpc <= 13.5:
            bpc0, bpc1, mc0, mc1 = 3.0, 4.0, 16, 24
        else:
            bpc0, bpc1, mc0, mc1 = 4.0, 4.0, 24, 24
        return cls(
            stages=2,
            d0=256, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=bpc0, max_chunk0=mc0,
            d1=512, n_enc1=1, n_dec1=1, swa_win1=256, target_bpc1=bpc1, max_chunk1=mc1,
            d_model=1536, n_layers=24, full_attn_interval=4,
            n_attn_heads=24, n_kv_heads=4, head_dim=64,
            gdn_nk=12, gdn_nv=24, gdn_kd=64, gdn_vd=64,
            n_experts=64, top_k=2, moe_inter=1024, shared_inter=512,
            jepa_weight=jepa_weight, jepa_horizon=2,
            mod_mode=mod_mode, mod_capacity=mod_capacity, mod_layers=mod_layers,
            use_fp8=use_fp8,
        )

    @classmethod
    def preset_2b_v5_pareto(cls) -> "ByteWeaveConfig":
        """Carbon-audited Pareto sweet spot (2B-A0.20B, RTX PRO 6000): ~9.6 B/chk, rich d0=384/d1=512 shell, JEPA 0.05, GDN-MoD 11/16."""
        return cls(
            stages=2,
            d0=384, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=3.0, max_chunk0=12,
            d1=512, n_enc1=1, n_dec1=2, swa_win1=256, target_bpc1=3.2, max_chunk1=12,
            ratio_weight=0.75,
            jepa_weight=0.05, jepa_horizon=2,
            mod_mode="ffn_topk", mod_capacity=0.6875, mod_layers="gdn",
        )

    @classmethod
    def preset_7_5b_v5_pareto(cls) -> "ByteWeaveConfig":
        """Carbon-audited Flagship Pareto sweet spot (~7.56B-A0.55B, RTX PRO 6000 96GB):
        - Rich d0=384 (1+2L) + d1=768 (1+2L) shell (~31M, 2:1 bridge to d_model=1536)
        - head_dim=128 (12H/2KV, GDN 6K/12V x 128D) -> 2x RoPE pairs (16) & 2x GDN state (197K/layer) at 0 extra FLOPs!
        - ~9.6 B/chk (3.0 x 3.2), JEPA 0.05, GDN-Preserving MoD 11/16.
        """
        return cls(
            stages=2,
            d0=384, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=3.0, max_chunk0=12,
            d1=768, n_enc1=1, n_dec1=2, swa_win1=256, target_bpc1=3.2, max_chunk1=12,
            d_model=1536, n_layers=24, full_attn_interval=4,
            n_attn_heads=12, n_kv_heads=2, head_dim=128,
            gdn_nk=6, gdn_nv=12, gdn_kd=128, gdn_vd=128,
            n_experts=64, top_k=2, moe_inter=1024, shared_inter=512,
            ratio_weight=0.75,
            jepa_weight=0.05, jepa_horizon=2,
            mod_mode="ffn_topk", mod_capacity=0.6875, mod_layers="gdn",
        )

    @classmethod
    def preset_tiny(cls, stages: int = 2) -> "ByteWeaveConfig":
        return cls(
            stages=stages,
            d0=64, n_enc0=1, n_dec0=2, swa_win0=16,
            target_bpc0=2.8 if stages == 2 else 4.0, max_chunk0=12,
            d1=96, n_enc1=1, n_dec1=2, swa_win1=16, target_bpc1=2.5, max_chunk1=12,
            d_model=128, n_layers=4, full_attn_interval=2,
            n_attn_heads=4, n_kv_heads=2, head_dim=32,
            gdn_nk=2, gdn_nv=4, gdn_kd=32, gdn_vd=32,
            n_experts=8, top_k=2, moe_inter=64, shared_inter=64,
            bucket_align=32, max_pos_cache=512,
        )


# ======================================================================================
# Norms, Precomputed RoPE Cache & Varlen Primitives
# ======================================================================================

class ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * (1.0 + self.weight.to(x.dtype))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight.to(x.dtype)


def rms_norm_functional(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


class RoPECache(nn.Module):
    """Precomputed RoPE (cos, sin) lookup table — zero pow/outer/cos/sin per step!"""

    def __init__(self, max_pos: int, rope_dim: int, theta: float):
        super().__init__()
        self.max_pos = int(max_pos)
        self.rope_dim = int(rope_dim)
        self.theta = float(theta)
        inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
        pos = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_table", freqs.cos().to(torch.bfloat16), persistent=False)
        self.register_buffer("sin_table", freqs.sin().to(torch.bfloat16), persistent=False)

    def lookup(self, pos: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        p = pos.clamp(0, self.max_pos - 1).long()
        return self.cos_table[p].to(dtype), self.sin_table[p].to(dtype)


def compute_varlen_pos_and_seq_start(
    cu_seqlens: torch.Tensor, total_len: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync O(T) computation of per-token (pos_in_seq[T], seq_start[T]) using output_size=total_len."""
    dev = cu_seqlens.device
    n_seq = cu_seqlens.numel() - 1
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    seq_ids = torch.repeat_interleave(
        torch.arange(n_seq, device=dev, dtype=torch.int64), lens, output_size=total_len
    )
    seq_start = cu_seqlens[seq_ids].to(torch.int32)
    pos = torch.arange(total_len, device=dev, dtype=torch.int32) - seq_start
    return pos, seq_start


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rd = cos.size(-1) * 2
    x_r, x_p = x[..., :rd], x[..., rd:]
    x1, x2 = x_r[..., 0::2], x_r[..., 1::2]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    rot = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return torch.cat([rot, x_p], dim=-1)


def _varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_i32: torch.Tensor,
    max_len: int,
    window: int = -1,
) -> torch.Tensor:
    if HAS_VARLEN_ATTN and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        return _torch_varlen_attn(
            q, k, v, cu_i32, cu_i32, max_len, max_len,
            window_size=(window, 0), enable_gqa=(q.size(1) != k.size(1)),
        )
    outs = []
    rep = q.size(1) // k.size(1)
    cu_list = cu_i32.tolist()
    for i in range(len(cu_list) - 1):
        s, e = cu_list[i], cu_list[i + 1]
        L = e - s
        if L <= 0:
            continue
        qs = q[s:e].transpose(0, 1).unsqueeze(0)
        ks = k[s:e].repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0)
        vs = v[s:e].repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0)
        if window <= 0 or window >= L:
            o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)
        else:
            idx = torch.arange(L, device=q.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff <= window)
            o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask)
        outs.append(o.squeeze(0).transpose(0, 1))
    return torch.cat(outs, dim=0)


def _varlen_gdn_cpu_ref(q, k, v, g, b_raw, cu_long):
    T, Hk, Dk = q.shape
    Hv, Dv = v.size(1), v.size(2)
    rep = Hv // Hk
    qf = F.normalize(q.float(), dim=-1).repeat_interleave(rep, dim=1)
    kf = F.normalize(k.float(), dim=-1).repeat_interleave(rep, dim=1)
    vf = v.float()
    beta = torch.sigmoid(b_raw.float())
    decay = torch.exp(g.float())
    out = torch.zeros_like(vf)
    cu_list = cu_long.tolist()
    scale = Dk ** -0.5
    for s_i in range(len(cu_list) - 1):
        st, ed = cu_list[s_i], cu_list[s_i + 1]
        S = torch.zeros((Hv, Dk, Dv), device=q.device, dtype=torch.float32)
        for t in range(st, ed):
            S = S * decay[t].view(Hv, 1, 1)
            kv_mem = torch.einsum("hd,hdv->hv", kf[t], S)
            delta = (vf[t] - kv_mem) * beta[t].unsqueeze(-1)
            S = S + torch.einsum("hd,hv->hdv", kf[t], delta)
            out[t] = torch.einsum("hd,hdv->hv", qf[t] * scale, S)
    return out.to(v.dtype)


# ======================================================================================
# Local Varlen Block (Zero-Graph-Break Triton Conv4+SiLU + Sliding-Window FA + SwiGLU)
# ======================================================================================

class VarlenLocalBlock(nn.Module):
    def __init__(self, d: int, head_dim: int = 64, n_kv: int = 2, window: int = 128, conv_k: int = 4, eps: float = 1e-6):
        super().__init__()
        self.d = d
        self.hd = min(head_dim, d)
        self.nh = max(1, d // self.hd)
        self.nkv = n_kv if (self.nh >= n_kv and self.nh % n_kv == 0) else 1
        self.window = window
        self.in_norm = ZeroCenteredRMSNorm(d, eps=eps)
        # Depthwise K=4 fan-in scaling 1/sqrt(4) = 0.5 (fixes P0-3 50x attenuation!)
        self.conv_w = nn.Parameter(torch.randn(d, conv_k) * (1.0 / math.sqrt(conv_k)))
        self.qkv_proj = nn.Linear(d, (self.nh + 2 * self.nkv) * self.hd, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.hd, eps=eps)
        self.k_norm = ZeroCenteredRMSNorm(self.hd, eps=eps)
        self.o_proj = nn.Linear(self.nh * self.hd, d, bias=False)
        self.post_norm = ZeroCenteredRMSNorm(d, eps=eps)
        inter = d * 2
        self.mlp_gu = nn.Linear(d, 2 * inter, bias=False)
        self.mlp_dn = nn.Linear(inter, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cu_i32: torch.Tensor,
        seq_start: torch.Tensor,
        max_len: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        T = x.size(0)
        r = triton_varlen_conv4_silu(self.in_norm(x), self.conv_w, seq_start)
        qkv = self.qkv_proj(r)
        q, k, v = qkv.split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], dim=-1)
        q = apply_partial_rope(self.q_norm(q.view(T, self.nh, self.hd)), cos, sin)
        k = apply_partial_rope(self.k_norm(k.view(T, self.nkv, self.hd)), cos, sin)
        v = v.view(T, self.nkv, self.hd)
        o = _varlen_attention(q, k, v, cu_i32, max_len, window=self.window)
        x = x + self.o_proj(o.reshape(T, self.nh * self.hd))
        r2 = self.post_norm(x)
        g, u = self.mlp_gu(r2).chunk(2, dim=-1)
        return x + self.mlp_dn(F.silu(g) * u)


class VarlenLocalStack(nn.Module):
    def __init__(self, n_layers: int, d: int, window: int, max_pos: int = 16384, rope_theta: float = 10000.0, eps: float = 1e-6):
        super().__init__()
        self.n_layers = n_layers
        hd = 64 if d >= 128 else 32
        rope_dim = max(8, (hd // 2) & ~1)
        self.rope_cache = RoPECache(max_pos, rope_dim, rope_theta)
        self.layers = nn.ModuleList([
            VarlenLocalBlock(d, head_dim=hd, n_kv=2, window=window, eps=eps)
            for _ in range(n_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        cu_i32: torch.Tensor,
        seq_start: torch.Tensor,
        max_len: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, cu_i32, seq_start, max_len, cos, sin)
        return x


# ======================================================================================
# Main 2B-A0.18B Qwen3.5-MoE Varlen Backbone (15 GDN + 5 Gated Full Attn, 64E Top-2)
# ======================================================================================

class VarlenGDNLayer(nn.Module):
    def __init__(self, cfg: ByteWeaveConfig):
        super().__init__()
        d = cfg.d_model
        self.nk, self.nv = cfg.gdn_nk, cfg.gdn_nv
        self.kd, self.vd = cfg.gdn_kd, cfg.gdn_vd
        self.k_dim = self.nk * self.kd
        self.v_dim = self.nv * self.vd
        self.conv_dim = 2 * self.k_dim + self.v_dim
        self.in_proj_qkvz = nn.Linear(d, self.conv_dim + self.v_dim, bias=False)
        self.in_proj_ba = nn.Linear(d, 2 * self.nv, bias=False)
        # Depthwise K=4 fan-in scaling 1/sqrt(4) = 0.5 (fixes P0-3 50x attenuation!)
        self.conv_weight = nn.Parameter(torch.randn(self.conv_dim, cfg.conv_kernel) * (1.0 / math.sqrt(cfg.conv_kernel)))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nv).uniform_(1.0, 16.0)))
        self.dt_bias = nn.Parameter(torch.ones(self.nv))
        self.norm = RMSNorm(self.vd, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.v_dim, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cu_long: torch.Tensor,
        seq_start: torch.Tensor,
        chunk_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        T = x.size(0)
        qkv, z = self.in_proj_qkvz(x).split([self.conv_dim, self.v_dim], dim=-1)
        b_raw, a_raw = self.in_proj_ba(x).chunk(2, dim=-1)
        qkv_c = triton_varlen_conv4_silu(qkv, self.conv_weight, seq_start)
        q, k, v = qkv_c.split([self.k_dim, self.k_dim, self.v_dim], dim=-1)
        g = -self.A_log.float().exp() * F.softplus(a_raw.float() + self.dt_bias.float())

        if HAS_FLA and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            q4 = q.view(1, T, self.nk, self.kd)
            k4 = k.view(1, T, self.nk, self.kd)
            v4 = v.view(1, T, self.nv, self.vd)
            o, _ = _fla_gdr(
                q4, k4, v4,
                g=g.unsqueeze(0),
                beta=b_raw.unsqueeze(0),
                use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                cu_seqlens=cu_long,
                chunk_indices=chunk_indices,
            )
            o = o.view(T, self.nv, self.vd)
        else:
            o = _varlen_gdn_cpu_ref(
                q.view(T, self.nk, self.kd),
                k.view(T, self.nk, self.kd),
                v.view(T, self.nv, self.vd),
                g, b_raw, cu_long,
            )
        o = self.norm(o) * F.silu(z.view(T, self.nv, self.vd))
        return self.out_proj(o.reshape(T, self.v_dim))


class VarlenGatedAttnLayer(nn.Module):
    def __init__(self, cfg: ByteWeaveConfig):
        super().__init__()
        d = cfg.d_model
        self.nh, self.nkv, self.hd = cfg.n_attn_heads, cfg.n_kv_heads, cfg.head_dim
        self.qkvg_proj = nn.Linear(d, (2 * self.nh + 2 * self.nkv) * self.hd, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.hd, eps=cfg.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.hd, eps=cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.nh * self.hd, d, bias=False)

    def forward(self, x: torch.Tensor, cu_i32: torch.Tensor, max_len: int, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        T = x.size(0)
        qg, k, v = self.qkvg_proj(x).split(
            [2 * self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], dim=-1
        )
        q, gate = qg.view(T, self.nh, 2 * self.hd).chunk(2, dim=-1)
        k = k.view(T, self.nkv, self.hd)
        v = v.view(T, self.nkv, self.hd)
        q = apply_partial_rope(self.q_norm(q), cos, sin)
        k = apply_partial_rope(self.k_norm(k), cos, sin)
        o = _varlen_attention(q, k, v, cu_i32, max_len, window=-1)
        o = o * torch.sigmoid(gate)
        return self.o_proj(o.reshape(T, self.nh * self.hd))


class VarlenSparseMoE(nn.Module):
    def __init__(self, cfg: ByteWeaveConfig):
        super().__init__()
        d = cfg.d_model
        self.n_exp = cfg.n_experts
        self.top_k = cfg.top_k
        self.moe_inter = cfg.moe_inter
        self.gate = nn.Linear(d, self.n_exp, bias=False)
        # persistent=True so weights_only=True milestone checkpoints preserve learned aux_bias (Carbon B-1 fix!)
        self.register_buffer("aux_bias", torch.zeros(self.n_exp, dtype=torch.float32), persistent=True)
        self.register_buffer("aux_load_accum", torch.zeros(self.n_exp, dtype=torch.float32), persistent=False)
        self.gate_up_proj = nn.Parameter(torch.randn(self.n_exp, 2 * self.moe_inter, d) * cfg.initializer_range)
        self.down_proj = nn.Parameter(torch.randn(self.n_exp, d, self.moe_inter) * cfg.initializer_range)
        self.shared_gate_up = nn.Linear(d, 2 * cfg.shared_inter, bias=False)
        self.shared_down = nn.Linear(cfg.shared_inter, d, bias=False)
        self.shared_gate = nn.Linear(d, 1, bias=False)

    def forward(self, x: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        T, D = x.shape
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        scores = probs + self.aux_bias
        _, top_idx = torch.topk(scores, self.top_k, dim=-1)
        top_w = torch.gather(probs, -1, top_idx)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)

        flat_idx = top_idx.reshape(-1)
        counts_f = torch.histc(flat_idx.float(), bins=self.n_exp, min=0, max=self.n_exp - 1)
        if self.training:
            with torch.no_grad():
                if token_mask is not None:
                    # Exclude spilled dummy tail / PAD chunks from aux_load_accum (Carbon P0 #3 fix!)
                    tm = token_mask.unsqueeze(-1).expand(-1, self.top_k).reshape(-1).float()
                    counts_real = torch.zeros(self.n_exp, device=x.device, dtype=torch.float32)
                    counts_real.scatter_add_(0, flat_idx.long(), tm)
                    self.aux_load_accum.add_(counts_real)
                else:
                    self.aux_load_accum.add_(counts_f)

        if x.is_cuda and hasattr(torch, "_grouped_mm") and x.dtype == torch.bfloat16:
            counts_i32 = counts_f.to(torch.int32)
            zero_mask = (counts_i32 == 0)
            offs = counts_i32.cumsum(0).to(torch.int32)
            order = torch.argsort(flat_idx.to(torch.int32), stable=False)
            tok_ids = (order // self.top_k).long()
            x_perm = x[tok_ids]
            gu = safe_grouped_mm(x_perm, self.gate_up_proj, offs, zero_mask)
            g, u = gu.chunk(2, dim=-1)
            y_perm = safe_grouped_mm(F.silu(g) * u, self.down_proj, offs, zero_mask)
            # Zero-atomic coalesced Top-2 combine (P1-3)!
            out = triton_moe_combine_top2(y_perm, order, top_w)
        else:
            out = torch.zeros_like(x)
            for e in range(self.n_exp):
                mask = top_idx == e
                if not mask.any():
                    continue
                t_idx, k_pos = torch.where(mask)
                xe = x[t_idx]
                gu = F.linear(xe, self.gate_up_proj[e])
                g, u = gu.chunk(2, dim=-1)
                ye = F.linear(F.silu(g) * u, self.down_proj[e])
                out.index_add_(0, t_idx, ye * top_w[t_idx, k_pos].unsqueeze(-1))

        sg, su = self.shared_gate_up(x).chunk(2, dim=-1)
        sy = self.shared_down(F.silu(sg) * su) * torch.sigmoid(self.shared_gate(x))
        return out + sy


class VarlenBackboneBlock(nn.Module):
    def __init__(self, cfg: ByteWeaveConfig, is_full_attn: bool, use_mod: bool = False):
        super().__init__()
        self.is_full_attn = is_full_attn
        self.use_mod = use_mod
        self.mod_capacity = float(cfg.mod_capacity)
        self.mod_force_full_eval = bool(cfg.mod_force_full_eval)
        self.mod_use_causal_mask_in_train = bool(cfg.mod_use_causal_mask_in_train)
        self.in_norm = ZeroCenteredRMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mixer = VarlenGatedAttnLayer(cfg) if is_full_attn else VarlenGDNLayer(cfg)
        self.post_norm = ZeroCenteredRMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = VarlenSparseMoE(cfg)
        if use_mod:
            # bias=False eliminates unbounded positive bias drift + vanishing sigmoid gradient (Carbon P0 #2 fix!)
            self.mod_router = nn.Linear(cfg.d_model, 1, bias=False)
            self.mod_aux_router = nn.Linear(cfg.d_model, 1, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        cu_i32: torch.Tensor,
        cu_long: torch.Tensor,
        seq_start: torch.Tensor,
        chunk_indices: Optional[torch.Tensor],
        max_len: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        real_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # 1. Sequence mixer ALWAYS runs on 100% of tokens (preserves GDN linear-RNN state & Full Attn exact recall!)
        r = self.in_norm(x)
        if self.is_full_attn:
            x = x + self.mixer(r, cu_i32, max_len, cos, sin)
        else:
            x = x + self.mixer(r, cu_long, seq_start, chunk_indices)

        # 2. MoE FFN — optionally routed with GDN-Preserving Selective MoD
        if not self.use_mod:
            x = x + self.mlp(self.post_norm(x), token_mask=real_mask)
            return x, None

        h_post = self.post_norm(x)
        if self.training and (not self.mod_use_causal_mask_in_train):
            T = x.size(0)
            # Align k to multiple of 16 while staying static per m_cap bucket (Carbon P0 #1/#3 fix!)
            k = min(T, max(16, ((int(T * self.mod_capacity) + 15) // 16) * 16))
            r_logits = self.mod_router(h_post).squeeze(-1).float()
            if real_mask is not None:
                r_scores = torch.where(real_mask, r_logits, torch.full_like(r_logits, -1e4))
            else:
                r_scores = r_logits
            _, top_idx = torch.topk(r_scores, k, dim=0, sorted=False)
            with torch.no_grad():
                in_topk = torch.zeros_like(r_scores)
                in_topk.scatter_(0, top_idx, 1.0)
            aux_logits = self.mod_aux_router(h_post.detach()).squeeze(-1).float()
            # Calibrated pos_weight=(1-c)/c so Bayes-optimal eval threshold is exact at logit=0.0 for ANY capacity c! (Carbon P0 #3)
            pos_w = torch.tensor((1.0 - self.mod_capacity) / max(self.mod_capacity, 1e-4), device=x.device, dtype=torch.float32)
            bce_raw = F.binary_cross_entropy_with_logits(aux_logits, in_topk, pos_weight=pos_w, reduction="none")
            if real_mask is not None:
                rm_f = real_mask.float()
                rm_den = rm_f.sum().clamp(min=1.0)
                mod_bce = (bce_raw * rm_f).sum() / rm_den
                # Mild router z-loss keeps r_logits centered near 0 so tanh gate never saturates (Carbon P0 #2)
                mod_z = (r_logits.pow(2) * rm_f).sum() / rm_den
            else:
                mod_bce = bce_raw.mean()
                mod_z = r_logits.pow(2).mean()
            mod_aux = mod_bce + 1e-3 * mod_z

            # Run heavy 64E SparseMoE ONLY on the K selected tokens (masking dummy tokens out of aux_load_accum!)
            x_sel = h_post.index_select(0, top_idx)
            sel_real = real_mask.index_select(0, top_idx) if real_mask is not None else None
            y_sel = self.mlp(x_sel, token_mask=sel_real)
            # Unit-centered bounded gate [0.5, 1.5] (1.0 at init, zero 0.5x attenuation, exact 0.0 on spilled dummy tokens!)
            r_sel = r_logits.index_select(0, top_idx)
            w_sel_f = 1.0 + 0.5 * torch.tanh(r_sel)
            if sel_real is not None:
                w_sel_f = w_sel_f * sel_real.float()
            w_sel = w_sel_f.unsqueeze(-1).to(y_sel.dtype)
            x = x.index_add(0, top_idx, y_sel * w_sel)
            return x, mod_aux

        # Eval / inference / GRPO on-policy train: 100% strictly causal per-token routing (r_t(theta_old) == 1.000!)
        if self.mod_force_full_eval and (not self.training):
            r_all = self.mod_router(h_post).squeeze(-1).float()
            w = (1.0 + 0.5 * torch.tanh(r_all)).unsqueeze(-1).to(x.dtype)
            if real_mask is not None:
                w = w * real_mask.unsqueeze(-1).to(x.dtype)
            x = x + w * self.mlp(h_post, token_mask=real_mask)
            return x, None

        sel_mask = self.mod_aux_router(h_post).squeeze(-1) > 0.0
        if real_mask is not None:
            sel_mask = sel_mask & real_mask
        sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(-1)
        if sel_idx.numel() > 0:
            x_sel = h_post.index_select(0, sel_idx)
            y_sel = self.mlp(x_sel, token_mask=None)
            r_sel = self.mod_router(x_sel).squeeze(-1).float()
            w_sel = (1.0 + 0.5 * torch.tanh(r_sel)).unsqueeze(-1).to(y_sel.dtype)
            x = x.index_add(0, sel_idx, y_sel * w_sel)
        return x, None


class ByteWeaveBackbone(nn.Module):
    def __init__(self, cfg: ByteWeaveConfig):
        super().__init__()
        self.cfg = cfg
        rope_dim = max(8, int(cfg.head_dim * cfg.partial_rotary_factor) & ~1)
        self.rope_cache = RoPECache(cfg.max_pos_cache, rope_dim, cfg.rope_theta)
        layers = []
        n_mod = 0
        for i in range(cfg.n_layers):
            is_full = ((i + 1) % cfg.full_attn_interval == 0)
            use_mod = False
            if cfg.mod_mode == "ffn_topk":
                if cfg.mod_layers == "all":
                    use_mod = True
                elif cfg.mod_layers == "even":
                    use_mod = (not is_full) and (i % 2 == 0)
                else:  # "gdn" default: all non-Full-Attn layers
                    use_mod = not is_full
            if use_mod:
                n_mod += 1
            layers.append(VarlenBackboneBlock(cfg, is_full_attn=is_full, use_mod=use_mod))
        self.layers = nn.ModuleList(layers)
        self.n_mod_layers = n_mod
        self.norm = ZeroCenteredRMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cu_i32: torch.Tensor,
        cu_long: torch.Tensor,
        seq_start: torch.Tensor,
        chunk_indices: Optional[torch.Tensor],
        max_len: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        real_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        mod_aux_sum: Optional[torch.Tensor] = None
        for layer in self.layers:
            x, aux_i = layer(x, cu_i32, cu_long, seq_start, chunk_indices, max_len, cos, sin, real_mask=real_mask)
            if aux_i is not None:
                mod_aux_sum = aux_i if mod_aux_sum is None else (mod_aux_sum + aux_i)
        mod_aux = (mod_aux_sum / float(self.n_mod_layers)) if (mod_aux_sum is not None and self.n_mod_layers > 0) else None
        return self.norm(x), mod_aux


class AuxLossFreeRouterController:
    def __init__(self, backbone: ByteWeaveBackbone, gamma: float = 2e-3, clamp: float = 4.0):
        self.gamma = gamma
        self.clamp = clamp
        bb = backbone._orig_mod if hasattr(backbone, "_orig_mod") else backbone
        self.moes: List[VarlenSparseMoE] = [layer.mlp for layer in bb.layers]
        self.step_count = 0

    @torch.no_grad()
    def step(self, decay_factor: float = 1.0) -> dict:
        max_ratios = []
        dead_total = 0
        entropies = []
        for moe in self.moes:
            counts = moe.aux_load_accum
            tot = counts.sum().item()
            if tot > 0:
                mean_load = tot / moe.n_exp
                probs = counts / tot
                ent = -(probs * probs.clamp(min=1e-12).log()).sum().item() / math.log(moe.n_exp)
                entropies.append(ent)
                max_ratios.append((counts.max() / max(mean_load, 1e-6)).item())
                dead_total += int((counts == 0).sum().item())
                if decay_factor > 0.0:
                    diff = mean_load - counts
                    moe.aux_bias.add_(torch.sign(diff), alpha=self.gamma * decay_factor)
                    moe.aux_bias.sub_(moe.aux_bias.mean())
                    # Keep constant clamp (NEVER shrink clamp * decay_factor or zero aux_bias in final WSD steps! Carbon B-1)
                    moe.aux_bias.clamp_(-self.clamp, self.clamp)
                counts.zero_()
        self.step_count += 1
        return {
            "moe_max_load": round(sum(max_ratios) / max(len(max_ratios), 1), 2),
            "moe_entropy": round(sum(entropies) / max(len(entropies), 1), 4),
            "moe_dead": dead_total,
        }

    def state_dict(self) -> dict:
        return {
            "step_count": self.step_count,
            "biases": [m.aux_bias.detach().cpu() for m in self.moes],
        }

    def load_state_dict(self, st: dict):
        self.step_count = int(st.get("step_count", 0))
        for m, b in zip(self.moes, st.get("biases", [])):
            m.aux_bias.copy_(b.to(device=m.aux_bias.device, dtype=m.aux_bias.dtype))


# ======================================================================================
# Strictly-Causal UTF-8 Prior + Scale-Invariant Dynamic Chunking Stage (Zero-Recompile!)
# ======================================================================================

def _normal_quantile(p: float) -> float:
    return math.sqrt(2.0) * float(torch.erfinv(torch.tensor(2.0 * p - 1.0, device="cpu")).item())


def _compute_utf8_causal_prior_impl(flat_ids: torch.Tensor, eos_byte: int) -> torch.Tensor:
    b = flat_ids.reshape(-1)
    is_cont = (b >= 0x80) & (b <= 0xBF)
    is_lead = (b >= 0xC0) & (b <= 0xF7)
    is_ws = (b == 0x20) | (b == 0x0A) | (b == 0x09) | (b == eos_byte)
    prev_ws = torch.zeros_like(is_ws)
    if b.numel() > 1:
        prev_ws[1:] = is_ws[:-1]
    # Strictly causal (zero future/cross-row mean!) and naturally zero-sum per 3-byte JA char (+0.60 - 2*0.30 = 0.0)
    return 0.60 * is_lead.float() + 0.35 * (prev_ws & (~is_ws)).float() - 0.30 * is_cont.float() - 0.04


_COMPILED_UTF8_PRIOR = None


def compute_utf8_causal_prior(byte_ids: torch.Tensor, eos_byte: int = EOS_BYTE) -> torch.Tensor:
    global _COMPILED_UTF8_PRIOR
    if byte_ids.is_cuda:
        if _COMPILED_UTF8_PRIOR is None:
            _COMPILED_UTF8_PRIOR = torch.compile(_compute_utf8_causal_prior_impl)
        return _COMPILED_UTF8_PRIOR(byte_ids, eos_byte)
    return _compute_utf8_causal_prior_impl(byte_ids, eos_byte)


def _router_logits_impl(h_real: torch.Tensor, qkl_w: torch.Tensor, qkl_b: torch.Tensor, cos_scale: torch.Tensor, r_dim: int):
    h_norm = rms_norm_functional(h_real)
    qkl = F.linear(h_norm, qkl_w, qkl_b)
    q, k, lin = qkl.split([r_dim, r_dim, 1], dim=-1)
    qf = F.normalize(q.float(), dim=-1, eps=1e-6)
    kf = F.normalize(k.float(), dim=-1, eps=1e-6)
    k_prev = torch.roll(kf, shifts=1, dims=0)
    cos_dissim = -(qf * k_prev).sum(dim=-1)
    logits = lin.squeeze(-1).float() + cos_scale.float() * cos_dissim
    return h_norm, logits


def _unpack_combine_impl(
    g_smooth: torch.Tensor,
    global_cid: torch.Tensor,
    b_real: torch.Tensor,
    p_eff: torch.Tensor,
    h_enc_real: torch.Tensor,
    res_scale: torch.Tensor,
    pos_emb_w: torch.Tensor,
    pos_in_chunk: torch.Tensor,
) -> torch.Tensor:
    g_up = g_smooth[global_cid]
    c_tok = torch.where(b_real, p_eff, 1.0 - p_eff)
    ste_tok = (c_tok + (1.0 - c_tok).detach()).to(g_up.dtype).unsqueeze(-1)
    h_skip = rms_norm_functional(h_enc_real)
    return h_skip + res_scale.to(g_up.dtype) * (g_up * ste_tok) + F.embedding(pos_in_chunk, pos_emb_w)


_COMPILED_ROUTER_LOGITS = None
_COMPILED_UNPACK_COMBINE = None


def _build_split_tail_cu(cu_real_out: torch.Tensor, total_m: int, m_cap: int, k_tail: int = K_TAIL_SEGS) -> torch.Tensor:
    """Append k_tail small non-empty dummy tail segments spanning [total_m, m_cap) (eliminates quadratic tail waste!)."""
    rem = m_cap - total_m
    assert rem >= k_tail, f"m_cap={m_cap} must be >= total_m + k_tail ({total_m + k_tail})"
    base = rem // k_tail
    extra = rem % k_tail
    lens = [base + (1 if i < extra else 0) for i in range(k_tail)]
    tail_ends = torch.tensor(lens, device=cu_real_out.device, dtype=torch.int32).cumsum(0).to(torch.int32) + total_m
    return torch.cat([cu_real_out, tail_ends], dim=0)


class DynamicChunkStage(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_enc: int,
        n_dec: int,
        swa_win: int,
        target_bpc: float,
        max_chunk_len: int,
        bucket_align: int = 256,
        bucket_headroom: float = 1.12,
        use_utf8_prior: bool = False,
        max_pos_cache: int = 16384,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.target_bpc = float(target_bpc)
        self.max_chunk_len = int(max_chunk_len)
        self.bucket_align = int(bucket_align)
        self.bucket_headroom = float(bucket_headroom)
        self.use_utf8_prior = bool(use_utf8_prior)

        self.encoder = VarlenLocalStack(n_enc, d_in, window=swa_win, max_pos=max_pos_cache, eps=eps)
        self.decoder = VarlenLocalStack(n_dec, d_in, window=swa_win, max_pos=max_pos_cache, eps=eps)

        # Fused low-dim router projection (2 * r_dim + 1): 6x faster than 2x full-rank d_in x d_in GEMMs!
        self.r_dim = min(64, d_in)
        self.r_qkl = nn.Linear(d_in, 2 * self.r_dim + 1, bias=True)
        self.cos_scale = nn.Parameter(torch.tensor(1.5))
        self.prior_scale = nn.Parameter(torch.tensor(0.5 if use_utf8_prior else 0.0))

        # Scale-invariant normal-quantile init accounting for both linear std (0.5) & cos_dissim std!
        logit_std = 0.5
        cos_std = 1.5 / math.sqrt(self.r_dim)
        tot_std = math.sqrt(logit_std * logit_std + cos_std * cos_std)
        with torch.no_grad():
            nn.init.normal_(self.r_qkl.weight[: 2 * self.r_dim], mean=0.0, std=0.02)
            nn.init.normal_(self.r_qkl.weight[2 * self.r_dim :], mean=0.0, std=logit_std / math.sqrt(d_in))
            nn.init.zeros_(self.r_qkl.bias)
            target_p = min(max(1.0 / target_bpc, 0.05), 0.90)
            init_bias = -tot_std * _normal_quantile(1.0 - target_p)
            self.r_qkl.bias[2 * self.r_dim] = init_bias

        self.up_proj = nn.Linear(d_in, d_out, bias=False)
        self.down_proj = nn.Linear(d_out, d_in, bias=False)
        # Dynamic pos_in_chunk_emb sizing eliminates 15..23 aliasing when max_chunk_len > 16 (Carbon P1 #6)
        self.n_pos_emb = max(16, int(max_chunk_len))
        self.pos_in_chunk_emb = nn.Embedding(self.n_pos_emb, d_in)
        nn.init.normal_(self.pos_in_chunk_emb.weight, std=0.15)
        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def _compute_bucket_cap(self, total_m: int, expected_m: int) -> int:
        # Tight coarse-step bucketing (align=2048 on large batches -> ~2.7% avg tail waste & <=6 buckets!)
        min_req = total_m + K_TAIL_SEGS
        step = max(self.bucket_align, 2048 if expected_m >= 8192 else self.bucket_align)
        return ((min_req + step - 1) // step) * step

    def forward_encode_and_pack(
        self,
        x_buf: torch.Tensor,
        cu_in: torch.Tensor,
        seq_start_in: torch.Tensor,
        pos_in: torch.Tensor,
        max_in: int,
        n_real_seqs: int,
        n_real_toks: int,
        expected_out_m: int,
        static_max_out: int,
        utf8_prior: Optional[torch.Tensor] = None,
        eos_mask: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, dict]:
        # 1. Local causal encoder on static buffer using precomputed RoPE table (zero pow/cos/sin!)
        enc_mod = self.encoder._orig_mod if hasattr(self.encoder, "_orig_mod") else self.encoder
        cos_in, sin_in = enc_mod.rope_cache.lookup(pos_in, x_buf.dtype)
        h_enc = self.encoder(x_buf, cu_in, seq_start_in, max_in, cos_in, sin_in)
        h_real = h_enc[:n_real_toks]

        # 2. Strictly-causal boundary probabilities on real tokens (fused + compiled!)
        global _COMPILED_ROUTER_LOGITS
        if h_real.is_cuda and getattr(self, "_use_compiled_router", False):
            if _COMPILED_ROUTER_LOGITS is None:
                _COMPILED_ROUTER_LOGITS = torch.compile(_router_logits_impl, dynamic=True)
            h_norm, logits = _COMPILED_ROUTER_LOGITS(h_real, self.r_qkl.weight, self.r_qkl.bias, self.cos_scale, self.r_dim)
        else:
            h_norm, logits = _router_logits_impl(h_real, self.r_qkl.weight, self.r_qkl.bias, self.cos_scale, self.r_dim)
        if self.use_utf8_prior and utf8_prior is not None:
            logits = logits + self.prior_scale.float() * utf8_prior[:n_real_toks]

        cu_real = cu_in[: n_real_seqs + 1]
        is_start = torch.zeros(n_real_toks, device=x_buf.device, dtype=torch.bool)
        is_start[cu_real[:-1].long()] = True

        # Hard reset on BOTH sequence starts AND first token after EOS_BYTE (fixes P0-4 cross-doc EMA bleed!)
        after_eos = torch.zeros_like(is_start)
        if eos_mask is not None and n_real_toks > 1:
            after_eos[1:] = eos_mask[: n_real_toks - 1].bool()
        hard_reset = is_start | after_eos

        p_raw = torch.sigmoid(logits)
        p_real = torch.where(hard_reset, torch.ones_like(p_raw), p_raw)
        b_raw = (p_real >= 0.5)
        if pad_mask is not None:
            # Never spawn boundaries on right-padded PAD_BYTE slots (P2-3.4 JBLiMP fix!)
            b_raw = b_raw & (~pad_mask[:n_real_toks])

        # 3. Single-launch Triton strictly-causal chunk planner (suppresses hit_max inside PAD tails! Carbon P0 D-1)
        b_real, pos_in_chunk, loc_cid, row_counts = triton_causal_chunk_plan(
            b_raw, cu_real, max_chunk_len=self.max_chunk_len, max_pos_emb=self.n_pos_emb,
            eos_mask=eos_mask, pad_mask=pad_mask,
        )

        # Clamp forced max_chunk_len boundaries to >= 0.5 via STE (fixes P0-4 50x backbone grad starvation!)
        forced_max = b_real & (~b_raw) & (~hard_reset)
        p_eff = torch.where(forced_max, 0.5 + (p_real - p_real.detach()), p_real)

        # 4. Mixed-batch H-Net Eq. 10 ratio loss excluding hard_reset & PAD slots (fixes P2-1 mid-Kanji split!)
        valid_rat = ~hard_reset
        if pad_mask is not None:
            valid_rat = valid_rat & (~pad_mask[:n_real_toks])
        vf = valid_rat.float()
        v_denom = vf.sum().clamp(min=1.0)
        F_batch = (b_real.float() * vf).sum() / v_denom
        G_batch = (p_real.float() * vf).sum() / v_denom
        N = self.target_bpc
        ratio_loss = (N / (N - 1.0)) * ((N - 1.0) * F_batch * G_batch + (1.0 - F_batch) * (1.0 - G_batch))

        # 5. Pack selected chunks into unit-RMS static-bucketed buffer (M_cap, d_out) with 16-way split dummy tail!
        sel_idx = torch.nonzero(b_real, as_tuple=False).squeeze(-1)
        total_m = int(sel_idx.numel())
        m_cap = self._compute_bucket_cap(total_m, expected_out_m)

        # Unit-RMS upward bridge (fixes P0-3 75x Layer-0 grad amplification!)
        z_sel = rms_norm_functional(self.up_proj(h_norm[sel_idx]))
        z_buf = torch.zeros((m_cap, self.d_out), device=x_buf.device, dtype=x_buf.dtype)
        z_buf[:total_m] = z_sel

        cu_real_out = torch.zeros(n_real_seqs + 1, device=x_buf.device, dtype=torch.int32)
        cu_real_out[1:] = row_counts.cumsum(0).to(torch.int32)
        cu_out = _build_split_tail_cu(cu_real_out, total_m, m_cap, k_tail=K_TAIL_SEGS)
        cu_out_long = cu_out.long()

        # Static compile-time max_out (fixes P0-1 32-recompile eager fallback!)
        # Safety check: in rare evaluation/warmup cases where a single sequence exceeds static_max_out,
        # bump to next multiple of 1024; during steady-state training static_max_out is 100% constant!
        max_out = static_max_out
        if total_m > 0 and (m_cap - total_m) // K_TAIL_SEGS + 1 > max_out:
            max_out = (((m_cap - total_m) // K_TAIL_SEGS + 1024) // 1024) * 1024

        seq_ids = torch.repeat_interleave(
            torch.arange(n_real_seqs, device=x_buf.device, dtype=torch.int64),
            (cu_real[1:] - cu_real[:-1]).long(),
            output_size=n_real_toks,
        )
        global_cid = cu_real_out[seq_ids].long() + loc_cid.long()

        eos_out = None
        if eos_mask is not None:
            eos_out = torch.zeros(total_m, device=x_buf.device, dtype=torch.bool)
            eos_out.index_put_((global_cid,), eos_mask[:n_real_toks].bool(), accumulate=True)

        pad_out = None
        if pad_mask is not None:
            # A chunk is pad only if its start token is PAD_BYTE
            pad_out = pad_mask[:n_real_toks][sel_idx]

        ctx = {
            "h_enc": h_enc,
            "b_real": b_real,
            "p_eff": p_eff,
            "sel_idx": sel_idx,
            "pos_in_chunk": pos_in_chunk,
            "global_cid": global_cid,
            "total_m": total_m,
            "n_real_toks": n_real_toks,
            "n_buf": x_buf.size(0),
            "ratio_loss": ratio_loss,
            "avg_bpc": float(n_real_toks) / max(float(total_m), 1.0),
            "eos_out": eos_out,
            "pad_out": pad_out,
            "cu_in": cu_in,
            "seq_start_in": seq_start_in,
            "max_in": max_in,
            "cos_in": cos_in,
            "sin_in": sin_in,
        }
        return z_buf, cu_out, cu_out_long, max_out, ctx

    def forward_unpack_and_decode(self, g_buf: torch.Tensor, ctx: dict) -> torch.Tensor:
        total_m = ctx["total_m"]
        n_real_toks = ctx["n_real_toks"]
        n_buf = ctx["n_buf"]
        h_enc = ctx["h_enc"]
        b_real = ctx["b_real"]
        p_eff = ctx["p_eff"]
        sel_idx = ctx["sel_idx"]
        global_cid = ctx["global_cid"]
        pos_in_chunk = ctx["pos_in_chunk"]

        # 1. Universal unit-RMS downward bridge
        g_proj = rms_norm_functional(self.down_proj(rms_norm_functional(g_buf[:total_m])))

        # 2. Exact 2-level parallel Triton EMA smoother (hard_reset positions have p_eff == 1.0!)
        p_sel = p_eff[sel_idx]
        g_smooth = triton_flat_ema(g_proj, p_sel)

        # 3. Upsample + exact post-upsample full-token confidence STE + balanced unit-RMS U-Net skip (compiled!)
        global _COMPILED_UNPACK_COMBINE
        if g_smooth.is_cuda and getattr(self, "_use_compiled_router", False):
            if _COMPILED_UNPACK_COMBINE is None:
                _COMPILED_UNPACK_COMBINE = torch.compile(_unpack_combine_impl, dynamic=True)
            dec_real = _COMPILED_UNPACK_COMBINE(
                g_smooth, global_cid, b_real, p_eff, h_enc[:n_real_toks],
                self.res_scale, self.pos_in_chunk_emb.weight, pos_in_chunk,
            )
        else:
            dec_real = _unpack_combine_impl(
                g_smooth, global_cid, b_real, p_eff, h_enc[:n_real_toks],
                self.res_scale, self.pos_in_chunk_emb.weight, pos_in_chunk,
            )

        if n_buf > n_real_toks:
            dec_buf = torch.zeros_like(h_enc)
            dec_buf[:n_real_toks] = dec_real
        else:
            dec_buf = dec_real

        return self.decoder(dec_buf, ctx["cu_in"], ctx["seq_start_in"], ctx["max_in"], ctx["cos_in"], ctx["sin_in"])


# ======================================================================================
# Unified Pixel-V4-2B-A0.18B Model (1-Stage or 2-Stage Hierarchical H-Net)
# ======================================================================================

class ByteWeaveForCausalLM(nn.Module):
    def __init__(self, cfg: ByteWeaveConfig):
        super().__init__()
        self.cfg = cfg
        self.byte_emb = nn.Embedding(cfg.vocab_size, cfg.d0)
        nn.init.normal_(self.byte_emb.weight, std=cfg.initializer_range)

        if cfg.stages == 1:
            self.stage0 = DynamicChunkStage(
                d_in=cfg.d0, d_out=cfg.d_model,
                n_enc=cfg.n_enc0, n_dec=cfg.n_dec0, swa_win=cfg.swa_win0,
                target_bpc=cfg.target_bpc0, max_chunk_len=cfg.max_chunk0,
                bucket_align=cfg.bucket_align, bucket_headroom=cfg.bucket_headroom,
                use_utf8_prior=cfg.use_utf8_prior, max_pos_cache=cfg.max_pos_cache, eps=cfg.rms_norm_eps,
            )
            self.stage1 = None
        elif cfg.stages == 2:
            self.stage0 = DynamicChunkStage(
                d_in=cfg.d0, d_out=cfg.d1,
                n_enc=cfg.n_enc0, n_dec=cfg.n_dec0, swa_win=cfg.swa_win0,
                target_bpc=cfg.target_bpc0, max_chunk_len=cfg.max_chunk0,
                bucket_align=cfg.bucket_align, bucket_headroom=cfg.bucket_headroom,
                use_utf8_prior=cfg.use_utf8_prior, max_pos_cache=cfg.max_pos_cache, eps=cfg.rms_norm_eps,
            )
            self.stage1 = DynamicChunkStage(
                d_in=cfg.d1, d_out=cfg.d_model,
                n_enc=cfg.n_enc1, n_dec=cfg.n_dec1, swa_win=cfg.swa_win1,
                target_bpc=cfg.target_bpc1, max_chunk_len=cfg.max_chunk1,
                bucket_align=cfg.bucket_align, bucket_headroom=cfg.bucket_headroom,
                use_utf8_prior=False, max_pos_cache=cfg.max_pos_cache, eps=cfg.rms_norm_eps,
            )
        else:
            raise ValueError(f"Unsupported stages={cfg.stages}, expected 1 or 2")

        self.backbone = ByteWeaveBackbone(cfg)
        self.jepa_pred: Optional[nn.Module] = None
        if cfg.jepa_weight > 0.0:
            jepa_hid = max(64, cfg.d_model // 2)
            self.jepa_pred = nn.Sequential(
                nn.Linear(cfg.d_model, jepa_hid, bias=False),
                nn.SiLU(),
                nn.Linear(jepa_hid, cfg.d_model, bias=False),
            )
        self.final_norm = ZeroCenteredRMSNorm(cfg.d0, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d0, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.byte_emb.weight

        self._is_compiled = False
        self._swapped_to_eager = False
        self._init_weights_clean()

    def _init_weights_clean(self):
        """Explicit clean init (P0-3): normal_(0, 0.02) linears, 0.01 router gates, per-stack residual scale."""
        std = self.cfg.initializer_range
        bb_scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)

        with torch.no_grad():
            # 1. All linear weights (except fused router r_qkl which uses scale-invariant normal-quantile init)
            for name, m in self.named_modules():
                if isinstance(m, nn.Linear) and not name.endswith(".r_qkl") and m is not self.lm_head:
                    if name.endswith((".mlp.gate", ".shared_gate", ".mod_router", ".mod_aux_router")):
                        nn.init.normal_(m.weight, mean=0.0, std=0.01)
                    else:
                        nn.init.normal_(m.weight, mean=0.0, std=std)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

            # 2. Backbone residual output projections scaled by 1/sqrt(2 * n_layers)
            for name, p in self.backbone.named_parameters():
                if name.endswith(("o_proj.weight", "out_proj.weight", "shared_down.weight")):
                    p.normal_(0.0, std * bb_scale)
                elif name.endswith("down_proj") and p.ndim == 3:
                    p.normal_(0.0, std * bb_scale)

            # 3. Local stack residual projections scaled by 1/sqrt(2 * n_local_layers), NOT 1/sqrt(40)!
            for stg in (self.stage0, self.stage1):
                if stg is None:
                    continue
                for stack in (stg.encoder, stg.decoder):
                    loc_scale = 1.0 / math.sqrt(2.0 * max(stack.n_layers, 1))
                    for name, p in stack.named_parameters():
                        if name.endswith(("o_proj.weight", "mlp_dn.weight")):
                            p.normal_(0.0, std * loc_scale)

            # 4. Unit-variance JEPA predictor init (fixes 5.8x LayerNorm backward grad amplification! Carbon P1 #5)
            if self.jepa_pred is not None:
                nn.init.normal_(self.jepa_pred[0].weight, mean=0.0, std=1.0 / math.sqrt(self.cfg.d_model))
                nn.init.normal_(self.jepa_pred[2].weight, mean=0.0, std=1.0 / math.sqrt(self.jepa_pred[2].in_features))

    def apply_fp8_training(self) -> int:
        """Convert ONLY bucket-aligned backbone mixer nn.Linear layers to torchao FP8.

        Excludes stage0/1 (variable-length eval/generate N0 % 16 != 0), shared_gate_up/down (data-dependent
        MoD eval sel_idx % 16 != 0), up_proj/down_proj/jepa_pred (total_m % 16 != 0), routers & lm_head (Carbon P0 #1).
        """
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        skip_suffixes = (
            ".r_qkl", ".mlp.gate", ".shared_gate", ".shared_gate_up", ".shared_down",
            ".mod_router", ".mod_aux_router", "lm_head", ".up_proj", ".down_proj",
        )
        converted = [0]

        def _filter_fn(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if not fqn.startswith("backbone."):
                return False
            if fqn.endswith(skip_suffixes) or "jepa_pred" in fqn:
                return False
            if mod.in_features < 256 or mod.out_features < 256:
                return False
            if (mod.in_features % 16 != 0) or (mod.out_features % 16 != 0):
                return False
            converted[0] += 1
            return True

        convert_to_float8_training(self, config=Float8LinearConfig(), module_filter_fn=_filter_fn)
        return converted[0]

    def _compute_varlen_jepa_loss(
        self,
        z_real: torch.Tensor,
        seq_start_real: torch.Tensor,
        eos_real: Optional[torch.Tensor],
        pad_real: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Strictly causal, same-sequence, no-cross-EOS latent chunk predictor (Pixel-V5 JEPA).

        Uses rms_norm_functional(z_real) so backbone.norm.weight radial scale matches CE unpack path (Carbon P1 #5).
        """
        h = int(self.cfg.jepa_horizon)
        M = z_real.size(0)
        if M <= h:
            return z_real.new_zeros((), dtype=torch.float32)
        valid = seq_start_real[:-h] == seq_start_real[h:]
        if eos_real is not None:
            eb = eos_real[:M].bool()
            for off in range(h):
                valid = valid & (~eb[off : M - h + off])
        if pad_real is not None:
            pb = pad_real[:M].bool()
            valid = valid & (~pb[:-h]) & (~pb[h:])
        z_u = rms_norm_functional(z_real)
        pred = F.layer_norm(self.jepa_pred(z_u[:-h]).float(), (self.cfg.d_model,))
        tgt = F.layer_norm(z_u[h:].detach().float(), (self.cfg.d_model,))
        per_pair = F.smooth_l1_loss(pred, tgt, reduction="none").mean(dim=-1)
        vf = valid.float()
        return (per_pair * vf).sum() / vf.sum().clamp(min=1.0)

    def freeze_routers_for_rl(self, freeze_chunk_routers: bool = True):
        """Prepare model for exact on-policy GRPO (Carbon P0 D-4):
        - Switches all MoD blocks to causal `mod_aux_router > 0` in train() so r_t(theta_old) == 1.000!
        - Freezes `mod_aux_router` (and optionally Stage-0/1 chunk routers) to prevent discrete suffix jumps.
        """
        bb = self.backbone._orig_mod if hasattr(self.backbone, "_orig_mod") else self.backbone
        for blk in bb.layers:
            if blk.use_mod:
                blk.mod_use_causal_mask_in_train = True
                for p in blk.mod_aux_router.parameters():
                    p.requires_grad_(False)
        if freeze_chunk_routers:
            for stg in (self.stage0, self.stage1):
                if stg is None:
                    continue
                for p in stg.r_qkl.parameters():
                    p.requires_grad_(False)
                stg.cos_scale.requires_grad_(False)
                stg.prior_scale.requires_grad_(False)

    def compile_hot_paths(self, mode: str = "default"):
        """Compile static-shape heavy modules ONCE and store both eager & compiled refs safely (P2-3.3)."""
        self._eager_refs = {
            "backbone": self.backbone,
            "s0_enc": self.stage0.encoder,
            "s0_dec": self.stage0.decoder,
            "s1_enc": self.stage1.encoder if self.stage1 is not None else None,
            "s1_dec": self.stage1.decoder if self.stage1 is not None else None,
        }
        self.backbone = torch.compile(self.backbone, mode=mode)
        self.stage0.encoder = torch.compile(self.stage0.encoder, mode=mode)
        self.stage0.decoder = torch.compile(self.stage0.decoder, mode=mode)
        if self.stage1 is not None:
            self.stage1.encoder = torch.compile(self.stage1.encoder, mode=mode)
            self.stage1.decoder = torch.compile(self.stage1.decoder, mode=mode)
        self._compiled_refs = {
            "backbone": self.backbone,
            "s0_enc": self.stage0.encoder,
            "s0_dec": self.stage0.decoder,
            "s1_enc": self.stage1.encoder if self.stage1 is not None else None,
            "s1_dec": self.stage1.decoder if self.stage1 is not None else None,
        }
        self.stage0._use_compiled_router = True
        if self.stage1 is not None:
            self.stage1._use_compiled_router = True
        self._is_compiled = True
        self._swapped_to_eager = False

    def _swap_eager(self, to_eager: bool):
        if not self._is_compiled:
            return
        if to_eager and not self._swapped_to_eager:
            refs = self._eager_refs
            self.backbone = refs["backbone"]
            self.stage0.encoder = refs["s0_enc"]
            self.stage0.decoder = refs["s0_dec"]
            self.stage0._use_compiled_router = False
            if self.stage1 is not None:
                self.stage1.encoder = refs["s1_enc"]
                self.stage1.decoder = refs["s1_dec"]
                self.stage1._use_compiled_router = False
            self._swapped_to_eager = True
        elif (not to_eager) and self._swapped_to_eager:
            refs = self._compiled_refs
            self.backbone = refs["backbone"]
            self.stage0.encoder = refs["s0_enc"]
            self.stage0.decoder = refs["s0_dec"]
            self.stage0._use_compiled_router = True
            if self.stage1 is not None:
                self.stage1.encoder = refs["s1_enc"]
                self.stage1.decoder = refs["s1_dec"]
                self.stage1._use_compiled_router = True
            self._swapped_to_eager = False

    def count_params(self) -> dict:
        tot = sum(p.numel() for p in self.parameters())
        exp_tot = sum(p.numel() for n, p in self.named_parameters() if (".gate_up_proj" in n or ".down_proj" in n) and p.ndim == 3)
        exp_act = exp_tot * self.cfg.top_k // self.cfg.n_experts
        bb_tot = sum(p.numel() for p in self.backbone.parameters())
        shell_tot = tot - bb_tot
        return {
            "total": tot,
            "active": (tot - exp_tot) + exp_act,
            "backbone_total": bb_tot,
            "experts_total": exp_tot,
            "shell_total": shell_tot,
        }

    def forward(
        self,
        byte_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        compute_aux: bool = True,
        use_compiled_ce: bool = True,
        has_pad: bool = False,
        ignore_index: Optional[int] = None,
        flush_bytes: Optional[Tuple[int, ...]] = None,
    ) -> dict:
        B, L = byte_ids.shape
        N0 = B * L
        dev = byte_ids.device
        flat_ids = byte_ids.reshape(N0).long()

        # Unit-RMS byte embedding + cached constant Stage-0 (cu0, pos0, seq_start0) (zero per-step alloc!)
        x0 = rms_norm_functional(self.byte_emb(flat_ids))
        cache_key = (B, L, dev)
        if getattr(self, "_s0_meta_key", None) != cache_key:
            self._s0_cu0 = torch.arange(0, (B + 1) * L, L, device=dev, dtype=torch.int32)
            self._s0_pos0 = torch.arange(L, device=dev, dtype=torch.int32).repeat(B)
            self._s0_sst0 = torch.arange(B, device=dev, dtype=torch.int32).repeat_interleave(L) * L
            self._s0_meta_key = cache_key
        cu0, pos0, seq_start0 = self._s0_cu0, self._s0_pos0, self._s0_sst0

        utf8_prior = compute_utf8_causal_prior(flat_ids, self.cfg.eos_byte) if self.cfg.use_utf8_prior else None
        if self.cfg.flush_on_eos:
            if flush_bytes is None:
                eos_mask0 = (flat_ids == self.cfg.eos_byte)
            else:
                eos_mask0 = torch.zeros_like(flat_ids, dtype=torch.bool)
                for fb in flush_bytes:
                    eos_mask0 = eos_mask0 | (flat_ids == int(fb))
        else:
            eos_mask0 = None
        pad_mask0 = (flat_ids == PAD_BYTE) if has_pad else None

        exp_m1 = max(B, int(round(N0 / self.cfg.target_bpc0)))
        # Static compile-time max_out upper bound (P0-1: ZERO Dynamo recompiles!)
        static_max1 = L
        z1, cu1, cu1_long, max1, ctx0 = self.stage0.forward_encode_and_pack(
            x0, cu0, seq_start0, pos0, L, B, N0, exp_m1, static_max1,
            utf8_prior=utf8_prior, eos_mask=eos_mask0, pad_mask=pad_mask0,
        )

        bb_mod = self.backbone._orig_mod if hasattr(self.backbone, "_orig_mod") else self.backbone
        need_real_mask = (bb_mod.n_mod_layers > 0) or has_pad
        if self.stage1 is not None:
            pos1, seq_start1 = compute_varlen_pos_and_seq_start(cu1, z1.size(0))
            exp_m2 = max(B, int(round(N0 / (self.cfg.target_bpc0 * self.cfg.target_bpc1))))
            static_max2 = max(256, L // 2)
            z2, cu2, cu2_long, max2, ctx1 = self.stage1.forward_encode_and_pack(
                z1, cu1, seq_start1, pos1, max1, B, ctx0["total_m"], exp_m2, static_max2,
                utf8_prior=None, eos_mask=ctx0["eos_out"], pad_mask=ctx0["pad_out"],
            )
            pos2, seq_start2 = compute_varlen_pos_and_seq_start(cu2, z2.size(0))
            cos_bb, sin_bb = bb_mod.rope_cache.lookup(pos2, z2.dtype)
            chunk_idx = _prepare_chunk_indices(cu2_long, 64) if (HAS_FLA and z2.is_cuda) else None
            if chunk_idx is not None:
                torch._dynamo.mark_dynamic(chunk_idx, 0)
            real_mask_bb = None
            if need_real_mask:
                real_mask_bb = torch.arange(z2.size(0), device=dev) < ctx1["total_m"]
                if ctx1["pad_out"] is not None:
                    real_mask_bb[: ctx1["total_m"]] = ~ctx1["pad_out"]
            g2, mod_aux = self.backbone(z2, cu2, cu2_long, seq_start2, chunk_idx, max2, cos_bb, sin_bb, real_mask=real_mask_bb)
            g1 = self.stage1.forward_unpack_and_decode(g2, ctx1)
            h_dec = self.stage0.forward_unpack_and_decode(g1, ctx0)
            ratio_loss = 0.5 * (ctx0["ratio_loss"] + ctx1["ratio_loss"])
            bpc_total = float(N0) / max(float(ctx1["total_m"]), 1.0)
            bpc0, bpc1 = ctx0["avg_bpc"], ctx1["avg_bpc"]
            bb_chunks = ctx1["total_m"]
            g_bb_real = g2[:bb_chunks]
            ss_bb_real = seq_start2[:bb_chunks]
            eos_bb_real = ctx1["eos_out"]
            pad_bb_real = ctx1["pad_out"]
            # Keep cu2_long & chunk_idx strongly referenced in output dict until backward finishes!
            keep_alive = (cu2_long, chunk_idx)
        else:
            pos1, seq_start1 = compute_varlen_pos_and_seq_start(cu1, z1.size(0))
            cos_bb, sin_bb = bb_mod.rope_cache.lookup(pos1, z1.dtype)
            chunk_idx = _prepare_chunk_indices(cu1_long, 64) if (HAS_FLA and z1.is_cuda) else None
            if chunk_idx is not None:
                torch._dynamo.mark_dynamic(chunk_idx, 0)
            real_mask_bb = None
            if need_real_mask:
                real_mask_bb = torch.arange(z1.size(0), device=dev) < ctx0["total_m"]
                if ctx0["pad_out"] is not None:
                    real_mask_bb[: ctx0["total_m"]] = ~ctx0["pad_out"]
            g1, mod_aux = self.backbone(z1, cu1, cu1_long, seq_start1, chunk_idx, max1, cos_bb, sin_bb, real_mask=real_mask_bb)
            h_dec = self.stage0.forward_unpack_and_decode(g1, ctx0)
            ratio_loss = ctx0["ratio_loss"]
            bpc_total = ctx0["avg_bpc"]
            bpc0, bpc1 = ctx0["avg_bpc"], 1.0
            bb_chunks = ctx0["total_m"]
            g_bb_real = g1[:bb_chunks]
            ss_bb_real = seq_start1[:bb_chunks]
            eos_bb_real = ctx0["eos_out"]
            pad_bb_real = ctx0["pad_out"]
            keep_alive = (cu1_long, chunk_idx)

        h_out = self.final_norm(h_dec).view(B, L, self.cfg.d0)
        res = {
            "ratio_loss": ratio_loss,
            "bpc": bpc_total,
            "bpc0": bpc0,
            "bpc1": bpc1,
            "bb_chunks": bb_chunks,
            "_keep_alive": keep_alive,
        }

        if targets is not None:
            # Decoupled SFT ignore_index (e.g. -100) + right-pad PAD_BYTE masking (Carbon P0 D-1 fix!)
            # Unmasked fast pretraining path runs when ignore_index is None and has_pad is False!
            ce_z, ce = fast_byte_ce_zloss(
                h_out,
                self.lm_head.weight,
                targets.long(),
                z_loss_coef=(self.cfg.z_loss_coef if compute_aux else 0.0),
                ignore_index=ignore_index,
                extra_ignore_index=(PAD_BYTE if has_pad else None),
                use_compile=use_compiled_ce,
            )
            loss = ce_z + (self.cfg.ratio_weight * ratio_loss if compute_aux else 0.0)
            if compute_aux and self.jepa_pred is not None and self.cfg.jepa_weight > 0.0:
                jepa_loss = self._compute_varlen_jepa_loss(g_bb_real, ss_bb_real, eos_bb_real, pad_bb_real)
                loss = loss + self.cfg.jepa_weight * jepa_loss
                res["jepa_loss"] = jepa_loss
            if compute_aux and mod_aux is not None and self.cfg.mod_aux_weight > 0.0:
                loss = loss + self.cfg.mod_aux_weight * mod_aux
                res["mod_aux_loss"] = mod_aux
            res["loss"] = loss
            res["ce"] = ce  # Pure 0-D GPU tensor — ZERO mid-step .item() sync!
        else:
            res["logits"] = self.lm_head(h_out)
        return res

    @staticmethod
    def utf8_allowed_next_bytes(seq: List[int], eos_byte: int = EOS_BYTE) -> torch.Tensor:
        """Exact RFC-3629 4-state UTF-8 valid next-byte mask over [0..255] (Carbon P1 D-5).

        Prevents invalid UTF-8 (`\\ufffd`) during high-temperature SFT/GRPO rollout sampling.
        """
        mask = torch.zeros(256, dtype=torch.bool)
        # Inspect up to the last 3 bytes to determine UTF-8 continuation state
        need_cont = 0
        lo, hi = 0x80, 0xBF
        tail = seq[-3:] if len(seq) >= 3 else seq
        # Walk backwards to find the most recent non-continuation byte
        cont_seen = 0
        lead = None
        for b in reversed(tail):
            if 0x80 <= b <= 0xBF:
                cont_seen += 1
            else:
                lead = b
                break
        if lead is not None:
            if 0xC2 <= lead <= 0xDF and cont_seen == 0:
                need_cont = 1
            elif 0xE0 <= lead <= 0xEF and cont_seen < 2:
                need_cont = 2 - cont_seen
                if cont_seen == 0:
                    if lead == 0xE0:
                        lo, hi = 0xA0, 0xBF
                    elif lead == 0xED:
                        lo, hi = 0x80, 0x9F
            elif 0xF0 <= lead <= 0xF4 and cont_seen < 3:
                need_cont = 3 - cont_seen
                if cont_seen == 0:
                    if lead == 0xF0:
                        lo, hi = 0x90, 0xBF
                    elif lead == 0xF4:
                        lo, hi = 0x80, 0x8F

        if need_cont > 0:
            mask[lo : hi + 1] = True
        else:
            mask[0x00:0x80] = True   # Valid 1-byte ASCII (includes EOS_BYTE=0x1E)
            mask[0xC2:0xF5] = True   # Valid UTF-8 2/3/4-byte lead bytes
            mask[eos_byte] = True
        return mask

    @torch.no_grad()
    def generate_text(
        self,
        prompt: str,
        max_new_bytes: int = 160,
        temperature: float = 0.8,
        top_p: float = 0.92,
        prepend_eos: bool = True,
        max_ctx_bytes: int = 2048,
        utf8_valid_mask: bool = True,
    ) -> str:
        was_training = self.training
        prev_swapped = self._swapped_to_eager
        self.eval()
        self._swap_eager(True)
        dev = next(self.parameters()).device
        try:
            prompt_bytes = list(prompt.encode("utf-8"))
            seq = ([self.cfg.eos_byte] if prepend_eos else []) + prompt_bytes
            gen_bytes: List[int] = []
            for _ in range(max_new_bytes):
                # UTF-8 continuation-safe context truncation preserving leading EOS_BYTE (P2-3.2)
                if len(seq) > max_ctx_bytes:
                    win = seq[-(max_ctx_bytes - 1) :]
                    k = 0
                    while k < len(win) and (win[k] & 0xC0) == 0x80:
                        k += 1
                    ctx_seq = ([self.cfg.eos_byte] if prepend_eos else []) + win[k:]
                else:
                    ctx_seq = seq
                inp = torch.tensor([ctx_seq], device=dev, dtype=torch.long)
                out = self.forward(inp, targets=None, compute_aux=False, use_compiled_ce=False)
                logits = out["logits"][0, -1, :256].float()
                if utf8_valid_mask:
                    allowed = self.utf8_allowed_next_bytes(seq, eos_byte=self.cfg.eos_byte).to(dev)
                    logits = logits.masked_fill(~allowed, float("-inf"))
                if temperature <= 0.0:
                    nxt = int(logits.argmax().item())
                else:
                    probs = F.softmax(logits / temperature, dim=-1)
                    sp, si = torch.sort(probs, descending=True)
                    cdf = sp.cumsum(dim=-1)
                    # Exact nucleus sampling including the boundary token crossing top_p (P2-3.1)!
                    keep = (cdf - sp) < top_p
                    keep[0] = True
                    sp = sp * keep.float()
                    sp = sp / sp.sum().clamp(min=1e-8)
                    nxt = int(si[torch.multinomial(sp, 1).item()].item())
                if nxt == self.cfg.eos_byte:
                    break
                seq.append(nxt)
                gen_bytes.append(nxt)
            return bytes(gen_bytes).decode("utf-8", errors="replace")
        finally:
            if not prev_swapped:
                self._swap_eager(False)
            if was_training:
                self.train()


# Clean Pareto preset aliases & backward-compatible class aliases
ByteWeaveConfig.preset_2b_pareto = ByteWeaveConfig.preset_2b_v5_pareto
ByteWeaveConfig.preset_7_5b_pareto = ByteWeaveConfig.preset_7_5b_v5_pareto
PixelV4MoEConfig = ByteWeaveConfig
PixelV4Backbone2B = ByteWeaveBackbone
PixelV4MoE2B = ByteWeaveForCausalLM
