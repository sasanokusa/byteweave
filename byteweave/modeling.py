"""ByteWeave: Tokenizer-Free 2-Stage H-Net x Gated DeltaNet / Sparse MoE x MoD x Varlen JEPA.

Carbon & V6 Upgrades Integrated:
- Static-grid Triton `triton_varlen_conv4_silu` + 2-pass 64E Counting-Sort + zero-atomic MoE gather/combine +
  checkpointed fused SwiGLU + SRAM/L2-resident `V=260` single-pass Fused Linear-CE-ZLoss.
- Exact `total_m`-calibrated Selective MoD (`in_topk` positive rate strictly `== mod_capacity`, sorted coalesced
  gather/scatter, static `k_buf` shape preserving zero Dynamo recompiles).
- Backward-compatible V6 architectural flags (`isolate_docs` sub-document `cu0` isolation, `utf8_cp_end_prior`
  codepoint-end causal prior, `causal_seg_pool` 2-slot completed-span pooling, `ngram_hash_vocab` context-gated
  rolling byte N-gram hash, `moe_score_mode="sigmoid"`, `gdn_allow_neg_eigval` beta in (0,2), `jepa_action_cond`
  NextLat transition predictor, and `sac_local_shells` selective activation checkpointing).
- Exact 3-Tier Multi-Rate Incremental Decode Cache (`ByteWeaveIncrementalCache`) + 4 KiB 8-state RFC-3629 UTF-8
  GPU DFA lookup table + lossless Intra-Chunk Self-Speculative Decoding (`max_diff == 0` distribution parity).
"""
import inspect as _inspect
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from .dataset import EOS_BYTE, PAD_BYTE, VOCAB_SIZE, build_subdoc_cu_seqlens
from .kernels import (
    HAS_TRITON,
    fast_byte_ce_zloss,
    safe_grouped_mm,
    triton_causal_chunk_plan,
    triton_flat_ema,
    triton_moe_combine_top2,
    triton_moe_counting_sort_top2,
    triton_moe_gather_top2,
    triton_swiglu_checkpointed,
    triton_varlen_conv4_silu,
    triton_varlen_flash_attn,
)

try:
    from torch.nn.attention.varlen import varlen_attn as _torch_varlen_attn
    _fa_avail = getattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)
    HAS_VARLEN_ATTN = (
        ("window_size" in _inspect.signature(_torch_varlen_attn).parameters)
        and bool(_fa_avail())
    )
except Exception:
    _torch_varlen_attn = None
    HAS_VARLEN_ATTN = False

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdr
    from fla.ops.utils import prepare_chunk_indices as _prepare_chunk_indices
    HAS_FLA = True
    _FLA_HAS_ALLOW_NEG_EIGVAL = "allow_neg_eigval" in _inspect.signature(_fla_gdr).parameters
except Exception:
    _fla_gdr = None
    _prepare_chunk_indices = None
    HAS_FLA = False
    _FLA_HAS_ALLOW_NEG_EIGVAL = False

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

    # Stage 2 (Main Qwen3.5-MoE Hybrid Backbone)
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
    jepa_weight: float = 0.0
    jepa_horizon: int = 2
    mod_mode: str = "none"            # "none" | "ffn_topk"
    mod_capacity: float = 0.6875      # Top-K fraction (11/16 default Pareto sweet spot)
    mod_layers: str = "gdn"           # "gdn" | "all" | "even"
    mod_aux_weight: float = 0.01
    mod_force_full_eval: bool = False
    mod_use_causal_mask_in_train: bool = False
    use_fp8: bool = False

    # V6 extensions (all default OFF / legacy -> 100% backward-compatible with V4 & V5 checkpoints!)
    isolate_docs: bool = False        # Split cu0 at EOS_BYTE -> exact 0.0 cross-document GDN/Attn/Conv4/RoPE bleed
    utf8_cp_end_prior: bool = False   # Fire Stage-0 boundaries on UTF-8 codepoint completion (fixes 1-char lag)
    causal_seg_pool: bool = False     # 2-slot [h_t || prev_span_gated_mean] full-rank causal upward pooling
    ngram_hash_vocab: int = 0         # >0 enables context-gated causal rolling byte {3,6}-gram hash embeddings
    moe_score_mode: str = "softmax"   # "softmax" (legacy) | "sigmoid" (DeepSeek-V3) | "pre_softmax"
    gdn_allow_neg_eigval: bool = False  # Scales GDN beta in (0, 2) for full [-1, 1] Householder eigenvalues
    jepa_action_cond: bool = False    # Action-conditioned NextLat chunk transition predictor (anti-collapse)
    sac_local_shells: bool = False    # Selective activation checkpointing on Stage-0/1 local blocks

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ByteWeaveConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def preset_2b_h2(cls) -> "ByteWeaveConfig":
        return cls(
            stages=2,
            d0=384, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=3.0, max_chunk0=16,
            d1=512, n_enc1=1, n_dec1=2, swa_win1=256, target_bpc1=2.35, max_chunk1=16,
        )

    @classmethod
    def preset_2b_h2_turbo(cls) -> "ByteWeaveConfig":
        return cls(
            stages=2,
            d0=256, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=3.0, max_chunk0=16,
            d1=512, n_enc1=1, n_dec1=1, swa_win1=256, target_bpc1=2.8, max_chunk1=16,
        )

    @classmethod
    def preset_2b_h2_fast(cls) -> "ByteWeaveConfig":
        return cls(
            stages=2,
            d0=256, n_enc0=1, n_dec0=1, swa_win0=128, target_bpc0=3.0, max_chunk0=16,
            d1=512, n_enc1=1, n_dec1=1, swa_win1=256, target_bpc1=2.8, max_chunk1=16,
        )

    @classmethod
    def preset_2b_h1(cls) -> "ByteWeaveConfig":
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
    def preset_2b_v6_pareto(cls) -> "ByteWeaveConfig":
        """V6 Pareto 2B (~2.02B-A0.19B): head_dim=128 (2x GDN state & RoPE pairs at 0 extra FLOPs!),
        sub-document isolation, UTF-8 cp_end prior, 2-slot full-rank causal pooling, N-gram hash,
        sigmoid MoE affinity, beta in (0,2) GDN, and action-conditioned NextLat JEPA.
        """
        return cls(
            stages=2,
            d0=384, n_enc0=1, n_dec0=2, swa_win0=128, target_bpc0=3.0, max_chunk0=12,
            d1=512, n_enc1=1, n_dec1=2, swa_win1=256, target_bpc1=3.2, max_chunk1=12,
            d_model=1024, n_layers=20, full_attn_interval=4,
            n_attn_heads=8, n_kv_heads=2, head_dim=128,
            gdn_nk=4, gdn_nv=8, gdn_kd=128, gdn_vd=128,
            n_experts=64, top_k=2, moe_inter=480, shared_inter=384,
            ratio_weight=0.75,
            jepa_weight=0.05, jepa_horizon=2,
            mod_mode="ffn_topk", mod_capacity=0.6875, mod_layers="gdn",
            isolate_docs=True,
            utf8_cp_end_prior=True,
            causal_seg_pool=True,
            ngram_hash_vocab=16384,
            moe_score_mode="sigmoid",
            gdn_allow_neg_eigval=True,
            jepa_action_cond=True,
        )

    @classmethod
    def preset_7_5b_v6_pareto(cls) -> "ByteWeaveConfig":
        """V6 Flagship Pareto 7.5B (~7.57B-A0.55B) for RTX PRO 6000 96GB / B200."""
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
            isolate_docs=True,
            utf8_cp_end_prior=True,
            causal_seg_pool=True,
            ngram_hash_vocab=32768,
            moe_score_mode="sigmoid",
            gdn_allow_neg_eigval=True,
            jepa_action_cond=True,
            sac_local_shells=True,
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
# 8-State RFC-3629 UTF-8 GPU DFA Lookup Table (4 KiB Constant Cache, Zero Host Loop!)
# ======================================================================================

_UTF8_DFA_CACHE: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}


def get_utf8_dfa_tables(eos_byte: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(allowed_mask [8, 256] bool, next_state [8, 256] long)` exact RFC-3629 UTF-8 DFA on `device`."""
    key = (int(eos_byte), device)
    cached = _UTF8_DFA_CACHE.get(key)
    if cached is not None:
        return cached

    allowed = torch.zeros((8, 256), dtype=torch.bool)
    nxt = torch.zeros((8, 256), dtype=torch.long)

    # State 0: codepoint boundary (ASCII + valid UTF-8 2/3/4-byte leads + eos_byte)
    allowed[0, 0x00:0x80] = True
    allowed[0, 0xC2:0xF5] = True
    allowed[0, int(eos_byte)] = True

    cont_specs = {
        1: (0x80, 0xBF, 0),  # need 1 cont byte
        2: (0x80, 0xBF, 1),  # need 2 cont bytes (normal 3B/4B)
        3: (0xA0, 0xBF, 1),  # after 0xE0 (blocks overlong 3B)
        4: (0x80, 0x9F, 1),  # after 0xED (blocks UTF-16 surrogates)
        5: (0x80, 0xBF, 2),  # after 0xF1..0xF3 (need 3 cont bytes)
        6: (0x90, 0xBF, 2),  # after 0xF0 (blocks overlong 4B)
        7: (0x80, 0x8F, 2),  # after 0xF4 (blocks > U+10FFFF)
    }
    for s, (lo, hi, ns) in cont_specs.items():
        allowed[s, lo : hi + 1] = True
        nxt[s, lo : hi + 1] = ns

    def _lead_state(b: int) -> int:
        if 0xC2 <= b <= 0xDF:
            return 1
        if b == 0xE0:
            return 3
        if b == 0xED:
            return 4
        if 0xE1 <= b <= 0xEF:
            return 2
        if b == 0xF0:
            return 6
        if b == 0xF4:
            return 7
        if 0xF1 <= b <= 0xF3:
            return 5
        return 0

    for s in range(8):
        for b in range(256):
            if not (0x80 <= b <= 0xBF):
                nxt[s, b] = _lead_state(b)
            elif not bool(allowed[s, b]):
                if s in (3, 4):
                    nxt[s, b] = 1
                elif s in (6, 7):
                    nxt[s, b] = 2
                else:
                    nxt[s, b] = 0

    res = (allowed.to(device=device), nxt.to(device=device))
    _UTF8_DFA_CACHE[key] = res
    return res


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
        # Store compact BF16 tables and cast to target dtype on lookup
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
    if HAS_TRITON and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and q.size(2) in (32, 64, 128):
        return triton_varlen_flash_attn(q, k, v, cu_i32, window=window)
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


def _varlen_gdn_cpu_ref(q, k, v, g, b_raw, cu_long, allow_neg_eigval: bool = False):
    T, Hk, Dk = q.shape
    Hv, Dv = v.size(1), v.size(2)
    rep = Hv // Hk
    qf = F.normalize(q.float(), dim=-1).repeat_interleave(rep, dim=1)
    kf = F.normalize(k.float(), dim=-1).repeat_interleave(rep, dim=1)
    vf = v.float()
    beta = torch.sigmoid(b_raw.float()) * (2.0 if allow_neg_eigval else 1.0)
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
        self.conv_k = conv_k
        self.in_norm = ZeroCenteredRMSNorm(d, eps=eps)
        self.conv_w = nn.Parameter(torch.randn(d, conv_k) * (1.0 / math.sqrt(conv_k)))
        self.qkv_proj = nn.Linear(d, (self.nh + 2 * self.nkv) * self.hd, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.hd, eps=eps)
        self.k_norm = ZeroCenteredRMSNorm(self.hd, eps=eps)
        self.o_proj = nn.Linear(self.nh * self.hd, d, bias=False)
        self.post_norm = ZeroCenteredRMSNorm(d, eps=eps)
        inter = d * 2
        self.mlp_gu = nn.Linear(d, 2 * inter, bias=False)
        self.mlp_dn = nn.Linear(inter, d, bias=False)

    def _forward_impl(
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
        act = triton_swiglu_checkpointed(self.mlp_gu(r2))
        return x + self.mlp_dn(act)

    def forward(
        self,
        x: torch.Tensor,
        cu_i32: torch.Tensor,
        seq_start: torch.Tensor,
        max_len: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        use_sac: bool = False,
    ) -> torch.Tensor:
        if use_sac and self.training and torch.is_grad_enabled():
            return _torch_checkpoint(
                self._forward_impl, x, cu_i32, seq_start, max_len, cos, sin, use_reentrant=False
            )
        return self._forward_impl(x, cu_i32, seq_start, max_len, cos, sin)

    def step_incremental(
        self,
        x_t: torch.Tensor,
        conv_ring: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        doc_pos: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
    ) -> torch.Tensor:
        """Exact single-step O(1) update matching `forward` bitwise on active batch items `B_act`."""
        B_act = x_t.size(0)
        is_zero = (doc_pos == 0)
        if is_zero.any():
            z_mask3 = (~is_zero).view(B_act, 1, 1).to(conv_ring.dtype)
            conv_ring.mul_(z_mask3)

        xn = self.in_norm(x_t)
        # conv_ring holds [m3, m2, m1] of shape (B_act, 3, d) for K=4
        pre = (
            conv_ring[:, 0].float() * self.conv_w[:, 0].float()
            + conv_ring[:, 1].float() * self.conv_w[:, 1].float()
            + conv_ring[:, 2].float() * self.conv_w[:, 2].float()
            + xn.float() * self.conv_w[:, 3].float()
        )
        r = F.silu(pre).to(x_t.dtype)
        conv_ring[:, 0] = conv_ring[:, 1]
        conv_ring[:, 1] = conv_ring[:, 2]
        conv_ring[:, 2] = xn

        qkv = self.qkv_proj(r)
        q, k, v = qkv.split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], dim=-1)
        q = apply_partial_rope(self.q_norm(q.view(B_act, self.nh, self.hd)), cos_t, sin_t)
        k = apply_partial_rope(self.k_norm(k.view(B_act, self.nkv, self.hd)), cos_t, sin_t)
        v = v.view(B_act, self.nkv, self.hd)

        # Ring size is W_ring = window + 1 (matches `0 <= diff <= window` inclusive!)
        W_ring = k_ring.size(1)
        slot = (doc_pos % W_ring).long()
        b_arange = torch.arange(B_act, device=x_t.device)
        k_ring[b_arange, slot] = k
        v_ring[b_arange, slot] = v

        # Valid slots inside current document: slots written at step >= max(0, doc_pos - window)
        # Track ring step timestamps or compute directly via modular offset from current `slot`!
        offs = torch.arange(W_ring, device=x_t.device).unsqueeze(0)  # (1, W_ring)
        # Age of slot `s` relative to `slot`: `(slot - s) % W_ring` in [0 .. window]
        age = (slot.unsqueeze(1) - offs) % W_ring
        valid_kv = age <= doc_pos.unsqueeze(1)  # (B_act, W_ring)

        rep = self.nh // self.nkv
        ks = k_ring.repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)  # (B_act, nh, W_ring, hd)
        vs = v_ring.repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        qs = q.unsqueeze(2)  # (B_act, nh, 1, hd)
        attn_mask = valid_kv.view(B_act, 1, 1, W_ring)
        o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=attn_mask).squeeze(2)
        x_t = x_t + self.o_proj(o.reshape(B_act, self.nh * self.hd))
        r2 = self.post_norm(x_t)
        g, u = self.mlp_gu(r2).chunk(2, dim=-1)
        # Match triton_swiglu_checkpointed FP32 SiLU*u rounding before final cast to x_t.dtype
        return x_t + self.mlp_dn((F.silu(g.float()) * u.float()).to(x_t.dtype))


class VarlenLocalStack(nn.Module):
    def __init__(
        self,
        n_layers: int,
        d: int,
        window: int,
        max_pos: int = 16384,
        rope_theta: float = 10000.0,
        eps: float = 1e-6,
        use_sac: bool = False,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.use_sac = bool(use_sac)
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
            x = layer(x, cu_i32, seq_start, max_len, cos, sin, use_sac=self.use_sac)
        return x


# ======================================================================================
# Main Qwen3.5-MoE Varlen Backbone (3:1 GDN + Gated Full Attn, 64E Top-2, Selective MoD)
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
        self.allow_neg_eigval = bool(cfg.gdn_allow_neg_eigval)
        self.in_proj_qkvz = nn.Linear(d, self.conv_dim + self.v_dim, bias=False)
        self.in_proj_ba = nn.Linear(d, 2 * self.nv, bias=False)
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
            if self.allow_neg_eigval and _FLA_HAS_ALLOW_NEG_EIGVAL:
                o, _ = _fla_gdr(
                    q4, k4, v4,
                    g=g.unsqueeze(0),
                    beta=b_raw.unsqueeze(0),
                    use_qk_l2norm_in_kernel=True,
                    use_beta_sigmoid_in_kernel=True,
                    allow_neg_eigval=True,
                    cu_seqlens=cu_long,
                    chunk_indices=chunk_indices,
                )
            elif self.allow_neg_eigval:
                beta_2 = (2.0 * torch.sigmoid(b_raw.float())).to(x.dtype).unsqueeze(0)
                o, _ = _fla_gdr(
                    q4, k4, v4,
                    g=g.unsqueeze(0),
                    beta=beta_2,
                    use_qk_l2norm_in_kernel=True,
                    use_beta_sigmoid_in_kernel=False,
                    cu_seqlens=cu_long,
                    chunk_indices=chunk_indices,
                )
            else:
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
                allow_neg_eigval=self.allow_neg_eigval,
            )
        o = self.norm(o) * F.silu(z.view(T, self.nv, self.vd))
        return self.out_proj(o.reshape(T, self.v_dim))

    def step_incremental(
        self,
        x_t: torch.Tensor,
        conv_ring: torch.Tensor,
        state_S: torch.Tensor,
        doc_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Exact O(1) recurrent Gated Delta Rule step on FP32 state `S [B_act, Hv, Dk, Dv]`."""
        B_act = x_t.size(0)
        is_zero = (doc_pos == 0)
        if is_zero.any():
            conv_ring.mul_((~is_zero).view(B_act, 1, 1).to(conv_ring.dtype))
            state_S.mul_((~is_zero).view(B_act, 1, 1, 1).to(state_S.dtype))

        qkv, z = self.in_proj_qkvz(x_t).split([self.conv_dim, self.v_dim], dim=-1)
        b_raw, a_raw = self.in_proj_ba(x_t).chunk(2, dim=-1)

        pre = (
            conv_ring[:, 0].float() * self.conv_weight[:, 0].float()
            + conv_ring[:, 1].float() * self.conv_weight[:, 1].float()
            + conv_ring[:, 2].float() * self.conv_weight[:, 2].float()
            + qkv.float() * self.conv_weight[:, 3].float()
        )
        qkv_c = F.silu(pre).to(x_t.dtype)
        conv_ring[:, 0] = conv_ring[:, 1]
        conv_ring[:, 1] = conv_ring[:, 2]
        conv_ring[:, 2] = qkv

        q, k, v = qkv_c.split([self.k_dim, self.k_dim, self.v_dim], dim=-1)
        rep = self.nv // self.nk
        qf = F.normalize(q.view(B_act, self.nk, self.kd).float(), dim=-1).repeat_interleave(rep, dim=1)
        kf = F.normalize(k.view(B_act, self.nk, self.kd).float(), dim=-1).repeat_interleave(rep, dim=1)
        vf = v.view(B_act, self.nv, self.vd).float()

        g = -self.A_log.float().exp() * F.softplus(a_raw.float() + self.dt_bias.float())
        decay = torch.exp(g).view(B_act, self.nv, 1, 1)
        beta = torch.sigmoid(b_raw.float()) * (2.0 if self.allow_neg_eigval else 1.0)

        state_S.mul_(decay)
        kv_mem = torch.einsum("bhd,bhdv->bhv", kf, state_S)
        delta = (vf - kv_mem) * beta.unsqueeze(-1)
        state_S.add_(torch.einsum("bhd,bhv->bhdv", kf, delta))
        out = torch.einsum("bhd,bhdv->bhv", qf * (self.kd ** -0.5), state_S).to(x_t.dtype)
        out = self.norm(out) * F.silu(z.view(B_act, self.nv, self.vd))
        return self.out_proj(out.reshape(B_act, self.v_dim))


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

    def step_incremental(
        self,
        x_t: torch.Tensor,
        kv_cache: dict,
        active_rows: torch.Tensor,
        doc_pos: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
    ) -> torch.Tensor:
        """Append 1 chunk KV slot per active sequence (2.5x smaller KV cache than BPE!) and compute Gated Attention."""
        B_act = x_t.size(0)
        qg, k, v = self.qkvg_proj(x_t).split(
            [2 * self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], dim=-1
        )
        q, gate = qg.view(B_act, self.nh, 2 * self.hd).chunk(2, dim=-1)
        k = apply_partial_rope(self.k_norm(k.view(B_act, self.nkv, self.hd)), cos_t, sin_t)
        v = v.view(B_act, self.nkv, self.hd)
        q = apply_partial_rope(self.q_norm(q), cos_t, sin_t)

        # Dynamically grow pre-allocated chunk KV buffer [B_total, cap, nkv, hd] in 256-chunk increments
        max_need = int(doc_pos.max().item()) + 1
        k_buf: Optional[torch.Tensor] = kv_cache.get("k")
        v_buf: Optional[torch.Tensor] = kv_cache.get("v")
        b_tot = kv_cache["batch_size"]
        if k_buf is None or max_need > k_buf.size(1):
            new_cap = max(256, ((max_need + 255) // 256) * 256)
            nk = torch.zeros((b_tot, new_cap, self.nkv, self.hd), device=x_t.device, dtype=x_t.dtype)
            nv = torch.zeros((b_tot, new_cap, self.nkv, self.hd), device=x_t.device, dtype=x_t.dtype)
            if k_buf is not None:
                old_c = k_buf.size(1)
                nk[:, :old_c] = k_buf
                nv[:, :old_c] = v_buf
            kv_cache["k"] = nk
            kv_cache["v"] = nv
            k_buf, v_buf = nk, nv

        pos_l = doc_pos.long()
        k_buf[active_rows, pos_l] = k
        v_buf[active_rows, pos_l] = v

        rep = self.nh // self.nkv
        ks = k_buf[active_rows, :max_need].repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        vs = v_buf[active_rows, :max_need].repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
        qs = q.unsqueeze(2)
        valid_mask = (torch.arange(max_need, device=x_t.device).unsqueeze(0) <= pos_l.unsqueeze(1)).view(B_act, 1, 1, max_need)
        o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=valid_mask).squeeze(2)
        o = o * torch.sigmoid(gate)
        return self.o_proj(o.reshape(B_act, self.nh * self.hd))


class VarlenSparseMoE(nn.Module):
    def __init__(self, cfg: ByteWeaveConfig):
        super().__init__()
        d = cfg.d_model
        self.n_exp = cfg.n_experts
        self.top_k = cfg.top_k
        self.moe_inter = cfg.moe_inter
        self.score_mode = str(cfg.moe_score_mode)
        self.gate = nn.Linear(d, self.n_exp, bias=False)
        self.register_buffer("aux_bias", torch.zeros(self.n_exp, dtype=torch.float32), persistent=True)
        self.register_buffer("aux_load_accum", torch.zeros(self.n_exp, dtype=torch.float32), persistent=False)
        self.gate_up_proj = nn.Parameter(torch.randn(self.n_exp, 2 * self.moe_inter, d) * cfg.initializer_range)
        self.down_proj = nn.Parameter(torch.randn(self.n_exp, d, self.moe_inter) * cfg.initializer_range)
        self.shared_gate_up = nn.Linear(d, 2 * cfg.shared_inter, bias=False)
        self.shared_down = nn.Linear(cfg.shared_inter, d, bias=False)
        self.shared_gate = nn.Linear(d, 1, bias=False)

    def forward(self, x: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        T, D = x.shape
        if T == 0:
            return x
        logits = self.gate(x)
        if self.score_mode == "sigmoid":
            # DeepSeek-V3 non-saturating sigmoid affinity: Top-1 certainty never collapses Top-2 ranking!
            aff = torch.sigmoid(logits.float())
            scores = aff + self.aux_bias
            _, top_idx = torch.topk(scores, self.top_k, dim=-1)
            top_w = torch.gather(aff, -1, top_idx)
        elif self.score_mode == "pre_softmax":
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            scores = logits.float() + self.aux_bias
            _, top_idx = torch.topk(scores, self.top_k, dim=-1)
            top_w = torch.gather(probs, -1, top_idx)
        else:
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            scores = probs + self.aux_bias
            _, top_idx = torch.topk(scores, self.top_k, dim=-1)
            top_w = torch.gather(probs, -1, top_idx)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)

        flat_idx = top_idx.reshape(-1)

        if x.is_cuda and hasattr(torch, "_grouped_mm") and x.dtype == torch.bfloat16 and self.top_k == 2:
            # 2-pass 64E Counting-Sort + zero-atomic gather + checkpointed SwiGLU + zero-atomic combine!
            counts_i32, offs, tok_ids, inv_order = triton_moe_counting_sort_top2(flat_idx, self.n_exp, self.top_k)
            if self.training:
                with torch.no_grad():
                    if token_mask is not None:
                        tm = token_mask.unsqueeze(-1).expand(-1, self.top_k).reshape(-1).float()
                        counts_real = torch.zeros(self.n_exp, device=x.device, dtype=torch.float32)
                        counts_real.scatter_add_(0, flat_idx.long(), tm)
                        self.aux_load_accum.add_(counts_real)
                    else:
                        self.aux_load_accum.add_(counts_i32.float())
            zero_mask = (counts_i32 == 0)
            x_perm = triton_moe_gather_top2(x, tok_ids, inv_order)
            gu = safe_grouped_mm(x_perm, self.gate_up_proj, offs, zero_mask)
            act = triton_swiglu_checkpointed(gu)
            y_perm = safe_grouped_mm(act, self.down_proj, offs, zero_mask)
            out = triton_moe_combine_top2(y_perm, None, top_w, inv_order=inv_order)
        else:
            if self.training:
                with torch.no_grad():
                    if token_mask is not None:
                        tm = token_mask.unsqueeze(-1).expand(-1, self.top_k).reshape(-1).float()
                        counts_real = torch.zeros(self.n_exp, device=x.device, dtype=torch.float32)
                        counts_real.scatter_add_(0, flat_idx.long(), tm)
                        self.aux_load_accum.add_(counts_real)
                    else:
                        counts_f = torch.histc(flat_idx.float(), bins=self.n_exp, min=0, max=self.n_exp - 1)
                        self.aux_load_accum.add_(counts_f)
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

        s_act = triton_swiglu_checkpointed(self.shared_gate_up(x))
        sy = self.shared_down(s_act) * torch.sigmoid(self.shared_gate(x))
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
            self.mod_router = nn.Linear(cfg.d_model, 1, bias=False)
            self.mod_aux_router = nn.Linear(cfg.d_model, 1, bias=True)
            pos_w_val = (1.0 - self.mod_capacity) / max(self.mod_capacity, 1e-4)
            self.register_buffer("_mod_pos_w", torch.tensor(pos_w_val, dtype=torch.float32), persistent=False)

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
            # Static `k_buf` per `m_cap` bucket prevents Dynamo recompiles, while `k_real_t` restricts
            # selection & BCE teacher targets strictly to `mod_capacity * n_real` (zero padding inflation!).
            k_buf = min(T, max(16, ((int(T * self.mod_capacity) + 15) // 16) * 16))
            r_logits = self.mod_router(h_post).squeeze(-1).float()
            if real_mask is not None:
                rm_f = real_mask.float()
                rm_den = rm_f.sum().clamp(min=1.0)
                k_real_t = (rm_den * self.mod_capacity).round().clamp(min=1.0, max=float(k_buf))
                r_scores = torch.where(real_mask, r_logits, torch.full_like(r_logits, -1e4))
            else:
                rm_f = None
                rm_den = None
                k_real_t = torch.tensor(float(k_buf), device=x.device, dtype=torch.float32)
                r_scores = r_logits

            # Sorted top-k ranks real tokens first; mask out ranks >= k_real_t, then sort indices ascending
            # so `index_select` and `index_add` access HBM/L2 in monotonic coalesced order!
            _, top_idx_ranked = torch.topk(r_scores, k_buf, dim=0, sorted=True)
            rank_valid = (torch.arange(k_buf, device=x.device, dtype=torch.float32) < k_real_t)
            top_idx, sort_perm = torch.sort(top_idx_ranked)
            slot_active = rank_valid.index_select(0, sort_perm)
            if real_mask is not None:
                slot_active = slot_active & real_mask.index_select(0, top_idx)

            with torch.no_grad():
                in_topk = torch.zeros_like(r_scores)
                in_topk.scatter_(0, top_idx, slot_active.float())

            aux_logits = self.mod_aux_router(h_post.detach()).squeeze(-1).float()
            bce_raw = F.binary_cross_entropy_with_logits(
                aux_logits, in_topk, pos_weight=self._mod_pos_w, reduction="none"
            )
            if rm_f is not None and rm_den is not None:
                mod_bce = (bce_raw * rm_f).sum() / rm_den
                mod_z = (r_logits.pow(2) * rm_f).sum() / rm_den
            else:
                mod_bce = bce_raw.mean()
                mod_z = r_logits.pow(2).mean()
            mod_aux = mod_bce + 1e-3 * mod_z

            x_sel = h_post.index_select(0, top_idx)
            y_sel = self.mlp(x_sel, token_mask=slot_active)
            r_sel = r_logits.index_select(0, top_idx)
            w_sel_f = (1.0 + 0.5 * torch.tanh(r_sel)) * slot_active.float()
            w_sel = w_sel_f.unsqueeze(-1).to(y_sel.dtype)
            x = x.index_add(0, top_idx, y_sel * w_sel)
            return x, mod_aux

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
                else:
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

    def step_incremental(
        self,
        x_act: torch.Tensor,
        bb_cache: dict,
        active_rows: torch.Tensor,
        doc_pos_act: torch.Tensor,
    ) -> torch.Tensor:
        """Run 20/24-layer Backbone ONLY on active chunk-boundary sequences (~1/9.6 of byte steps!)."""
        cos_t, sin_t = self.rope_cache.lookup(doc_pos_act, x_act.dtype)
        for i, layer in enumerate(self.layers):
            r = layer.in_norm(x_act)
            if layer.is_full_attn:
                x_act = x_act + layer.mixer.step_incremental(
                    r, bb_cache["attn"][i], active_rows, doc_pos_act, cos_t, sin_t
                )
            else:
                l_conv = bb_cache["gdn_conv"][i][active_rows]
                l_S = bb_cache["gdn_S"][i][active_rows]
                dx = layer.mixer.step_incremental(r, l_conv, l_S, doc_pos_act)
                bb_cache["gdn_conv"][i][active_rows] = l_conv
                bb_cache["gdn_S"][i][active_rows] = l_S
                x_act = x_act + dx

            h_post = layer.post_norm(x_act)
            if not layer.use_mod:
                x_act = x_act + layer.mlp(h_post, token_mask=None)
            elif layer.mod_force_full_eval:
                r_all = layer.mod_router(h_post).squeeze(-1).float()
                w = (1.0 + 0.5 * torch.tanh(r_all)).unsqueeze(-1).to(x_act.dtype)
                x_act = x_act + w * layer.mlp(h_post, token_mask=None)
            else:
                sel_mask = layer.mod_aux_router(h_post).squeeze(-1) > 0.0
                sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(-1)
                if sel_idx.numel() > 0:
                    x_sel = h_post.index_select(0, sel_idx)
                    y_sel = layer.mlp(x_sel, token_mask=None)
                    r_sel = layer.mod_router(x_sel).squeeze(-1).float()
                    w_sel = (1.0 + 0.5 * torch.tanh(r_sel)).unsqueeze(-1).to(y_sel.dtype)
                    x_act = x_act.index_add(0, sel_idx, y_sel * w_sel)
        return self.norm(x_act)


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
# Strictly-Causal UTF-8 Priors (Lead-Byte V5 & Codepoint-End V6) + Dynamic Chunk Stage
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
    return 0.60 * is_lead.float() + 0.35 * (prev_ws & (~is_ws)).float() - 0.30 * is_cont.float() - 0.04


def _compute_utf8_cp_end_prior_impl(flat_ids: torch.Tensor, pos0: torch.Tensor, eos_byte: int) -> torch.Tensor:
    """Strictly-causal UTF-8 codepoint-end prior (`fut_diff == 0`, `doc_leak == 0`).

    Fires right as a 1/2/3/4-byte UTF-8 character completes (using only <= 3 past bytes in the same document),
    so the Backbone updates BEFORE predicting the high-entropy first byte of the next character.
    """
    b = flat_ids.reshape(-1)
    is_ascii = b < 0x80
    is_cont = (b >= 0x80) & (b <= 0xBF)
    b_m1 = torch.roll(b, 1, 0)
    b_m2 = torch.roll(b, 2, 0)
    b_m3 = torch.roll(b, 3, 0)

    end_2b = (pos0 >= 1) & is_cont & (b_m1 >= 0xC2) & (b_m1 <= 0xDF)
    end_3b = (pos0 >= 2) & is_cont & (b_m1 >= 0x80) & (b_m1 <= 0xBF) & (b_m2 >= 0xE0) & (b_m2 <= 0xEF)
    end_4b = (
        (pos0 >= 3)
        & is_cont
        & (b_m1 >= 0x80) & (b_m1 <= 0xBF)
        & (b_m2 >= 0x80) & (b_m2 <= 0xBF)
        & (b_m3 >= 0xF0) & (b_m3 <= 0xF4)
    )
    mb_end = end_2b | end_3b | end_4b
    is_mb_mid = (b >= 0x80) & (b <= 0xF7) & (~mb_end)
    is_ws = (b == 0x20) | (b == 0x0A) | (b == 0x09) | (b == eos_byte)
    # Script-balanced causal prior:
    # - Exact zero-sum on 3-byte CJK chars (-0.35 - 0.35 + 0.70 = 0.00), firing at char completion (zero 1-char lag).
    # - Near-zero mean on ASCII English/Code (+0.35 on whitespace/EOS, -0.08 on mid-word letters -> no over-splitting).
    return (
        0.70 * mb_end.float()
        - 0.35 * is_mb_mid.float()
        + 0.35 * is_ws.float()
        - 0.08 * (is_ascii & (~is_ws)).float()
    )


_COMPILED_UTF8_PRIOR = None
_COMPILED_UTF8_CP_END_PRIOR = None


def compute_utf8_causal_prior(
    byte_ids: torch.Tensor,
    eos_byte: int = EOS_BYTE,
    cp_end_mode: bool = False,
    pos0: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    global _COMPILED_UTF8_PRIOR, _COMPILED_UTF8_CP_END_PRIOR
    if cp_end_mode:
        assert pos0 is not None, "`pos0` is required when `cp_end_mode=True`"
        if byte_ids.is_cuda:
            if _COMPILED_UTF8_CP_END_PRIOR is None:
                _COMPILED_UTF8_CP_END_PRIOR = torch.compile(_compute_utf8_cp_end_prior_impl, dynamic=True)
            return _COMPILED_UTF8_CP_END_PRIOR(byte_ids, pos0, eos_byte)
        return _compute_utf8_cp_end_prior_impl(byte_ids, pos0, eos_byte)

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
    # Algebraically exact 1.0 forward value in ANY floating-point precision (eliminates BF16 0.9961 drift!)
    ste_tok = (1.0 + (c_tok - c_tok.detach())).to(g_up.dtype).unsqueeze(-1)
    h_skip = rms_norm_functional(h_enc_real)
    return h_skip + res_scale.to(g_up.dtype) * (g_up * ste_tok) + F.embedding(pos_in_chunk, pos_emb_w)


_COMPILED_ROUTER_LOGITS = None
_COMPILED_UNPACK_COMBINE = None


def _build_split_tail_cu(cu_real_out: torch.Tensor, total_m: int, m_cap: int, k_tail: int = K_TAIL_SEGS) -> torch.Tensor:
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
        causal_seg_pool: bool = False,
        use_sac: bool = False,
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
        self.causal_seg_pool = bool(causal_seg_pool)

        self.encoder = VarlenLocalStack(n_enc, d_in, window=swa_win, max_pos=max_pos_cache, eps=eps, use_sac=use_sac)
        self.decoder = VarlenLocalStack(n_dec, d_in, window=swa_win, max_pos=max_pos_cache, eps=eps, use_sac=use_sac)

        self.r_dim = min(64, d_in)
        self.r_qkl = nn.Linear(d_in, 2 * self.r_dim + 1, bias=True)
        self.cos_scale = nn.Parameter(torch.tensor(1.5))
        self.prior_scale = nn.Parameter(torch.tensor(0.5 if use_utf8_prior else 0.0))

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

        up_in = (2 * d_in) if self.causal_seg_pool else d_in
        self.up_proj = nn.Linear(up_in, d_out, bias=False)
        self.span_gate: Optional[nn.Linear] = nn.Linear(d_in, 1, bias=True) if self.causal_seg_pool else None
        self.down_proj = nn.Linear(d_out, d_in, bias=False)
        self.n_pos_emb = max(16, int(max_chunk_len))
        self.pos_in_chunk_emb = nn.Embedding(self.n_pos_emb, d_in)
        nn.init.normal_(self.pos_in_chunk_emb.weight, std=0.15)
        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def _compute_bucket_cap(self, total_m: int, expected_m: int) -> int:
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
        enc_mod = self.encoder._orig_mod if hasattr(self.encoder, "_orig_mod") else self.encoder
        cos_in, sin_in = enc_mod.rope_cache.lookup(pos_in, x_buf.dtype)
        h_enc = self.encoder(x_buf, cu_in, seq_start_in, max_in, cos_in, sin_in)
        h_real = h_enc[:n_real_toks]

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

        after_eos = torch.zeros_like(is_start)
        if eos_mask is not None and n_real_toks > 1:
            after_eos[1:] = eos_mask[: n_real_toks - 1].bool()
        hard_reset = is_start | after_eos

        p_raw = torch.sigmoid(logits)
        p_real = torch.where(hard_reset, torch.ones_like(p_raw), p_raw)
        b_raw = (p_real >= 0.5)
        if pad_mask is not None:
            b_raw = b_raw & (~pad_mask[:n_real_toks])

        b_real, pos_in_chunk, loc_cid, row_counts = triton_causal_chunk_plan(
            b_raw, cu_real, max_chunk_len=self.max_chunk_len, max_pos_emb=self.n_pos_emb,
            eos_mask=eos_mask, pad_mask=pad_mask,
        )

        forced_max = b_real & (~b_raw) & (~hard_reset)
        p_eff = torch.where(forced_max, 0.5 + (p_real - p_real.detach()), p_real)

        valid_rat = ~hard_reset
        if pad_mask is not None:
            valid_rat = valid_rat & (~pad_mask[:n_real_toks])
        vf = valid_rat.float()
        v_denom = vf.sum().clamp(min=1.0)
        F_batch = (b_real.float() * vf).sum() / v_denom
        G_batch = (p_real.float() * vf).sum() / v_denom
        N = self.target_bpc
        ratio_loss = (N / (N - 1.0)) * ((N - 1.0) * F_batch * G_batch + (1.0 - F_batch) * (1.0 - G_batch))

        sel_idx = torch.nonzero(b_real, as_tuple=False).squeeze(-1)
        total_m = int(sel_idx.numel())
        m_cap = self._compute_bucket_cap(total_m, expected_out_m)

        cu_real_out = torch.zeros(n_real_seqs + 1, device=x_buf.device, dtype=torch.int32)
        cu_real_out[1:] = row_counts.cumsum(0).to(torch.int32)
        cu_out = _build_split_tail_cu(cu_real_out, total_m, m_cap, k_tail=K_TAIL_SEGS)
        cu_out_long = cu_out.long()

        max_out = static_max_out
        if total_m > 0 and (m_cap - total_m) // K_TAIL_SEGS + 1 > max_out:
            max_out = (((m_cap - total_m) // K_TAIL_SEGS + 1024) // 1024) * 1024

        seq_ids = torch.repeat_interleave(
            torch.arange(n_real_seqs, device=x_buf.device, dtype=torch.int64),
            (cu_real[1:] - cu_real[:-1]).long(),
            output_size=n_real_toks,
        )
        global_cid = cu_real_out[seq_ids].long() + loc_cid.long()

        if self.causal_seg_pool and self.span_gate is not None:
            # 2-Slot Causal Completed-Span Pooling: pairs h_norm[t_c] with gated mean of chunk (c - 1) (< t_c!).
            # Zeroed at `hard_reset[sel_idx]` -> exact `fut_diff == 0.0` AND `doc_leak == 0.0` AND O(1) incremental!
            w_span = torch.sigmoid(self.span_gate(h_norm).float())
            seg_num = torch.zeros((total_m, self.d_in), device=x_buf.device, dtype=torch.float32)
            seg_den = torch.zeros((total_m, 1), device=x_buf.device, dtype=torch.float32)
            seg_num.index_add_(0, global_cid, h_norm.float() * w_span)
            seg_den.index_add_(0, global_cid, w_span)
            seg_mean = (seg_num / seg_den.clamp(min=1e-6)).to(h_norm.dtype)
            prev_mean = torch.zeros_like(seg_mean)
            if total_m > 1:
                prev_mean[1:] = seg_mean[:-1]
            rst_chunk = hard_reset[sel_idx].unsqueeze(-1)
            prev_mean = torch.where(rst_chunk, torch.zeros_like(prev_mean), prev_mean)
            up_in = torch.cat([h_norm[sel_idx], prev_mean], dim=-1)
            z_sel = rms_norm_functional(self.up_proj(up_in))
        else:
            z_sel = rms_norm_functional(self.up_proj(h_norm[sel_idx]))

        z_buf = torch.zeros((m_cap, self.d_out), device=x_buf.device, dtype=x_buf.dtype)
        z_buf[:total_m] = z_sel

        eos_out = None
        if eos_mask is not None:
            eos_out = torch.zeros(total_m, device=x_buf.device, dtype=torch.bool)
            eos_out.index_put_((global_cid,), eos_mask[:n_real_toks].bool(), accumulate=True)

        pad_out = None
        if pad_mask is not None:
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

        g_proj = rms_norm_functional(self.down_proj(rms_norm_functional(g_buf[:total_m])))
        p_sel = p_eff[sel_idx]
        g_smooth = triton_flat_ema(g_proj, p_sel)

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
# 3-Tier Multi-Rate Incremental Decode Cache (Exact `max_diff == 0` O(1) Local + Sparse Backbone)
# ======================================================================================

class _StageIncrementalState:
    def __init__(self, stage: DynamicChunkStage, batch_size: int, device: torch.device, dtype: torch.dtype):
        B = int(batch_size)
        enc_mod = stage.encoder._orig_mod if hasattr(stage.encoder, "_orig_mod") else stage.encoder
        dec_mod = stage.decoder._orig_mod if hasattr(stage.decoder, "_orig_mod") else stage.decoder

        self.enc_conv = [torch.zeros((B, 3, blk.d), device=device, dtype=dtype) for blk in enc_mod.layers]
        self.enc_k = [torch.zeros((B, blk.window + 1, blk.nkv, blk.hd), device=device, dtype=dtype) for blk in enc_mod.layers]
        self.enc_v = [torch.zeros((B, blk.window + 1, blk.nkv, blk.hd), device=device, dtype=dtype) for blk in enc_mod.layers]

        self.dec_conv = [torch.zeros((B, 3, blk.d), device=device, dtype=dtype) for blk in dec_mod.layers]
        self.dec_k = [torch.zeros((B, blk.window + 1, blk.nkv, blk.hd), device=device, dtype=dtype) for blk in dec_mod.layers]
        self.dec_v = [torch.zeros((B, blk.window + 1, blk.nkv, blk.hd), device=device, dtype=dtype) for blk in dec_mod.layers]

        self.doc_pos = torch.zeros((B,), device=device, dtype=torch.int32)
        self.total_steps = torch.zeros((B,), device=device, dtype=torch.int32)
        self.run_len = torch.zeros((B,), device=device, dtype=torch.int32)
        self.prev_was_eos = torch.zeros((B,), device=device, dtype=torch.bool)
        self.prev_kf = torch.zeros((B, stage.r_dim), device=device, dtype=torch.float32)
        self.ema_state = torch.zeros((B, stage.d_in), device=device, dtype=torch.float32)
        self.g_up = torch.zeros((B, stage.d_in), device=device, dtype=dtype)
        self.span_num = torch.zeros((B, stage.d_in), device=device, dtype=torch.float32)
        self.span_den = torch.zeros((B, 1), device=device, dtype=torch.float32)

    def clone_local(self) -> "_StageIncrementalState":
        out = object.__new__(_StageIncrementalState)
        out.enc_conv = [t.clone() for t in self.enc_conv]
        out.enc_k = [t.clone() for t in self.enc_k]
        out.enc_v = [t.clone() for t in self.enc_v]
        out.dec_conv = [t.clone() for t in self.dec_conv]
        out.dec_k = [t.clone() for t in self.dec_k]
        out.dec_v = [t.clone() for t in self.dec_v]
        out.doc_pos = self.doc_pos.clone()
        out.total_steps = self.total_steps.clone()
        out.run_len = self.run_len.clone()
        out.prev_was_eos = self.prev_was_eos.clone()
        out.prev_kf = self.prev_kf.clone()
        out.ema_state = self.ema_state.clone()
        out.g_up = self.g_up.clone()
        out.span_num = self.span_num.clone()
        out.span_den = self.span_den.clone()
        return out


class ByteWeaveIncrementalCache:
    """3-Tier Multi-Rate Incremental State:
    - Tier 0 (Stage 0): updated every byte (O(1) ring buffers).
    - Tier 1 (Stage 1): updated ONLY when `b_real0 == True` (~1/3 of bytes).
    - Tier 2 (Backbone): updated ONLY when `b_real0 & b_real1 == True` (~1/9.6 of bytes),
      holding O(1) FP32 GDN recurrent matrices `S` + chunk-level Full-Attention KV (~2.5x smaller than BPE!).
    """

    def __init__(self, model: "ByteWeaveForCausalLM", batch_size: int = 1, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None):
        p0 = next(model.parameters())
        dev = device if device is not None else p0.device
        dt = dtype if dtype is not None else p0.dtype
        B = int(batch_size)
        self.batch_size = B
        self.device = dev
        self.dtype = dt

        self.s0 = _StageIncrementalState(model.stage0, B, dev, dt)
        self.s1 = _StageIncrementalState(model.stage1, B, dev, dt) if model.stage1 is not None else None

        # Byte-level causal history for UTF-8 priors, N-gram hash, and 8-state RFC-3629 UTF-8 DFA
        self.byte_hist = torch.zeros((B, 5), device=dev, dtype=torch.long)
        self.prev_ws = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.prev_byte_was_eos = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.utf8_dfa_state = torch.zeros((B,), device=dev, dtype=torch.long)

        bb = model.backbone._orig_mod if hasattr(model.backbone, "_orig_mod") else model.backbone
        cfg = model.cfg
        self.bb_doc_pos = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.bb_prev_was_eos = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.bb_cache = {
            "gdn_conv": [
                torch.zeros((B, 3, blk.mixer.conv_dim), device=dev, dtype=dt) if not blk.is_full_attn else None
                for blk in bb.layers
            ],
            "gdn_S": [
                torch.zeros((B, cfg.gdn_nv, cfg.gdn_kd, cfg.gdn_vd), device=dev, dtype=torch.float32) if not blk.is_full_attn else None
                for blk in bb.layers
            ],
            "attn": [
                {"batch_size": B, "k": None, "v": None} if blk.is_full_attn else None
                for blk in bb.layers
            ],
        }
        self.backbone_calls = 0
        self.stage1_calls = 0
        self.byte_steps = 0

    def snapshot_local_tiers(self) -> dict:
        """Fast <600 KiB snapshot of Stage-0/1 local tiers for zero-Stage2-copy self-speculative drafting!"""
        return {
            "s0": self.s0.clone_local(),
            "s1": self.s1.clone_local() if self.s1 is not None else None,
            "byte_hist": self.byte_hist.clone(),
            "prev_ws": self.prev_ws.clone(),
            "prev_byte_was_eos": self.prev_byte_was_eos.clone(),
            "utf8_dfa_state": self.utf8_dfa_state.clone(),
            "stage1_calls": self.stage1_calls,
            "byte_steps": self.byte_steps,
        }

    def restore_local_tiers(self, snap: dict):
        self.s0 = snap["s0"].clone_local()
        self.s1 = snap["s1"].clone_local() if snap["s1"] is not None else None
        self.byte_hist = snap["byte_hist"].clone()
        self.prev_ws = snap["prev_ws"].clone()
        self.prev_byte_was_eos = snap["prev_byte_was_eos"].clone()
        self.utf8_dfa_state = snap["utf8_dfa_state"].clone()
        self.stage1_calls = snap["stage1_calls"]
        self.byte_steps = snap["byte_steps"]


# ======================================================================================
# Unified ByteWeave Model (1-Stage or 2-Stage Hierarchical H-Net + V5/V6 + Multi-Rate Cache)
# ======================================================================================

class ByteWeaveForCausalLM(nn.Module):
    def __init__(self, cfg: ByteWeaveConfig):
        super().__init__()
        self.cfg = cfg
        self.byte_emb = nn.Embedding(cfg.vocab_size, cfg.d0)
        nn.init.normal_(self.byte_emb.weight, std=cfg.initializer_range)

        if cfg.ngram_hash_vocab > 0:
            self.ngram_emb3 = nn.Embedding(cfg.ngram_hash_vocab, cfg.d0)
            self.ngram_emb6 = nn.Embedding(cfg.ngram_hash_vocab, cfg.d0)
            self.ngram_gate = nn.Linear(cfg.d0, cfg.d0, bias=True)
        else:
            self.ngram_emb3 = None
            self.ngram_emb6 = None
            self.ngram_gate = None

        if cfg.stages == 1:
            self.stage0 = DynamicChunkStage(
                d_in=cfg.d0, d_out=cfg.d_model,
                n_enc=cfg.n_enc0, n_dec=cfg.n_dec0, swa_win=cfg.swa_win0,
                target_bpc=cfg.target_bpc0, max_chunk_len=cfg.max_chunk0,
                bucket_align=cfg.bucket_align, bucket_headroom=cfg.bucket_headroom,
                use_utf8_prior=cfg.use_utf8_prior, causal_seg_pool=cfg.causal_seg_pool,
                use_sac=cfg.sac_local_shells, max_pos_cache=cfg.max_pos_cache, eps=cfg.rms_norm_eps,
            )
            self.stage1 = None
        elif cfg.stages == 2:
            self.stage0 = DynamicChunkStage(
                d_in=cfg.d0, d_out=cfg.d1,
                n_enc=cfg.n_enc0, n_dec=cfg.n_dec0, swa_win=cfg.swa_win0,
                target_bpc=cfg.target_bpc0, max_chunk_len=cfg.max_chunk0,
                bucket_align=cfg.bucket_align, bucket_headroom=cfg.bucket_headroom,
                use_utf8_prior=cfg.use_utf8_prior, causal_seg_pool=cfg.causal_seg_pool,
                use_sac=cfg.sac_local_shells, max_pos_cache=cfg.max_pos_cache, eps=cfg.rms_norm_eps,
            )
            self.stage1 = DynamicChunkStage(
                d_in=cfg.d1, d_out=cfg.d_model,
                n_enc=cfg.n_enc1, n_dec=cfg.n_dec1, swa_win=cfg.swa_win1,
                target_bpc=cfg.target_bpc1, max_chunk_len=cfg.max_chunk1,
                bucket_align=cfg.bucket_align, bucket_headroom=cfg.bucket_headroom,
                use_utf8_prior=False, causal_seg_pool=cfg.causal_seg_pool,
                use_sac=cfg.sac_local_shells, max_pos_cache=cfg.max_pos_cache, eps=cfg.rms_norm_eps,
            )
        else:
            raise ValueError(f"Unsupported stages={cfg.stages}, expected 1 or 2")

        self.backbone = ByteWeaveBackbone(cfg)
        self.jepa_pred: Optional[nn.Module] = None
        if cfg.jepa_weight > 0.0:
            jepa_in = (2 * cfg.d_model) if cfg.jepa_action_cond else cfg.d_model
            jepa_hid = max(64, cfg.d_model // 2)
            self.jepa_pred = nn.Sequential(
                nn.Linear(jepa_in, jepa_hid, bias=False),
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
        std = self.cfg.initializer_range
        bb_scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)

        with torch.no_grad():
            for name, m in self.named_modules():
                if isinstance(m, nn.Linear) and not name.endswith(".r_qkl") and m is not self.lm_head:
                    if name.endswith((".mlp.gate", ".shared_gate", ".mod_router", ".mod_aux_router", ".span_gate")):
                        nn.init.normal_(m.weight, mean=0.0, std=0.01)
                    else:
                        nn.init.normal_(m.weight, mean=0.0, std=std)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

            if self.ngram_emb3 is not None and self.ngram_emb6 is not None and self.ngram_gate is not None:
                nn.init.normal_(self.ngram_emb3.weight, mean=0.0, std=std)
                nn.init.normal_(self.ngram_emb6.weight, mean=0.0, std=std)
                nn.init.zeros_(self.ngram_gate.weight)
                nn.init.constant_(self.ngram_gate.bias, -1.0)

            for name, p in self.backbone.named_parameters():
                if name.endswith(("o_proj.weight", "out_proj.weight", "shared_down.weight")):
                    p.normal_(0.0, std * bb_scale)
                elif name.endswith("down_proj") and p.ndim == 3:
                    p.normal_(0.0, std * bb_scale)

            for stg in (self.stage0, self.stage1):
                if stg is None:
                    continue
                for stack in (stg.encoder, stg.decoder):
                    loc_scale = 1.0 / math.sqrt(2.0 * max(stack.n_layers, 1))
                    for name, p in stack.named_parameters():
                        if name.endswith(("o_proj.weight", "mlp_dn.weight")):
                            p.normal_(0.0, std * loc_scale)

            if self.jepa_pred is not None:
                nn.init.normal_(self.jepa_pred[0].weight, mean=0.0, std=1.0 / math.sqrt(self.jepa_pred[0].in_features))
                nn.init.normal_(self.jepa_pred[2].weight, mean=0.0, std=1.0 / math.sqrt(self.jepa_pred[2].in_features))

    def _embed_bytes_parallel(self, flat_ids: torch.Tensor, pos0: torch.Tensor) -> torch.Tensor:
        raw_e = self.byte_emb(flat_ids)
        if self.cfg.ngram_hash_vocab > 0 and self.ngram_emb3 is not None and self.ngram_emb6 is not None and self.ngram_gate is not None:
            V_h = int(self.cfg.ngram_hash_vocab)
            b0 = flat_ids.clamp(0, self.cfg.vocab_size - 1)
            b1 = torch.where(pos0 >= 1, torch.roll(b0, 1, 0), 0)
            b2 = torch.where(pos0 >= 2, torch.roll(b0, 2, 0), 0)
            b3 = torch.where(pos0 >= 3, torch.roll(b0, 3, 0), 0)
            b4 = torch.where(pos0 >= 4, torch.roll(b0, 4, 0), 0)
            b5 = torch.where(pos0 >= 5, torch.roll(b0, 5, 0), 0)
            h3 = (b0 * 1315423911 + b1 * 2654435761 + b2 * 97531) % V_h
            h6 = (h3 + b3 * 16777619 + b4 * 2166136261 + b5 * 40503) % V_h
            ng = self.ngram_emb3(h3) + self.ngram_emb6(h6)
            raw_e = raw_e + torch.sigmoid(self.ngram_gate(raw_e)) * ng
        return rms_norm_functional(raw_e)

    def apply_fp8_training(self) -> int:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        skip_suffixes = (
            ".r_qkl", ".mlp.gate", ".shared_gate", ".shared_gate_up", ".shared_down",
            ".mod_router", ".mod_aux_router", "lm_head", ".up_proj", ".down_proj",
            ".span_gate", "ngram_gate",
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
        z_in_real: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
        if self.cfg.jepa_action_cond and z_in_real is not None:
            zin_u = rms_norm_functional(z_in_real[:M].detach())
            pred_in = torch.cat([z_u[:-h], zin_u[h:]], dim=-1)
            # Predict contextualized backbone delta (g2[t+h] - z2[t+h]) to prevent trivial z2->g2 residual identity shortcut
            tgt = F.layer_norm((z_u[h:] - zin_u[h:]).detach().float(), (self.cfg.d_model,))
        else:
            pred_in = z_u[:-h]
            tgt = F.layer_norm(z_u[h:].detach().float(), (self.cfg.d_model,))
        pred = F.layer_norm(self.jepa_pred(pred_in).float(), (self.cfg.d_model,))
        per_pair = F.smooth_l1_loss(pred, tgt, reduction="none").mean(dim=-1)
        vf = valid.float()
        return (per_pair * vf).sum() / vf.sum().clamp(min=1.0)

    def freeze_routers_for_rl(self, freeze_chunk_routers: bool = True):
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
                if stg.span_gate is not None:
                    for p in stg.span_gate.parameters():
                        p.requires_grad_(False)

    def compile_hot_paths(self, mode: str = "default"):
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
        doc_cu0: Optional[torch.Tensor] = None,
    ) -> dict:
        B, L = byte_ids.shape
        N0 = B * L
        dev = byte_ids.device
        flat_ids = byte_ids.reshape(N0).long()

        if self.cfg.isolate_docs:
            cu0 = doc_cu0.to(device=dev, dtype=torch.int32) if doc_cu0 is not None else build_subdoc_cu_seqlens(byte_ids, self.cfg.eos_byte)
            pos0, seq_start0 = compute_varlen_pos_and_seq_start(cu0, N0)
            n_seqs0 = int(cu0.numel() - 1)
        else:
            cache_key = (B, L, dev)
            if getattr(self, "_s0_meta_key", None) != cache_key:
                self._s0_cu0 = torch.arange(0, (B + 1) * L, L, device=dev, dtype=torch.int32)
                self._s0_pos0 = torch.arange(L, device=dev, dtype=torch.int32).repeat(B)
                self._s0_sst0 = torch.arange(B, device=dev, dtype=torch.int32).repeat_interleave(L) * L
                self._s0_meta_key = cache_key
            cu0, pos0, seq_start0 = self._s0_cu0, self._s0_pos0, self._s0_sst0
            n_seqs0 = B

        x0 = self._embed_bytes_parallel(flat_ids, pos0)

        utf8_prior = (
            compute_utf8_causal_prior(
                flat_ids, self.cfg.eos_byte, cp_end_mode=self.cfg.utf8_cp_end_prior, pos0=pos0
            )
            if self.cfg.use_utf8_prior
            else None
        )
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

        exp_m1 = max(n_seqs0, int(round(N0 / self.cfg.target_bpc0)))
        static_max1 = L
        z1, cu1, cu1_long, max1, ctx0 = self.stage0.forward_encode_and_pack(
            x0, cu0, seq_start0, pos0, L, n_seqs0, N0, exp_m1, static_max1,
            utf8_prior=utf8_prior, eos_mask=eos_mask0, pad_mask=pad_mask0,
        )

        bb_mod = self.backbone._orig_mod if hasattr(self.backbone, "_orig_mod") else self.backbone
        need_real_mask = (bb_mod.n_mod_layers > 0) or has_pad
        if self.stage1 is not None:
            pos1, seq_start1 = compute_varlen_pos_and_seq_start(cu1, z1.size(0))
            exp_m2 = max(n_seqs0, int(round(N0 / (self.cfg.target_bpc0 * self.cfg.target_bpc1))))
            static_max2 = max(256, L // 2)
            z2, cu2, cu2_long, max2, ctx1 = self.stage1.forward_encode_and_pack(
                z1, cu1, seq_start1, pos1, max1, n_seqs0, ctx0["total_m"], exp_m2, static_max2,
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
            z_in_bb_real = z2[:bb_chunks]
            ss_bb_real = seq_start2[:bb_chunks]
            eos_bb_real = ctx1["eos_out"]
            pad_bb_real = ctx1["pad_out"]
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
            z_in_bb_real = z1[:bb_chunks]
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
                jepa_loss = self._compute_varlen_jepa_loss(
                    g_bb_real, ss_bb_real, eos_bb_real, pad_bb_real, z_in_real=z_in_bb_real
                )
                loss = loss + self.cfg.jepa_weight * jepa_loss
                res["jepa_loss"] = jepa_loss
            if compute_aux and mod_aux is not None and self.cfg.mod_aux_weight > 0.0:
                loss = loss + self.cfg.mod_aux_weight * mod_aux
                res["mod_aux_loss"] = mod_aux
            res["loss"] = loss
            res["ce"] = ce
        else:
            res["logits"] = self.lm_head(h_out)
        return res

    # ----------------------------------------------------------------------------------
    # 3-Tier Multi-Rate Incremental Decoding & Intra-Chunk Self-Speculative Engine
    # ----------------------------------------------------------------------------------

    def init_incremental_cache(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> ByteWeaveIncrementalCache:
        return ByteWeaveIncrementalCache(self, batch_size=batch_size, device=device, dtype=dtype)

    def _stage_encode_route_incremental(
        self,
        stage: DynamicChunkStage,
        st: _StageIncrementalState,
        x_act: torch.Tensor,
        active_rows: torch.Tensor,
        eos_act: torch.Tensor,
        utf8_prior_act: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Stage encoder + router on `active_rows`, returning `(h_enc, z_sel_for_b, b_real, p_eff, pos_in_chunk)`."""
        enc_mod = stage.encoder._orig_mod if hasattr(stage.encoder, "_orig_mod") else stage.encoder
        doc_pos = st.doc_pos[active_rows]
        cos_t, sin_t = enc_mod.rope_cache.lookup(doc_pos, x_act.dtype)

        h = x_act
        for li, blk in enumerate(enc_mod.layers):
            c_ring = st.enc_conv[li][active_rows]
            k_ring = st.enc_k[li][active_rows]
            v_ring = st.enc_v[li][active_rows]
            h = blk.step_incremental(h, c_ring, k_ring, v_ring, doc_pos, cos_t, sin_t)
            st.enc_conv[li][active_rows] = c_ring
            st.enc_k[li][active_rows] = k_ring
            st.enc_v[li][active_rows] = v_ring

        h_norm = rms_norm_functional(h)
        qkl = F.linear(h_norm, stage.r_qkl.weight, stage.r_qkl.bias)
        q, k, lin = qkl.split([stage.r_dim, stage.r_dim, 1], dim=-1)
        qf = F.normalize(q.float(), dim=-1, eps=1e-6)
        kf = F.normalize(k.float(), dim=-1, eps=1e-6)
        prev_kf = st.prev_kf[active_rows]
        cos_dissim = -(qf * prev_kf).sum(dim=-1)
        st.prev_kf[active_rows] = kf

        logits = lin.squeeze(-1).float() + stage.cos_scale.float() * cos_dissim
        if stage.use_utf8_prior and utf8_prior_act is not None:
            logits = logits + stage.prior_scale.float() * utf8_prior_act

        prev_eos = st.prev_was_eos[active_rows]
        is_first = (doc_pos == 0)
        hard_reset = is_first | prev_eos

        p_raw = torch.sigmoid(logits)
        p_real = torch.where(hard_reset, torch.ones_like(p_raw), p_raw)
        b_raw = (p_real >= 0.5)

        run_len = st.run_len[active_rows]
        hit_max = (run_len >= stage.max_chunk_len)
        b_real = b_raw | is_first | hit_max | prev_eos

        pos_in_chunk = torch.where(
            b_real,
            torch.zeros_like(run_len),
            torch.minimum(run_len, torch.full_like(run_len, stage.n_pos_emb - 1)),
        )
        new_run = torch.where(b_real, torch.ones_like(run_len), run_len + 1)
        st.run_len[active_rows] = new_run

        forced_max = b_real & (~b_raw) & (~hard_reset)
        p_eff = torch.where(forced_max, torch.full_like(p_real, 0.5), p_real)

        # Build upward vector ONLY for rows where `b_real` fired!
        b_idx = torch.nonzero(b_real, as_tuple=False).squeeze(-1)
        if b_idx.numel() > 0:
            b_rows = active_rows[b_idx]
            hn_b = h_norm[b_idx]
            if stage.causal_seg_pool and stage.span_gate is not None:
                prev_num = st.span_num[b_rows]
                prev_den = st.span_den[b_rows]
                prev_mean = (prev_num / prev_den.clamp(min=1e-6)).to(hn_b.dtype)
                rst_b = hard_reset[b_idx].unsqueeze(-1)
                prev_mean = torch.where(rst_b, torch.zeros_like(prev_mean), prev_mean)
                z_sel = rms_norm_functional(stage.up_proj(torch.cat([hn_b, prev_mean], dim=-1)))
                st.span_num[b_rows] = 0.0
                st.span_den[b_rows] = 0.0
            else:
                z_sel = rms_norm_functional(stage.up_proj(hn_b))
        else:
            z_sel = h_norm.new_zeros((0, stage.d_out))

        if stage.causal_seg_pool and stage.span_gate is not None:
            w_sp = torch.sigmoid(stage.span_gate(h_norm).float())
            st.span_num[active_rows] = st.span_num[active_rows] + h_norm.float() * w_sp
            st.span_den[active_rows] = st.span_den[active_rows] + w_sp

        # Advance doc_pos (resetting to 0 on next step when `isolate_docs` and current token has EOS!)
        next_doc_pos = torch.where(
            eos_act & bool(self.cfg.isolate_docs),
            torch.zeros_like(doc_pos),
            doc_pos + 1,
        )
        st.doc_pos[active_rows] = next_doc_pos
        st.total_steps[active_rows] = st.total_steps[active_rows] + 1
        if self.cfg.flush_on_eos:
            st.prev_was_eos[active_rows] = eos_act
        return h, z_sel, b_real, p_eff, pos_in_chunk

    def _stage_unpack_decode_incremental(
        self,
        stage: DynamicChunkStage,
        st: _StageIncrementalState,
        active_rows: torch.Tensor,
        h_enc_act: torch.Tensor,
        b_real: torch.Tensor,
        p_eff: torch.Tensor,
        pos_in_chunk: torch.Tensor,
        g_parent_b: Optional[torch.Tensor],
        doc_pos_used: torch.Tensor,
    ) -> torch.Tensor:
        b_idx = torch.nonzero(b_real, as_tuple=False).squeeze(-1)
        if b_idx.numel() > 0 and g_parent_b is not None:
            b_rows = active_rows[b_idx]
            g_proj = rms_norm_functional(stage.down_proj(rms_norm_functional(g_parent_b)))
            p_b = p_eff[b_idx].unsqueeze(-1)
            ema_prev = st.ema_state[b_rows]
            ema_new = (1.0 - p_b) * ema_prev + p_b * g_proj.float()
            st.ema_state[b_rows] = ema_new
            st.g_up[b_rows] = ema_new.to(h_enc_act.dtype)

        g_up_act = st.g_up[active_rows]
        dec_in = (
            rms_norm_functional(h_enc_act)
            + stage.res_scale.to(h_enc_act.dtype) * g_up_act
            + stage.pos_in_chunk_emb(pos_in_chunk.long())
        )

        dec_mod = stage.decoder._orig_mod if hasattr(stage.decoder, "_orig_mod") else stage.decoder
        cos_t, sin_t = dec_mod.rope_cache.lookup(doc_pos_used, dec_in.dtype)
        d_cur = dec_in
        for li, blk in enumerate(dec_mod.layers):
            c_ring = st.dec_conv[li][active_rows]
            k_ring = st.dec_k[li][active_rows]
            v_ring = st.dec_v[li][active_rows]
            d_cur = blk.step_incremental(d_cur, c_ring, k_ring, v_ring, doc_pos_used, cos_t, sin_t)
            st.dec_conv[li][active_rows] = c_ring
            st.dec_k[li][active_rows] = k_ring
            st.dec_v[li][active_rows] = v_ring
        return d_cur

    @torch.no_grad()
    def step_bytes_incremental(
        self,
        byte_t: torch.Tensor,
        cache: ByteWeaveIncrementalCache,
        freeze_backbone: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance 3-tier multi-rate state by 1 byte `[B]`, returning `(logits [B, V], triggered_stage2 [B])`."""
        B = cache.batch_size
        dev = cache.device
        dt = cache.dtype
        b_long = byte_t.to(device=dev, dtype=torch.long).view(B)
        all_rows = torch.arange(B, device=dev, dtype=torch.long)

        # Reset byte history on new sub-document when `isolate_docs=True`
        doc_pos0 = cache.s0.doc_pos.clone()
        if self.cfg.isolate_docs and cache.prev_byte_was_eos.any():
            rst_m = (~cache.prev_byte_was_eos).unsqueeze(-1).long()
            cache.byte_hist.mul_(rst_m)

        # Update UTF-8 8-state DFA on GPU (4 KiB table, zero host loop!)
        _, dfa_next = get_utf8_dfa_tables(self.cfg.eos_byte, dev)
        b_clamped_255 = b_long.clamp(0, 255)
        cache.utf8_dfa_state = dfa_next[cache.utf8_dfa_state, b_clamped_255]

        # Embed byte + optional causal rolling N-gram hash
        raw_e = self.byte_emb(b_long).to(dt)
        if self.cfg.ngram_hash_vocab > 0 and self.ngram_emb3 is not None and self.ngram_emb6 is not None and self.ngram_gate is not None:
            V_h = int(self.cfg.ngram_hash_vocab)
            b0 = b_long.clamp(0, self.cfg.vocab_size - 1)
            b1 = torch.where(doc_pos0 >= 1, cache.byte_hist[:, 0], 0)
            b2 = torch.where(doc_pos0 >= 2, cache.byte_hist[:, 1], 0)
            b3 = torch.where(doc_pos0 >= 3, cache.byte_hist[:, 2], 0)
            b4 = torch.where(doc_pos0 >= 4, cache.byte_hist[:, 3], 0)
            b5 = torch.where(doc_pos0 >= 5, cache.byte_hist[:, 4], 0)
            h3 = (b0 * 1315423911 + b1 * 2654435761 + b2 * 97531) % V_h
            h6 = (h3 + b3 * 16777619 + b4 * 2166136261 + b5 * 40503) % V_h
            ng = (self.ngram_emb3(h3) + self.ngram_emb6(h6)).to(dt)
            raw_e = raw_e + torch.sigmoid(self.ngram_gate(raw_e)) * ng
        x0_t = rms_norm_functional(raw_e)

        # Compute exact UTF-8 prior using <=3 past bytes
        utf8_p: Optional[torch.Tensor] = None
        is_ws = (b_long == 0x20) | (b_long == 0x0A) | (b_long == 0x09) | (b_long == self.cfg.eos_byte)
        if self.cfg.use_utf8_prior:
            if self.cfg.utf8_cp_end_prior:
                is_ascii = b_long < 0x80
                is_cont = (b_long >= 0x80) & (b_long <= 0xBF)
                bm1, bm2, bm3 = cache.byte_hist[:, 0], cache.byte_hist[:, 1], cache.byte_hist[:, 2]
                end2 = (doc_pos0 >= 1) & is_cont & (bm1 >= 0xC2) & (bm1 <= 0xDF)
                end3 = (doc_pos0 >= 2) & is_cont & (bm1 >= 0x80) & (bm1 <= 0xBF) & (bm2 >= 0xE0) & (bm2 <= 0xEF)
                end4 = (
                    (doc_pos0 >= 3)
                    & is_cont
                    & (bm1 >= 0x80) & (bm1 <= 0xBF)
                    & (bm2 >= 0x80) & (bm2 <= 0xBF)
                    & (bm3 >= 0xF0) & (bm3 <= 0xF4)
                )
                mb_end = end2 | end3 | end4
                is_mb_mid = (b_long >= 0x80) & (b_long <= 0xF7) & (~mb_end)
                utf8_p = (
                    0.70 * mb_end.float()
                    - 0.35 * is_mb_mid.float()
                    + 0.35 * is_ws.float()
                    - 0.08 * (is_ascii & (~is_ws)).float()
                )
            else:
                is_cont = (b_long >= 0x80) & (b_long <= 0xBF)
                is_lead = (b_long >= 0xC0) & (b_long <= 0xF7)
                utf8_p = 0.60 * is_lead.float() + 0.35 * (cache.prev_ws & (~is_ws)).float() - 0.30 * is_cont.float() - 0.04

        # Shift 5-byte history & whitespace state
        cache.byte_hist[:, 4] = cache.byte_hist[:, 3]
        cache.byte_hist[:, 3] = cache.byte_hist[:, 2]
        cache.byte_hist[:, 2] = cache.byte_hist[:, 1]
        cache.byte_hist[:, 1] = cache.byte_hist[:, 0]
        cache.byte_hist[:, 0] = b_long
        cache.prev_ws = is_ws
        is_doc_eos = (b_long == self.cfg.eos_byte)
        eos0 = is_doc_eos if self.cfg.flush_on_eos else torch.zeros_like(is_ws)
        cache.prev_byte_was_eos = is_doc_eos
        cache.byte_steps += 1

        # Tier 0: Stage 0 encode & route (runs every byte)
        h0, z1_b, b_real0, p_eff0, pos_c0 = self._stage_encode_route_incremental(
            self.stage0, cache.s0, x0_t, all_rows, eos0, utf8_prior_act=utf8_p
        )
        rows_s1 = torch.nonzero(b_real0, as_tuple=False).squeeze(-1)
        triggered_s2 = torch.zeros((B,), device=dev, dtype=torch.bool)
        bb_mod = self.backbone._orig_mod if hasattr(self.backbone, "_orig_mod") else self.backbone

        if self.stage1 is None:
            # 1-Stage H-Net
            g1_b = None
            if rows_s1.numel() > 0:
                triggered_s2[rows_s1] = True
                if not freeze_backbone:
                    bb_pos = cache.bb_doc_pos[rows_s1]
                    g1_b = bb_mod.step_incremental(z1_b, cache.bb_cache, rows_s1, bb_pos)
                    cache.bb_doc_pos[rows_s1] = bb_pos + 1
                    cache.backbone_calls += 1
            h_dec = self._stage_unpack_decode_incremental(
                self.stage0, cache.s0, all_rows, h0, b_real0, p_eff0, pos_c0, g1_b, doc_pos0
            )
        else:
            # 2-Stage H-Net: Stage 1 runs ONLY when `b_real0` fires (~1/3 bytes);
            # Stage 2 Backbone runs ONLY when `b_real0 & b_real1` fires (~1/9.6 bytes)!
            assert cache.s1 is not None
            g1_b = None
            if rows_s1.numel() > 0:
                cache.stage1_calls += 1
                doc_pos1 = cache.s1.doc_pos[rows_s1].clone()
                eos1_now = eos0[rows_s1]
                h1, z2_b, b_real1, p_eff1, pos_c1 = self._stage_encode_route_incremental(
                    self.stage1, cache.s1, z1_b, rows_s1, eos1_now, utf8_prior_act=None
                )
                sub_s2 = torch.nonzero(b_real1, as_tuple=False).squeeze(-1)
                g2_b = None
                if sub_s2.numel() > 0:
                    rows_s2 = rows_s1[sub_s2]
                    triggered_s2[rows_s2] = True
                    if not freeze_backbone:
                        bb_pos = cache.bb_doc_pos[rows_s2]
                        g2_b = bb_mod.step_incremental(z2_b, cache.bb_cache, rows_s2, bb_pos)
                        cache.bb_doc_pos[rows_s2] = bb_pos + 1
                        cache.backbone_calls += 1
                g1_b = self._stage_unpack_decode_incremental(
                    self.stage1, cache.s1, rows_s1, h1, b_real1, p_eff1, pos_c1, g2_b, doc_pos1
                )

            # Propagate intra-chunk Stage-0 EOS onto Stage 1's `prev_was_eos`!
            if self.cfg.flush_on_eos:
                non_b_eos = eos0 & (~b_real0)
                if non_b_eos.any():
                    nb_rows = torch.nonzero(non_b_eos, as_tuple=False).squeeze(-1)
                    cache.s1.prev_was_eos[nb_rows] = True

            h_dec = self._stage_unpack_decode_incremental(
                self.stage0, cache.s0, all_rows, h0, b_real0, p_eff0, pos_c0, g1_b, doc_pos0
            )

        # Unconditionally reset all 3 tiers' sub-document positions right after `eos_byte` when `isolate_docs=True`,
        # matching `build_subdoc_cu_seqlens` across every possible `(b_real0, b_real1, flush_on_eos)` combination!
        if self.cfg.isolate_docs and is_doc_eos.any():
            eos_rows = torch.nonzero(is_doc_eos, as_tuple=False).squeeze(-1)
            cache.s0.doc_pos[eos_rows] = 0
            if cache.s1 is not None:
                cache.s1.doc_pos[eos_rows] = 0
            if not freeze_backbone:
                cache.bb_doc_pos[eos_rows] = 0

        logits = self.lm_head(self.final_norm(h_dec))
        return logits, triggered_s2

    @torch.no_grad()
    def prefill_incremental_cache(
        self,
        byte_ids: torch.Tensor,
        cache: Optional[ByteWeaveIncrementalCache] = None,
    ) -> Tuple[torch.Tensor, ByteWeaveIncrementalCache]:
        """Warm up `ByteWeaveIncrementalCache` over `byte_ids [B, T]` and return final-token `logits [B, V]`."""
        B, T = byte_ids.shape
        if cache is None:
            cache = self.init_incremental_cache(batch_size=B, device=byte_ids.device)
        last_logits = None
        for t in range(T):
            last_logits, _ = self.step_bytes_incremental(byte_ids[:, t], cache, freeze_backbone=False)
        assert last_logits is not None
        return last_logits, cache

    @staticmethod
    def utf8_allowed_next_bytes(seq: List[int], eos_byte: int = EOS_BYTE) -> torch.Tensor:
        """Exact RFC-3629 UTF-8 valid next-byte mask over [0..255]."""
        mask = torch.zeros(256, dtype=torch.bool)
        need_cont = 0
        lo, hi = 0x80, 0xBF
        tail = seq[-3:] if len(seq) >= 3 else seq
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
            mask[0x00:0x80] = True
            mask[0xC2:0xF5] = True
            mask[eos_byte] = True
        return mask

    @staticmethod
    def _sample_byte_probs(
        logits_1d: torch.Tensor,
        dfa_state: int,
        allowed_lut: torch.Tensor,
        temperature: float,
        top_p: float,
        utf8_valid_mask: bool,
    ) -> Tuple[int, Optional[torch.Tensor]]:
        l_f = logits_1d[:256].float()
        if utf8_valid_mask:
            l_f = l_f.masked_fill(~allowed_lut[dfa_state], float("-inf"))
        if temperature <= 0.0:
            return int(l_f.argmax().item()), None
        probs = F.softmax(l_f / temperature, dim=-1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cdf = sp.cumsum(dim=-1)
            keep = (cdf - sp) < top_p
            keep[0] = True
            sp = sp * keep.float()
            sp = sp / sp.sum().clamp(min=1e-8)
            full_p = torch.zeros_like(probs)
            full_p.scatter_(0, si, sp)
            probs = full_p
        nxt = int(torch.multinomial(probs, 1).item())
        return nxt, probs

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
        use_cache: bool = True,
        speculative_k: int = 0,
    ) -> str:
        """Generate UTF-8 text using 3-tier multi-rate incremental cache & optional intra-chunk self-speculation.

        - `use_cache=True` (default): O(1) Stage-0/1 ring updates + Stage-2 Backbone invoked ONLY ~1 in 9.6 bytes!
        - `speculative_k > 0`: Intra-Chunk Self-Speculative Decoding — drafts up to `speculative_k` bytes with
          frozen `g2` (zero rejection needed before chunk boundary + exact Leviathan rejection sampling past boundary).
        - `use_cache=False`: Legacy O(L^2) full-recompute path for regression testing.
        """
        was_training = self.training
        prev_swapped = self._swapped_to_eager
        self.eval()
        self._swap_eager(True)
        dev = next(self.parameters()).device
        try:
            prompt_bytes = list(prompt.encode("utf-8"))
            seq = ([self.cfg.eos_byte] if prepend_eos else []) + prompt_bytes
            if len(seq) == 0:
                seq = [self.cfg.eos_byte]
            gen_bytes: List[int] = []

            eff_max_ctx = max(2, min(int(max_ctx_bytes), int(self.cfg.max_pos_cache)))

            def _slice_ctx(raw_seq: List[int], limit: int) -> List[int]:
                if len(raw_seq) <= limit:
                    return list(raw_seq)
                keep_n = max(1, limit - (1 if prepend_eos else 0))
                win = raw_seq[-keep_n:]
                k = 0
                while k < len(win) and (win[k] & 0xC0) == 0x80:
                    k += 1
                trimmed = win[k:] if k < len(win) else win[-1:]
                return ([self.cfg.eos_byte] if prepend_eos else []) + trimmed

            if not use_cache:
                for _ in range(max_new_bytes):
                    ctx_seq = _slice_ctx(seq, eff_max_ctx)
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

            # Fast 3-Tier Multi-Rate Incremental Cache Path + GPU UTF-8 8-state DFA (strictly respects max_ctx_bytes!)
            allowed_lut, _ = get_utf8_dfa_tables(self.cfg.eos_byte, dev)
            ctx_init = _slice_ctx(seq, eff_max_ctx)
            inp0 = torch.tensor([ctx_init], device=dev, dtype=torch.long)
            logits_cur, cache = self.prefill_incremental_cache(inp0)
            ctx_len = len(ctx_init)
            nxt, _ = self._sample_byte_probs(
                logits_cur[0], int(cache.utf8_dfa_state[0].item()),
                allowed_lut, temperature, top_p, utf8_valid_mask,
            )
            if nxt == self.cfg.eos_byte or max_new_bytes <= 0:
                return ""
            seq.append(nxt)
            gen_bytes.append(nxt)

            while len(gen_bytes) < max_new_bytes:
                # Once at `eff_max_ctx` sliding window, use 1 parallel forward pass instead of rebuilding cache byte-by-byte!
                if ctx_len >= eff_max_ctx:
                    ctx_win = _slice_ctx(seq, eff_max_ctx)
                    inp_win = torch.tensor([ctx_win], device=dev, dtype=torch.long)
                    out_win = self.forward(inp_win, targets=None, compute_aux=False, use_compiled_ce=False)
                    logits_cur = out_win["logits"][0, -1]
                    _, dfa_nxt = get_utf8_dfa_tables(self.cfg.eos_byte, dev)
                    dfa_st = 0
                    for b_v in ctx_win:
                        dfa_st = int(dfa_nxt[dfa_st, min(max(int(b_v), 0), 255)].item())
                    nxt, _ = self._sample_byte_probs(
                        logits_cur, dfa_st,
                        allowed_lut, temperature, top_p, utf8_valid_mask,
                    )
                    if nxt == self.cfg.eos_byte:
                        break
                    seq.append(nxt)
                    gen_bytes.append(nxt)
                    continue

                rem = max_new_bytes - len(gen_bytes)
                max_before_cap = eff_max_ctx - ctx_len
                if speculative_k <= 1 or rem <= 1 or max_before_cap <= 1:
                    b_in = torch.tensor([gen_bytes[-1]], device=dev, dtype=torch.long)
                    logits_cur, _ = self.step_bytes_incremental(b_in, cache, freeze_backbone=False)
                    ctx_len += 1
                    nxt, _ = self._sample_byte_probs(
                        logits_cur[0], int(cache.utf8_dfa_state[0].item()),
                        allowed_lut, temperature, top_p, utf8_valid_mask,
                    )
                    if nxt == self.cfg.eos_byte:
                        break
                    seq.append(nxt)
                    gen_bytes.append(nxt)
                    continue

                # Intra-Chunk Self-Speculative Window (bounded to stay within `eff_max_ctx`):
                win_k = min(int(speculative_k), rem, max_before_cap)
                hit_eos = False
                j = 0
                while j < win_k and len(gen_bytes) < max_new_bytes and ctx_len < eff_max_ctx:
                    snap_pre = cache.snapshot_local_tiers()
                    cur_byte = gen_bytes[-1]
                    b_in = torch.tensor([cur_byte], device=dev, dtype=torch.long)
                    logits_draft, trig_s2 = self.step_bytes_incremental(b_in, cache, freeze_backbone=True)

                    if not bool(trig_s2[0].item()):
                        ctx_len += 1
                        nxt, _ = self._sample_byte_probs(
                            logits_draft[0], int(cache.utf8_dfa_state[0].item()),
                            allowed_lut, temperature, top_p, utf8_valid_mask,
                        )
                        if nxt == self.cfg.eos_byte:
                            hit_eos = True
                            break
                        seq.append(nxt)
                        gen_bytes.append(nxt)
                        j += 1
                    else:
                        over_k = min(3, max_new_bytes - len(gen_bytes), eff_max_ctx - ctx_len)
                        draft_tokens: List[int] = []
                        draft_probs: List[Optional[torch.Tensor]] = []
                        for ob in range(over_k):
                            if ob > 0:
                                b_ob = torch.tensor([draft_tokens[-1]], device=dev, dtype=torch.long)
                                logits_draft, _ = self.step_bytes_incremental(b_ob, cache, freeze_backbone=True)
                            cand, q_p = self._sample_byte_probs(
                                logits_draft[0], int(cache.utf8_dfa_state[0].item()),
                                allowed_lut, temperature, top_p, utf8_valid_mask,
                            )
                            draft_tokens.append(cand)
                            draft_probs.append(q_p)
                            if cand == self.cfg.eos_byte:
                                break

                        cache.restore_local_tiers(snap_pre)
                        feed_b = cur_byte
                        for idx_d, (cand, q_p) in enumerate(zip(draft_tokens, draft_probs)):
                            b_ver = torch.tensor([feed_b], device=dev, dtype=torch.long)
                            logits_true, _ = self.step_bytes_incremental(b_ver, cache, freeze_backbone=False)
                            ctx_len += 1
                            dfa_st = int(cache.utf8_dfa_state[0].item())
                            if temperature <= 0.0:
                                true_tok, _ = self._sample_byte_probs(
                                    logits_true[0], dfa_st, allowed_lut, temperature, top_p, utf8_valid_mask
                                )
                                accepted = (cand == true_tok)
                                final_tok = true_tok
                            else:
                                _, p_p = self._sample_byte_probs(
                                    logits_true[0], dfa_st, allowed_lut, temperature, top_p, utf8_valid_mask
                                )
                                assert p_p is not None and q_p is not None
                                p_c = float(p_p[cand].item())
                                q_c = max(float(q_p[cand].item()), 1e-12)
                                if float(torch.rand((), device=dev).item()) < min(1.0, p_c / q_c):
                                    accepted = True
                                    final_tok = cand
                                else:
                                    accepted = False
                                    resid = (p_p - q_p).clamp(min=0.0)
                                    r_sum = float(resid.sum().item())
                                    if r_sum > 1e-8:
                                        final_tok = int(torch.multinomial(resid / r_sum, 1).item())
                                    else:
                                        final_tok = int(torch.multinomial(p_p, 1).item())

                            if final_tok == self.cfg.eos_byte:
                                hit_eos = True
                                break
                            seq.append(final_tok)
                            gen_bytes.append(final_tok)
                            feed_b = final_tok
                            if (not accepted) or len(gen_bytes) >= max_new_bytes or ctx_len >= eff_max_ctx:
                                break
                        break
                if hit_eos:
                    break

            return bytes(gen_bytes).decode("utf-8", errors="replace")
        finally:
            if not prev_swapped:
                self._swap_eager(False)
            if was_training:
                self.train()


# Clean Pareto preset aliases & backward-compatible class aliases
ByteWeaveConfig.preset_2b_pareto = ByteWeaveConfig.preset_2b_v5_pareto
ByteWeaveConfig.preset_7_5b_pareto = ByteWeaveConfig.preset_7_5b_v5_pareto
ByteWeaveConfig.preset_2b_v6 = ByteWeaveConfig.preset_2b_v6_pareto
ByteWeaveConfig.preset_7_5b_v6 = ByteWeaveConfig.preset_7_5b_v6_pareto
PixelV4MoEConfig = ByteWeaveConfig
PixelV4Backbone2B = ByteWeaveBackbone
PixelV4MoE2B = ByteWeaveForCausalLM
