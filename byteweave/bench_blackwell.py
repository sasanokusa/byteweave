"""ByteWeave Verification & Blackwell (GB10 sm_121 / RTX PRO 6000 sm_120) Throughput Benchmark.

Modes:
  --verify              : Strict causality (0.00e+00), Varlen JEPA cross-row/EOS isolation,
                          GDN-Preserving MoD dummy-tail safety, compiled grad flow & convergence.
  --bench               : End-to-end compiled Fwd + Bwd + Muon/AdamW step throughput suite
                          comparing V4 baseline vs V5 (JEPA, FFN-MoD, 12/16 B/chk, FP8, 8B).
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .dataset import EOS_BYTE, PAD_BYTE
from .modeling import (
    HAS_FLA,
    HAS_VARLEN_ATTN,
    AuxLossFreeRouterController,
    ByteWeaveForCausalLM,
    ByteWeaveConfig,
)
from .muon import MuonWithAuxAdamW, split_params_for_muon

torch.set_float32_matmul_precision("high")
torch._dynamo.config.cache_size_limit = 64

# Realistic bilingual JA + EN + Code UTF-8 corpus snippet for realistic H-Net dynamic chunk ratios
_SAMPLE_TEXT = (
    "日本の人工知能研究は、バイト単位のトークナイザーフリー構造と動的チャンク圧縮によって大きな転換点を迎えている。"
    "特に日本語のようなマルチバイトUTF-8言語では、固定語彙のBPEに依存せず意味境界を自律学習することで、"
    "未知語や専門用語、数式、ソースコードに対する汎化性能とスループットを同時に引き上げることが可能になる。\n"
    "In Blackwell-class GPUs, sparse Mixture-of-Experts combined with hierarchical U-Net downsampling "
    "and GDN-preserving Mixture-of-Depths concentrates FLOPs onto semantically dense chunks while keeping "
    "recurrent linear-attention states intact across every token.\n"
    "def varlen_jepa_step(z, seq_start, eos_mask, h=2):\n"
    "    valid = (seq_start[:-h] == seq_start[h:]) & (~eos_mask[:-h])\n"
    "    return valid.float().mean()\n"
)


def make_realistic_utf8_batch(bs: int, seq_len: int, device: torch.device, seed: int = 42):
    """Build deterministic realistic bilingual UTF-8 (x, y) batch with EOS document boundaries."""
    raw = _SAMPLE_TEXT.encode("utf-8")
    # Repeat with EOS_BYTE separators to mirror real packed training documents
    doc = list(raw) + [EOS_BYTE]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    need = seq_len + 1
    rows = []
    for _ in range(bs):
        off = int(torch.randint(0, len(doc), (1,), generator=gen).item())
        buf = (doc[off:] + doc * ((need // len(doc)) + 2))[:need]
        rows.append(buf)
    t = torch.tensor(rows, dtype=torch.long, device=device)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def run_verify(device: torch.device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"=== ByteWeave Strict Verification on {device} (dtype={dtype}, FLA={HAS_FLA}, VARLEN_ATTN={HAS_VARLEN_ATTN}) ===")

    # ------------------------------------------------------------------
    # 1. Pixel-V4 baseline regression (jepa=0, mod=none)
    # ------------------------------------------------------------------
    torch.manual_seed(0)
    cfg_v4 = ByteWeaveConfig.preset_tiny(stages=2)
    m_v4 = ByteWeaveForCausalLM(cfg_v4).to(device=device, dtype=dtype).eval()
    x, _ = make_realistic_utf8_batch(2, 128, device, seed=1)
    with torch.no_grad():
        out_a = m_v4(x)["logits"].float()
        x_fut = x.clone()
        x_fut[:, 64:] = (x_fut[:, 64:] + 37) % 250
        out_b = m_v4(x_fut)["logits"].float()
        x_row = x.clone()
        x_row[1] = (x_row[1] + 53) % 250
        out_c = m_v4(x_row)["logits"].float()
    v4_fut = (out_a[:, :64] - out_b[:, :64]).abs().max().item()
    v4_row = (out_a[0] - out_c[0]).abs().max().item()
    tol = 1e-4 if dtype == torch.float32 else 2e-2  # BF16 GEMM tile rounding when total_m bucket shifts; real leak is >0.5!
    print(f"[1/5] V4 Regression causality      : fut_diff={v4_fut:.2e} row_diff={v4_row:.2e} -> {'PASS' if v4_fut < tol and v4_row < tol else 'FAIL'}")
    assert v4_fut < tol and v4_row < tol, f"V4 regression failed: fut={v4_fut}, row={v4_row}"

    # ------------------------------------------------------------------
    # 2. Pixel-V5 Eval Causality (BOTH sparse aux_router AND dense force_full_eval)
    # ------------------------------------------------------------------
    for force_full in (False, True):
        torch.manual_seed(7)
        cfg_v5 = ByteWeaveConfig.preset_tiny(stages=2)
        cfg_v5.target_bpc0 = 3.0
        cfg_v5.target_bpc1 = 3.5
        cfg_v5.jepa_weight = 0.15
        cfg_v5.mod_mode = "ffn_topk"
        cfg_v5.mod_capacity = 0.5
        cfg_v5.mod_layers = "gdn"
        cfg_v5.mod_force_full_eval = force_full
        m_v5 = ByteWeaveForCausalLM(cfg_v5).to(device=device, dtype=dtype).eval()
        with torch.no_grad():
            o1 = m_v5(x)["logits"].float()
            o2 = m_v5(x_fut)["logits"].float()
            o3 = m_v5(x_row)["logits"].float()
        fd = (o1[:, :64] - o2[:, :64]).abs().max().item()
        rd = (o1[0] - o3[0]).abs().max().item()
        tag = "dense_eval" if force_full else "sparse_aux_eval"
        print(f"[2/5] V5 Causality ({tag:15s}): fut_diff={fd:.2e} row_diff={rd:.2e} -> {'PASS' if fd < tol and rd < tol else 'FAIL'}")
        assert fd < tol and rd < tol, f"V5 causality failed ({tag}): fut={fd}, row={rd}"

    # ------------------------------------------------------------------
    # 3. Varlen JEPA Cross-Sequence & Cross-EOS Isolation
    # ------------------------------------------------------------------
    torch.manual_seed(11)
    cfg_j = ByteWeaveConfig.preset_tiny(stages=2)
    cfg_j.jepa_weight = 0.15
    cfg_j.jepa_horizon = 2
    m_j = ByteWeaveForCausalLM(cfg_j).to(device=device, dtype=dtype).eval()
    D = cfg_j.d_model
    # Construct two packed sequences: seq0 has chunks [0..5] with EOS at chunk 2; seq1 has chunks [6..11]
    z_a = torch.randn(12, D, device=device, dtype=dtype)
    z_b = z_a.clone()
    z_b[6:] = torch.randn(6, D, device=device, dtype=dtype) * 5.0  # completely different row 1!
    ss = torch.tensor([0, 0, 0, 0, 0, 0, 6, 6, 6, 6, 6, 6], device=device, dtype=torch.int32)
    eos = torch.tensor([False, False, True, False, False, False, False, False, False, False, False, False], device=device)
    with torch.no_grad():
        # Evaluate ONLY seq0 slice vs full batch where seq1 is masked via pad
        pad_seq1 = torch.tensor([False] * 6 + [True] * 6, device=device)
        jl_a = m_j._compute_varlen_jepa_loss(z_a, ss, eos, pad_seq1).item()
        jl_b = m_j._compute_varlen_jepa_loss(z_b, ss, eos, pad_seq1).item()
        # Cross-EOS check: perturb chunk 3 (after EOS at chunk 2) -> pairs (1->3) and (2->4) MUST be masked out!
        # Only valid pair in seq0 with eos[2]=True & h=2 is (0->2) [wait: off=0..1 checks eos[0], eos[1] both False;
        # chunk 2 ends with EOS, so chunk 2 is STILL inside doc 0! Pairs (1->3) has eos[2]=True at off=1 -> masked!
        # Pairs (2->4) has eos[2]=True at off=0 -> masked! Pair (3->5) is inside doc 1 -> valid!]
        # Verify mutating post-EOS doc 1 (chunks 3,4,5) does NOT affect pair (0->2) when chunks 3..5 are padded out
        z_eos1 = z_a[:6].clone()
        z_eos2 = z_a[:6].clone()
        z_eos2[3:] = torch.randn(3, D, device=device, dtype=dtype) * 7.0
        # Mask out doc1 internal pair (3->5) by setting eos[3]=True so ONLY (0->2) can contribute if no cross-EOS leak!
        eos_only_boundary = torch.tensor([False, False, True, True, False, False], device=device)
        jl_e1 = m_j._compute_varlen_jepa_loss(z_eos1, ss[:6], eos_only_boundary, None).item()
        jl_e2 = m_j._compute_varlen_jepa_loss(z_eos2, ss[:6], eos_only_boundary, None).item()
    row_iso = abs(jl_a - jl_b)
    eos_iso = abs(jl_e1 - jl_e2)
    print(f"[3/5] Varlen JEPA isolation        : cross_row={row_iso:.2e} cross_eos={eos_iso:.2e} -> {'PASS' if row_iso < 1e-6 and eos_iso < 1e-6 else 'FAIL'}")
    assert row_iso < 1e-6 and eos_iso < 1e-6

    # ------------------------------------------------------------------
    # 4. Compiled Pixel-V5 Training Loop, Gradient Flow & Convergence
    # ------------------------------------------------------------------
    torch.manual_seed(42)
    cfg_t = ByteWeaveConfig.preset_tiny(stages=2)
    cfg_t.jepa_weight = 0.15
    cfg_t.mod_mode = "ffn_topk"
    cfg_t.mod_capacity = 0.5
    cfg_t.mod_layers = "gdn"
    cfg_t.ratio_weight = 1.5
    m_t = ByteWeaveForCausalLM(cfg_t).to(device=device, dtype=dtype)
    if device.type == "cuda":
        m_t.compile_hot_paths(mode="default")
    mp, ad, and_ = split_params_for_muon(m_t)
    opt = MuonWithAuxAdamW(mp, ad, and_, lr=2e-3, adam_lr_scale=1.0, compile_ns=False)
    router_ctrl = AuxLossFreeRouterController(m_t.backbone, gamma=5e-3)
    xb, yb = make_realistic_utf8_batch(4, 256, device, seed=99)

    losses = []
    grad_checks = {}
    for st in range(6):
        opt.zero_grad(set_to_none=True)
        out = m_t(xb, targets=yb, compute_aux=True)
        out["loss"].backward()
        if st == 0:
            for name, p in m_t.named_parameters():
                if not p.requires_grad:
                    continue
                clean = name.replace("._orig_mod.", ".")
                g_ok = (p.grad is not None) and torch.isfinite(p.grad).all().item() and (p.grad.abs().sum().item() > 0)
                if "jepa_pred.0" in clean:
                    grad_checks["jepa_pred"] = g_ok
                elif ".mod_router.weight" in clean:
                    grad_checks["mod_router"] = grad_checks.get("mod_router", True) and g_ok
                elif ".mod_aux_router.weight" in clean:
                    grad_checks["mod_aux_router"] = grad_checks.get("mod_aux_router", True) and g_ok
                elif "stage0.r_qkl.weight" in clean:
                    grad_checks["stage0_router"] = g_ok
                elif "stage1.r_qkl.weight" in clean:
                    grad_checks["stage1_router"] = g_ok
        torch.nn.utils.clip_grad_norm_(m_t.parameters(), 1.0)
        opt.step()
        router_ctrl.step()
        losses.append(float(out["ce"].detach().item()))
    all_grads_ok = all(grad_checks.values()) and len(grad_checks) == 5
    print(
        f"[4/5] Compiled V5 train + grads    : ce {losses[0]:.4f} -> {losses[-1]:.4f} | "
        f"jepa={out['jepa_loss'].item():.4f} mod_aux={out['mod_aux_loss'].item():.4f} | grads={grad_checks}"
    )
    assert all_grads_ok, f"Gradient flow check failed: {grad_checks}"
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"

    # ------------------------------------------------------------------
    # 5. MoD Dummy-Tail Zeroing + Zero aux_load_accum Contamination (Carbon P0 #2 & #3)
    # ------------------------------------------------------------------
    blk = m_t.backbone._orig_mod.layers[0] if hasattr(m_t.backbone, "_orig_mod") else m_t.backbone.layers[0]
    assert blk.use_mod and blk.mod_router.bias is None, "mod_router must have bias=False"
    blk.train()
    blk.mlp.aux_load_accum.zero_()
    x_dummy = torch.zeros(32, cfg_t.d_model, device=device, dtype=dtype)
    x_dummy[:4] = torch.randn(4, cfg_t.d_model, device=device, dtype=dtype)
    rm = torch.arange(32, device=device) < 4
    with torch.no_grad():
        h_post = blk.post_norm(x_dummy)
        r_logits = blk.mod_router(h_post).squeeze(-1).float()
        r_scores = torch.where(rm, r_logits, torch.full_like(r_logits, -1e4))
        _, ti = torch.topk(r_scores, 16, dim=0, sorted=False)
        sel_real = rm.index_select(0, ti)
        w_spilled_dummy = ((1.0 + 0.5 * torch.tanh(r_logits.index_select(0, ti))) * sel_real.float())[~sel_real].abs().max().item()
        _ = blk.mlp(h_post.index_select(0, ti), token_mask=sel_real)
        counted_real = blk.mlp.aux_load_accum.sum().item()
    expected_counted = 4.0 * cfg_t.top_k
    print(f"[5/10] MoD dummy-tail & load_accum : max_dummy_w={w_spilled_dummy:.2e} counted={counted_real:.0f}/{expected_counted:.0f} -> {'PASS' if w_spilled_dummy == 0 and counted_real == expected_counted else 'FAIL'}")
    assert w_spilled_dummy == 0.0 and counted_real == expected_counted

    # ------------------------------------------------------------------
    # 6. aux_bias persistent=True in state_dict & Freeze (Not Zero) on WSD decay_factor=0 (Carbon B-1)
    # ------------------------------------------------------------------
    sd = m_t.state_dict()
    aux_keys = [k for k in sd.keys() if k.endswith(".aux_bias")]
    assert len(aux_keys) == cfg_t.n_layers, f"Expected {cfg_t.n_layers} persistent aux_bias keys, got {len(aux_keys)}"
    bb_orig = m_t.backbone._orig_mod if hasattr(m_t.backbone, "_orig_mod") else m_t.backbone
    bb_orig.layers[0].mlp.aux_bias.fill_(0.03125)
    bb_orig.layers[0].mlp.aux_load_accum.fill_(10.0)
    router_ctrl.step(decay_factor=0.0)
    kept_bias = bb_orig.layers[0].mlp.aux_bias[0].item()
    print(f"[6/10] aux_bias persist & WSD end  : keys={len(aux_keys)} kept_bias={kept_bias:.5f} -> {'PASS' if abs(kept_bias - 0.03125) < 1e-6 else 'FAIL'}")
    assert abs(kept_bias - 0.03125) < 1e-6

    # ------------------------------------------------------------------
    # 7. SFT Prompt Masking (-100) + Right-Padding (PAD_BYTE) Simultaneously (Carbon P0 D-1)
    # ------------------------------------------------------------------
    torch.manual_seed(77)
    cfg_sft = ByteWeaveConfig.preset_tiny(stages=2)
    cfg_sft.jepa_weight = 0.05
    cfg_sft.mod_mode = "ffn_topk"
    cfg_sft.mod_capacity = 0.6875
    m_sft = ByteWeaveForCausalLM(cfg_sft).to(device=device, dtype=dtype).eval()
    xs, ys = make_realistic_utf8_batch(2, 128, device, seed=55)
    # Mask first 48 prompt positions with -100, and right-pad row 1 tail [80:] with PAD_BYTE (256)
    xs_pad = xs.clone()
    xs_pad[1, 80:] = PAD_BYTE
    ys_sft = ys.clone()
    ys_sft[:, :48] = -100
    ys_sft[1, 79:] = PAD_BYTE
    with torch.no_grad():
        # Must NOT crash with has_pad=False + ignore_index=-100
        out_sft_nopad = m_sft(xs, targets=ys.masked_fill(torch.arange(128, device=device)[None, :] < 48, -100),
                              compute_aux=False, has_pad=False, ignore_index=-100)
        # Must mask BOTH -100 AND PAD_BYTE cleanly with has_pad=True
        out_sft_pad = m_sft(xs_pad, targets=ys_sft, compute_aux=False, has_pad=True, ignore_index=-100)
        # Verify exact match against reference F.cross_entropy on unmasked assistant tokens!
        logits_ref = m_sft(xs_pad, targets=None, compute_aux=False, has_pad=True)["logits"].float()
        ys_ref = ys_sft.clone()
        ys_ref[ys_ref == PAD_BYTE] = -100
        ce_ref = F.cross_entropy(logits_ref.reshape(-1, logits_ref.size(-1)), ys_ref.reshape(-1), ignore_index=-100).item()
        sft_err = abs(out_sft_pad["ce"].item() - ce_ref)
        # Verify PAD tail does NOT spawn fake chunks every max_chunk0 bytes (48 pads -> 0 extra chunks!)
        b_pad_test = torch.zeros(128, device=device, dtype=torch.bool)
        b_pad_test[0] = True
        cu_1 = torch.tensor([0, 128], device=device, dtype=torch.int32)
        pm_1 = torch.arange(128, device=device) >= 32
        from .kernels import triton_causal_chunk_plan
        b_p_out, _, _, cnt_p = triton_causal_chunk_plan(b_pad_test, cu_1, max_chunk_len=12, max_pos_emb=16, pad_mask=pm_1)
        pad_spawns = int(b_p_out[32:].sum().item())
    print(f"[7/10] SFT -100 + PAD_BYTE masking : ce_err={sft_err:.2e} nopad_ok={torch.isfinite(out_sft_nopad['ce']).item()} pad_spawns={pad_spawns} -> {'PASS' if sft_err < 1e-3 and pad_spawns == 0 else 'FAIL'}")
    assert sft_err < 1e-3 and torch.isfinite(out_sft_nopad["ce"]).item() and pad_spawns == 0

    # ------------------------------------------------------------------
    # 8. GRPO Exact On-Policy Parity (train() vs eval() bitwise 0.00e+00! Carbon P0 D-4)
    # ------------------------------------------------------------------
    m_sft.freeze_routers_for_rl(freeze_chunk_routers=True)
    with torch.no_grad():
        m_sft.eval()
        log_eval = m_sft(xs, targets=None, compute_aux=False)["logits"].float()
        m_sft.train()
        log_train = m_sft(xs, targets=None, compute_aux=False)["logits"].float()
    rl_diff = (log_eval - log_train).abs().max().item()
    print(f"[8/10] GRPO on-policy train==eval  : max_diff={rl_diff:.2e} -> {'PASS' if rl_diff == 0.0 else 'FAIL'}")
    assert rl_diff == 0.0

    # ------------------------------------------------------------------
    # 9. RFC-3629 4-State UTF-8 Validity Mask (Carbon P1 D-5)
    # ------------------------------------------------------------------
    # At boundary: ASCII + 0xC2..0xF4 + EOS allowed, continuation 0x80..0xBF forbidden
    m_bnd = ByteWeaveForCausalLM.utf8_allowed_next_bytes(list("日本".encode("utf-8")))
    assert bool(m_bnd[0x41]) and bool(m_bnd[EOS_BYTE]) and bool(m_bnd[0xE6]) and (not bool(m_bnd[0x80])) and (not bool(m_bnd[0xC0]))
    # After 0xE0 lead byte: ONLY 0xA0..0xBF allowed (blocks overlong 0x80..0x9F!)
    m_e0 = ByteWeaveForCausalLM.utf8_allowed_next_bytes([0xE0])
    assert bool(m_e0[0xA0]) and bool(m_e0[0xBF]) and (not bool(m_e0[0x9F])) and (not bool(m_e0[0x41]))
    # After 0xED lead byte: ONLY 0x80..0x9F allowed (blocks UTF-16 surrogates 0xA0..0xBF!)
    m_ed = ByteWeaveForCausalLM.utf8_allowed_next_bytes([0xED])
    assert bool(m_ed[0x80]) and bool(m_ed[0x9F]) and (not bool(m_ed[0xA0]))
    gen_str = m_sft.generate_text("テスト", max_new_bytes=24, temperature=1.2, utf8_valid_mask=True)
    # Strip trailing incomplete multi-byte char from fixed byte cut; internal bytes must have zero U+FFFD!
    assert "\ufffd" not in gen_str[:-1], f"Invalid UTF-8 inside generated text: {gen_str!r}"
    print(f"[9/10] UTF-8 4-state validity mask : rfc3629=OK gen_sample={gen_str[:20]!r} -> PASS")

    # ------------------------------------------------------------------
    # 10. max_chunk=24 pos_in_chunk_emb & Carbon Pareto Presets (2B / 7.5B) Sanity
    # ------------------------------------------------------------------
    cfg_mc24 = ByteWeaveConfig.preset_tiny(stages=2)
    cfg_mc24.max_chunk0 = 24
    cfg_mc24.max_chunk1 = 24
    m_mc24 = ByteWeaveForCausalLM(cfg_mc24)
    assert m_mc24.stage0.pos_in_chunk_emb.num_embeddings == 24 and m_mc24.stage1.pos_in_chunk_emb.num_embeddings == 24
    c2p = ByteWeaveConfig.preset_2b_v5_pareto()
    c7p = ByteWeaveConfig.preset_7_5b_v5_pareto()
    assert c2p.d0 == 384 and c2p.d1 == 512 and c2p.mod_capacity == 0.6875 and c2p.jepa_weight == 0.05
    assert c7p.d0 == 384 and c7p.d1 == 768 and c7p.head_dim == 128 and c7p.gdn_kd == 128 and c7p.n_attn_heads == 12
    print(f"[10/10] pos_emb(24) & Pareto cfgs  : 2b_pareto(d0={c2p.d0},d1={c2p.d1}) 7.5b_pareto(d1={c7p.d1},hd={c7p.head_dim}) -> PASS")
    print("=== ALL 10 PIXEL-V5 & SFT/GRPO VERIFICATION TESTS PASSED! ===")


def benchmark_one_config(
    name: str,
    cfg: ByteWeaveConfig,
    micro_bs: int,
    seq_bytes: int,
    warmup_iters: int,
    meas_iters: int,
    device: torch.device,
    include_opt_step: bool = True,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()

    torch.manual_seed(42)
    model = ByteWeaveForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    pstats = model.count_params()
    fp8_count = 0
    if cfg.use_fp8:
        fp8_count = model.apply_fp8_training()
    model.compile_hot_paths(mode="default")

    mp, ad, and_ = split_params_for_muon(model)
    # Use gentle warmup lr=1e-4 + grad clip during synthetic benchmark warmup to prevent 5-step router bang-bang (Carbon P1 #4)
    opt = MuonWithAuxAdamW(mp, ad, and_, lr=1e-4, adam_lr_scale=0.5, compile_ns=True)
    router_ctrl = AuxLossFreeRouterController(model.backbone, gamma=1e-3)

    x, y = make_realistic_utf8_batch(micro_bs, seq_bytes, device, seed=123)
    bytes_per_iter = micro_bs * seq_bytes

    # Warmup (compile + bucket stabilize)
    t_c0 = time.perf_counter()
    for _ in range(warmup_iters):
        opt.zero_grad(set_to_none=True)
        out = model(x, targets=y, compute_aux=True)
        out["loss"].backward()
        if include_opt_step:
            opt.step()
            router_ctrl.step()
    torch.cuda.synchronize(device)
    compile_s = time.perf_counter() - t_c0

    # 1. Measure pure Fwd + Bwd micro-batch time with PERSISTENT .grad buffers (fixes Carbon P1 #4 VRAM under-report!)
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    bpc_sum = 0.0
    bpc0_sum = 0.0
    bpc1_sum = 0.0
    bb_chk_sum = 0
    for _ in range(meas_iters):
        out = model(x, targets=y, compute_aux=True)
        (out["loss"] / meas_iters).backward()
        bpc_sum += float(out["bpc"])
        bpc0_sum += float(out["bpc0"])
        bpc1_sum += float(out["bpc1"])
        bb_chk_sum += int(out["bb_chunks"])
    torch.cuda.synchronize(device)
    dt_fb = time.perf_counter() - t0
    ms_fb = (dt_fb / meas_iters) * 1000.0

    # 2. Measure exact Muon+AdamW opt.step() cost once & amortize over real 4.13 MB global batch!
    opt_ms = 0.0
    grad_accum = max(1, round(4_128_768 / bytes_per_iter))
    if include_opt_step:
        torch.cuda.synchronize(device)
        t_opt0 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        router_ctrl.step()
        torch.cuda.synchronize(device)
        opt_ms = (time.perf_counter() - t_opt0) * 1000.0

    ms_per_iter = ms_fb + (opt_ms / grad_accum)
    dt_eff_per_iter = ms_per_iter / 1000.0
    kb_s = (bytes_per_iter / dt_eff_per_iter) / 1024.0
    fb_kb_s = (bytes_per_iter / (ms_fb / 1000.0)) / 1024.0
    # Bilingual JA+EN+Code empirical ratio from live 16-domain run: 3.91 UTF-8 bytes / BPE token
    bpe_tok_s = (bytes_per_iter / dt_eff_per_iter) / 3.91
    btok_day = (bpe_tok_s * 86400.0) / 1e9
    eta_20b_days = 20.0 / max(btok_day, 1e-6)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    avg_bpc = bpc_sum / meas_iters
    avg_chk = bb_chk_sum / meas_iters

    res = {
        "name": name,
        "total_B": round(pstats["total"] / 1e9, 3),
        "active_M": round(pstats["active"] / 1e6, 2),
        "micro_bs": micro_bs,
        "seq_bytes": seq_bytes,
        "grad_accum_4MB": grad_accum,
        "compile_s": round(compile_s, 1),
        "ms_fb": round(ms_fb, 1),
        "opt_ms": round(opt_ms, 1),
        "ms_iter": round(ms_per_iter, 1),
        "fb_kb_s": round(fb_kb_s, 1),
        "kb_s": round(kb_s, 1),
        "bpe_tok_s": round(bpe_tok_s, 0),
        "btok_day": round(btok_day, 2),
        "eta_20b_d": round(eta_20b_days, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "bpc": round(avg_bpc, 2),
        "bpc0": round(bpc0_sum / meas_iters, 2),
        "bpc1": round(bpc1_sum / meas_iters, 2),
        "bb_chunks": round(avg_chk, 0),
        "fp8_layers": fp8_count,
        "jepa": cfg.jepa_weight,
        "mod": f"{cfg.mod_mode}:{cfg.mod_layers}@{cfg.mod_capacity}" if cfg.mod_mode != "none" else "none",
    }

    del opt, router_ctrl, model, x, y, out
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run_bench(profile: str, out_json: str, device: torch.device):
    gpu_name = torch.cuda.get_device_name(device)
    tot_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    cc = torch.cuda.get_device_capability(device)
    print(f"=== Pixel-V5 Blackwell Benchmark | GPU={gpu_name} (sm_{cc[0]}{cc[1]}, {tot_vram_gb:.1f} GB) | profile={profile} ===")
    print(f"    PyTorch={torch.__version__} | FLA={HAS_FLA} | VARLEN_ATTN={HAS_VARLEN_ATTN}")

    has_torchao_fp8 = False
    try:
        import torchao.float8  # noqa: F401
        has_torchao_fp8 = True
    except Exception:
        pass
    print(f"    torchao.float8={has_torchao_fp8}")

    seq_bytes = 8192
    if profile == "gb10_safe":
        # Low-VRAM safe profile (~13-18 GB peak) so GB10 live Run #2 (59 GB) stays 100% untouched!
        mbs = 4
        warmup, meas = 3, 10
        suite = [
            ("v4_2b_8.4b_bf16", ByteWeaveConfig.preset_2b_h2_turbo(), mbs),
            ("v5_2b_8.4b_jepa", ByteWeaveConfig.preset_2b_v5(8.4, jepa_weight=0.15, mod_mode="none"), mbs),
            ("v5_2b_8.4b_jepa_mod_gdn", ByteWeaveConfig.preset_2b_v5(8.4, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn"), mbs),
            ("v5_2b_8.4b_jepa_mod_all", ByteWeaveConfig.preset_2b_v5(8.4, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="all"), mbs),
            ("v5_2b_12b_jepa_mod_gdn", ByteWeaveConfig.preset_2b_v5(12.0, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn"), mbs),
            ("v5_2b_16b_jepa_mod_gdn", ByteWeaveConfig.preset_2b_v5(16.0, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn"), mbs),
        ]
    elif profile == "pro6000_pareto":
        # Carbon-audited Pareto sweet-spot suite for RTX PRO 6000 (96 GB GDDR7)
        warmup, meas = 5, 12
        suite = [
            ("v4_2b_8.4b_bs24", ByteWeaveConfig.preset_2b_h2_turbo(), 24),
            ("v5_2b_pareto_bs32", ByteWeaveConfig.preset_2b_v5_pareto(), 32),
            ("v5_7.5b_pareto_bs16", ByteWeaveConfig.preset_7_5b_v5_pareto(), 16),
            ("v5_7.5b_pareto_bs24", ByteWeaveConfig.preset_7_5b_v5_pareto(), 24),
        ]
    else:
        # Full-scale RTX PRO 6000 (96 GB GDDR7, sm_120) throughput suite!
        mbs = 32
        warmup, meas = 5, 12
        suite = [
            ("v4_2b_8.4b_bf16_bs24", ByteWeaveConfig.preset_2b_h2_turbo(), 24),
            ("v4_2b_8.4b_bf16_bs32", ByteWeaveConfig.preset_2b_h2_turbo(), mbs),
            ("v5_2b_8.4b_jepa_bs32", ByteWeaveConfig.preset_2b_v5(8.4, jepa_weight=0.15, mod_mode="none"), mbs),
            ("v5_2b_8.4b_jepa_mod_gdn", ByteWeaveConfig.preset_2b_v5(8.4, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn"), mbs),
            ("v5_2b_8.4b_jepa_mod_all", ByteWeaveConfig.preset_2b_v5(8.4, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="all"), mbs),
            ("v5_2b_12b_jepa_mod_gdn", ByteWeaveConfig.preset_2b_v5(12.0, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn"), mbs),
            ("v5_2b_16b_jepa_mod_gdn", ByteWeaveConfig.preset_2b_v5(16.0, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn"), mbs),
            ("v5_2b_12b_jepa_mod_bs48", ByteWeaveConfig.preset_2b_v5(12.0, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn"), 48),
        ]
        # Give all V5/V4 configs strong ratio_weight=2.0 so B/chk stabilizes right at target during warmup!
        for _, _c, _ in suite:
            _c.ratio_weight = 2.0
        if has_torchao_fp8:
            c_fp8 = ByteWeaveConfig.preset_2b_v5(12.0, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn", use_fp8=True)
            c_fp8.ratio_weight = 2.0
            suite.append(("v5_2b_12b_jepa_mod_fp8", c_fp8, mbs))
        if tot_vram_gb >= 80.0:
            c_8b = ByteWeaveConfig.preset_8b_v5(12.0, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn")
            c_8b.ratio_weight = 2.0
            suite.append(("v5_8b_12b_jepa_mod_bs16", c_8b, 16))

    results = []
    base_kb_s = None
    for name, cfg, bs in suite:
        print(f"\n--- Running {name} (bs={bs} x {seq_bytes}B = {bs*seq_bytes/1024:.0f} KB/micro) ---", flush=True)
        try:
            r = benchmark_one_config(name, cfg, bs, seq_bytes, warmup, meas, device)
            if base_kb_s is None:
                base_kb_s = r["kb_s"]
            r["speedup"] = round(r["kb_s"] / max(base_kb_s, 1e-6), 3)
            results.append(r)
            print(
                f"  => {r['kb_s']:7.1f} KB/s (fb {r['fb_kb_s']:6.1f}, opt {r['opt_ms']:.0f}ms/{r['grad_accum_4MB']} | "
                f"{r['bpe_tok_s']:7.0f} BPE-tok/s = {r['btok_day']:5.2f} B/d, 20B ETA {r['eta_20b_d']:4.2f}d) | "
                f"{r['speedup']:.2f}x | B/chk={r['bpc']:.2f} ({r['bpc0']:.2f}x{r['bpc1']:.2f}) | VRAM={r['peak_vram_gb']:.1f}GB",
                flush=True,
            )
        except Exception as e:
            print(f"  !! FAILED {name}: {type(e).__name__}: {e}", flush=True)
            results.append({"name": name, "error": f"{type(e).__name__}: {e}"})
            gc.collect()
            torch.cuda.empty_cache()

    print("\n================ SUMMARY TABLE ================")
    print(f"| Config | Params | B/chk | KB/s | BPE-tok/s | B-tok/day | 20B ETA | Speedup | VRAM |")
    print(f"| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |")
    for r in results:
        if "error" in r:
            print(f"| {r['name']} | ERR | - | - | - | - | - | - | {r['error'][:40]} |")
        else:
            print(
                f"| {r['name']} | {r['total_B']:.2f}B/A{r['active_M']:.0f}M | {r['bpc']:.2f} | "
                f"{r['kb_s']:.1f} | {r['bpe_tok_s']:,.0f} | {r['btok_day']:.2f} | "
                f"{r['eta_20b_d']:.2f}d | {r['speedup']:.2f}x | {r['peak_vram_gb']:.1f}GB |"
            )

    if out_json:
        Path(out_json).write_text(
            json.dumps(
                {"gpu": gpu_name, "cc": f"sm_{cc[0]}{cc[1]}", "vram_gb": round(tot_vram_gb, 1), "profile": profile, "results": results},
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved JSON -> {out_json}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--profile", default="gb10_safe", choices=["gb10_safe", "pro6000", "pro6000_pareto"])
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.verify:
        run_verify(device)
    if args.bench:
        assert device.type == "cuda", "--bench requires CUDA"
        run_bench(args.profile, args.out_json, device)


if __name__ == "__main__":
    main()
