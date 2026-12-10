"""ByteWeave Verification & Blackwell (GB10 sm_121 / RTX PRO 6000 sm_120) Throughput Benchmark.

Modes:
  --verify              : 12-point strict causality (`fut_diff == 0`), V6 sub-document isolation (`doc_leak == 0`),
                          Varlen JEPA cross-row/EOS isolation, `total_m`-calibrated GDN-MoD safety,
                          SFT `-100` + `PAD_BYTE` masking, GRPO train==eval parity, 8-state UTF-8 GPU DFA,
                          and 3-tier Multi-Rate Incremental Cache + Self-Speculative Decoding parity.
  --bench               : End-to-end compiled Fwd + Bwd + Split-GateUp SYRK-NS4 Muon/AdamW step throughput suite
                          comparing V4 baseline vs V5 Pareto vs V6 Pareto (2B & 7.5B).
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .dataset import EOS_BYTE, PAD_BYTE
from .modeling import (
    HAS_FLA,
    HAS_VARLEN_ATTN,
    AuxLossFreeRouterController,
    ByteWeaveConfig,
    ByteWeaveForCausalLM,
    get_utf8_dfa_tables,
)
from .muon import (
    MuonWithAuxAdamW,
    compute_grad_norm_and_scale,
    split_params_for_muon,
)

torch.set_float32_matmul_precision("high")
torch._dynamo.config.cache_size_limit = 64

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
    print(f"=== ByteWeave 12-Point Strict Verification on {device} (dtype={dtype}, FLA={HAS_FLA}, VARLEN_ATTN={HAS_VARLEN_ATTN}) ===")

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
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    print(f"[1/12] V4 Regression causality      : fut_diff={v4_fut:.2e} row_diff={v4_row:.2e} -> {'PASS' if v4_fut < tol and v4_row < tol else 'FAIL'}")
    assert v4_fut < tol and v4_row < tol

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
        print(f"[2/12] V5 Causality ({tag:15s}): fut_diff={fd:.2e} row_diff={rd:.2e} -> {'PASS' if fd < tol and rd < tol else 'FAIL'}")
        assert fd < tol and rd < tol

    # ------------------------------------------------------------------
    # 3. Varlen JEPA Cross-Sequence & Cross-EOS Isolation
    # ------------------------------------------------------------------
    torch.manual_seed(11)
    cfg_j = ByteWeaveConfig.preset_tiny(stages=2)
    cfg_j.jepa_weight = 0.15
    cfg_j.jepa_horizon = 2
    m_j = ByteWeaveForCausalLM(cfg_j).to(device=device, dtype=dtype).eval()
    D = cfg_j.d_model
    z_a = torch.randn(12, D, device=device, dtype=dtype)
    z_b = z_a.clone()
    z_b[6:] = torch.randn(6, D, device=device, dtype=dtype) * 5.0
    ss = torch.tensor([0, 0, 0, 0, 0, 0, 6, 6, 6, 6, 6, 6], device=device, dtype=torch.int32)
    eos = torch.tensor([False, False, True, False, False, False, False, False, False, False, False, False], device=device)
    with torch.no_grad():
        pad_seq1 = torch.tensor([False] * 6 + [True] * 6, device=device)
        jl_a = m_j._compute_varlen_jepa_loss(z_a, ss, eos, pad_seq1).item()
        jl_b = m_j._compute_varlen_jepa_loss(z_b, ss, eos, pad_seq1).item()
        z_eos1 = z_a[:6].clone()
        z_eos2 = z_a[:6].clone()
        z_eos2[3:] = torch.randn(3, D, device=device, dtype=dtype) * 7.0
        eos_only_boundary = torch.tensor([False, False, True, True, False, False], device=device)
        jl_e1 = m_j._compute_varlen_jepa_loss(z_eos1, ss[:6], eos_only_boundary, None).item()
        jl_e2 = m_j._compute_varlen_jepa_loss(z_eos2, ss[:6], eos_only_boundary, None).item()
    row_iso = abs(jl_a - jl_b)
    eos_iso = abs(jl_e1 - jl_e2)
    print(f"[3/12] Varlen JEPA isolation        : cross_row={row_iso:.2e} cross_eos={eos_iso:.2e} -> {'PASS' if row_iso < 1e-6 and eos_iso < 1e-6 else 'FAIL'}")
    assert row_iso < 1e-6 and eos_iso < 1e-6

    # ------------------------------------------------------------------
    # 4. Compiled Training Loop, Split-SYRK-NS4 Muon, Gradient Flow & Convergence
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
        _, cscale = compute_grad_norm_and_scale(m_t.parameters(), 1.0)
        opt.step(grad_scale=cscale)
        router_ctrl.step()
        losses.append(float(out["ce"].detach().item()))
    all_grads_ok = all(grad_checks.values()) and len(grad_checks) == 5
    print(
        f"[4/12] Compiled V5 train + grads    : ce {losses[0]:.4f} -> {losses[-1]:.4f} | "
        f"jepa={out['jepa_loss'].item():.4f} mod_aux={out['mod_aux_loss'].item():.4f} | grads={grad_checks}"
    )
    assert all_grads_ok and losses[-1] < losses[0]

    # ------------------------------------------------------------------
    # 5. MoD `total_m`-Calibrated Selection + Zero Padding Inflation + Zero Load Contamination
    # ------------------------------------------------------------------
    blk = m_t.backbone._orig_mod.layers[0] if hasattr(m_t.backbone, "_orig_mod") else m_t.backbone.layers[0]
    assert blk.use_mod and blk.mod_router.bias is None
    blk.train()
    blk.mlp.aux_load_accum.zero_()
    x_dummy = torch.zeros(32, cfg_t.d_model, device=device, dtype=dtype)
    x_dummy[:8] = torch.randn(8, cfg_t.d_model, device=device, dtype=dtype)
    rm = torch.arange(32, device=device) < 8
    cu_d = torch.tensor([0, 8, 32], device=device, dtype=torch.int32)
    ss_d = torch.tensor([0] * 8 + [8] * 24, device=device, dtype=torch.int32)
    cos_d, sin_d = (m_t.backbone._orig_mod if hasattr(m_t.backbone, "_orig_mod") else m_t.backbone).rope_cache.lookup(
        torch.arange(32, device=device, dtype=torch.int32), dtype
    )
    with torch.no_grad():
        _, _ = blk(x_dummy, cu_d, cu_d.long(), ss_d, None, 24, cos_d, sin_d, real_mask=rm)
        counted_real = blk.mlp.aux_load_accum.sum().item()
    # With 8 real tokens and mod_capacity=0.5, k_real_t MUST be exactly 4 (NOT 8!), so 4 * top_k = 8 expert assignments!
    expected_counted = round(8 * cfg_t.mod_capacity) * cfg_t.top_k
    print(f"[5/12] MoD exact total_m calibration: counted={counted_real:.0f}/{expected_counted:.0f} (zero pad inflation!) -> {'PASS' if counted_real == expected_counted else 'FAIL'}")
    assert counted_real == expected_counted

    # ------------------------------------------------------------------
    # 6. aux_bias persistent=True in state_dict & Freeze on WSD decay_factor=0
    # ------------------------------------------------------------------
    sd = m_t.state_dict()
    aux_keys = [k for k in sd.keys() if k.endswith(".aux_bias")]
    assert len(aux_keys) == cfg_t.n_layers
    bb_orig = m_t.backbone._orig_mod if hasattr(m_t.backbone, "_orig_mod") else m_t.backbone
    bb_orig.layers[0].mlp.aux_bias.fill_(0.03125)
    bb_orig.layers[0].mlp.aux_load_accum.fill_(10.0)
    router_ctrl.step(decay_factor=0.0)
    kept_bias = bb_orig.layers[0].mlp.aux_bias[0].item()
    print(f"[6/12] aux_bias persist & WSD end   : keys={len(aux_keys)} kept_bias={kept_bias:.5f} -> {'PASS' if abs(kept_bias - 0.03125) < 1e-6 else 'FAIL'}")
    assert abs(kept_bias - 0.03125) < 1e-6

    # ------------------------------------------------------------------
    # 7. SFT Prompt Masking (-100) + Right-Padding (PAD_BYTE) Simultaneously
    # ------------------------------------------------------------------
    torch.manual_seed(77)
    cfg_sft = ByteWeaveConfig.preset_tiny(stages=2)
    cfg_sft.jepa_weight = 0.05
    cfg_sft.mod_mode = "ffn_topk"
    cfg_sft.mod_capacity = 0.6875
    m_sft = ByteWeaveForCausalLM(cfg_sft).to(device=device, dtype=dtype).eval()
    xs, ys = make_realistic_utf8_batch(2, 128, device, seed=55)
    xs_pad = xs.clone()
    xs_pad[1, 80:] = PAD_BYTE
    ys_sft = ys.clone()
    ys_sft[:, :48] = -100
    ys_sft[1, 79:] = PAD_BYTE
    with torch.no_grad():
        out_sft_nopad = m_sft(
            xs, targets=ys.masked_fill(torch.arange(128, device=device)[None, :] < 48, -100),
            compute_aux=False, has_pad=False, ignore_index=-100,
        )
        out_sft_pad = m_sft(xs_pad, targets=ys_sft, compute_aux=False, has_pad=True, ignore_index=-100)
        logits_ref = m_sft(xs_pad, targets=None, compute_aux=False, has_pad=True)["logits"].float()
        ys_ref = ys_sft.clone()
        ys_ref[ys_ref == PAD_BYTE] = -100
        ce_ref = F.cross_entropy(logits_ref.reshape(-1, logits_ref.size(-1)), ys_ref.reshape(-1), ignore_index=-100).item()
        sft_err = abs(out_sft_pad["ce"].item() - ce_ref)
        b_pad_test = torch.zeros(128, device=device, dtype=torch.bool)
        b_pad_test[0] = True
        cu_1 = torch.tensor([0, 128], device=device, dtype=torch.int32)
        pm_1 = torch.arange(128, device=device) >= 32
        from .kernels import triton_causal_chunk_plan
        b_p_out, _, _, _ = triton_causal_chunk_plan(b_pad_test, cu_1, max_chunk_len=12, max_pos_emb=16, pad_mask=pm_1)
        pad_spawns = int(b_p_out[32:].sum().item())
    print(f"[7/12] SFT -100 + PAD_BYTE masking  : ce_err={sft_err:.2e} nopad_ok={torch.isfinite(out_sft_nopad['ce']).item()} pad_spawns={pad_spawns} -> {'PASS' if sft_err < 2e-3 and pad_spawns == 0 else 'FAIL'}")
    assert sft_err < 2e-3 and torch.isfinite(out_sft_nopad["ce"]).item() and pad_spawns == 0

    # ------------------------------------------------------------------
    # 8. GRPO Exact On-Policy Parity (train() vs eval() bitwise 0.00e+00)
    # ------------------------------------------------------------------
    m_sft.freeze_routers_for_rl(freeze_chunk_routers=True)
    with torch.no_grad():
        m_sft.eval()
        log_eval = m_sft(xs, targets=None, compute_aux=False)["logits"].float()
        m_sft.train()
        log_train = m_sft(xs, targets=None, compute_aux=False)["logits"].float()
    rl_diff = (log_eval - log_train).abs().max().item()
    print(f"[8/12] GRPO on-policy train==eval   : max_diff={rl_diff:.2e} -> {'PASS' if rl_diff == 0.0 else 'FAIL'}")
    assert rl_diff == 0.0

    # ------------------------------------------------------------------
    # 9. RFC-3629 8-State UTF-8 GPU DFA Lookup Table & Valid Generation
    # ------------------------------------------------------------------
    allowed_lut, next_lut = get_utf8_dfa_tables(EOS_BYTE, device)
    m_bnd = ByteWeaveForCausalLM.utf8_allowed_next_bytes(list("日本".encode("utf-8")))
    assert bool(m_bnd[0x41]) and bool(m_bnd[EOS_BYTE]) and bool(m_bnd[0xE6]) and (not bool(m_bnd[0x80]))
    assert torch.equal(allowed_lut[int(next_lut[0, 0xE0].item())].cpu(), ByteWeaveForCausalLM.utf8_allowed_next_bytes([0xE0]))
    assert torch.equal(allowed_lut[int(next_lut[0, 0xED].item())].cpu(), ByteWeaveForCausalLM.utf8_allowed_next_bytes([0xED]))
    gen_str = m_sft.generate_text("テスト", max_new_bytes=24, temperature=1.2, utf8_valid_mask=True, use_cache=True, speculative_k=6)
    assert "\ufffd" not in gen_str[:-1], f"Invalid UTF-8 inside generated text: {gen_str!r}"
    print(f"[9/12] 8-State UTF-8 GPU DFA + Gen  : rfc3629_lut=OK gen_sample={gen_str[:20]!r} -> PASS")

    # ------------------------------------------------------------------
    # 10. V5 & V6 Pareto Presets (2B / 7.5B) & Backward Compatibility Sanity
    # ------------------------------------------------------------------
    c2_v5 = ByteWeaveConfig.preset_2b_v5_pareto()
    c7_v5 = ByteWeaveConfig.preset_7_5b_v5_pareto()
    c2_v6 = ByteWeaveConfig.preset_2b_v6_pareto()
    c7_v6 = ByteWeaveConfig.preset_7_5b_v6_pareto()
    assert not c2_v5.isolate_docs and not c2_v5.causal_seg_pool and c2_v5.moe_score_mode == "softmax"
    assert c2_v6.head_dim == 128 and c2_v6.gdn_kd == 128 and c2_v6.isolate_docs and c2_v6.causal_seg_pool and c2_v6.moe_score_mode == "sigmoid"
    assert c7_v6.head_dim == 128 and c7_v6.ngram_hash_vocab == 32768 and c7_v6.sac_local_shells
    print(f"[10/12] V5 & V6 Pareto presets      : 2b_v6(hd={c2_v6.head_dim},pool=2slot) 7.5b_v6(ng={c7_v6.ngram_hash_vocab}) -> PASS")

    # ------------------------------------------------------------------
    # 11. V6 Sub-Document `cu0` Zero Cross-Doc Bleed + 2-Slot CausalSegPool Causality
    # ------------------------------------------------------------------
    torch.manual_seed(101)
    cfg_v6 = ByteWeaveConfig.preset_tiny(stages=2)
    cfg_v6.isolate_docs = True
    cfg_v6.utf8_cp_end_prior = True
    cfg_v6.causal_seg_pool = True
    cfg_v6.ngram_hash_vocab = 256
    cfg_v6.moe_score_mode = "sigmoid"
    cfg_v6.gdn_allow_neg_eigval = True
    cfg_v6.jepa_weight = 0.05
    cfg_v6.jepa_action_cond = True
    m_v6 = ByteWeaveForCausalLM(cfg_v6).to(device=device, dtype=dtype).eval()

    x_v6 = x.clone()
    x_v6[0, 40] = EOS_BYTE
    x_v6[1, 25] = EOS_BYTE
    with torch.no_grad():
        log_v6_a = m_v6(x_v6)["logits"].float()
        x_v6_fut = x_v6.clone()
        x_v6_fut[:, 72:] = (x_v6_fut[:, 72:] + 41) % 250
        log_v6_fut = m_v6(x_v6_fut)["logits"].float()
        v6_fut_diff = (log_v6_a[:, :72] - log_v6_fut[:, :72]).abs().max().item()

        x_v6_doc = x_v6.clone()
        x_v6_doc[0, :40] = (x_v6_doc[0, :40] + 73) % 250
        log_v6_doc = m_v6(x_v6_doc)["logits"].float()
        v6_doc_leak = (log_v6_a[0, 41:] - log_v6_doc[0, 41:]).abs().max().item()
    print(f"[11/12] V6 Sub-Doc & 2-Slot Pool    : fut_diff={v6_fut_diff:.2e} doc_leak={v6_doc_leak:.2e} -> {'PASS' if v6_fut_diff < tol and v6_doc_leak < tol else 'FAIL'}")
    assert v6_fut_diff < tol and v6_doc_leak < tol

    # ------------------------------------------------------------------
    # 12. 3-Tier Multi-Rate Incremental Cache & Lossless Self-Speculative Parity
    # ------------------------------------------------------------------
    with torch.no_grad():
        cache = m_v6.init_incremental_cache(batch_size=2, device=device, dtype=dtype)
        step_outs = []
        for t in range(x_v6.size(1)):
            lt, _ = m_v6.step_bytes_incremental(x_v6[:, t], cache, freeze_backbone=False)
            step_outs.append(lt.float())
        log_v6_inc = torch.stack(step_outs, dim=1)
        inc_diff = (log_v6_a - log_v6_inc).abs().max().item()
        g_eager = m_v6.generate_text("日本のAI", max_new_bytes=20, temperature=0.0, use_cache=False)
        g_cache = m_v6.generate_text("日本のAI", max_new_bytes=20, temperature=0.0, use_cache=True, speculative_k=0)
        g_spec = m_v6.generate_text("日本のAI", max_new_bytes=20, temperature=0.0, use_cache=True, speculative_k=6)
    spec_ok = (g_cache == g_spec) and ((g_eager == g_cache) if dtype == torch.float32 else True)
    print(
        f"[12/12] 3-Tier Cache & Self-Spec    : logit_diff={inc_diff:.2e} S2_calls={cache.backbone_calls}/{x_v6.size(1)} "
        f"spec_exact={spec_ok} -> {'PASS' if inc_diff < tol and spec_ok else 'FAIL'}"
    )
    assert inc_diff < tol and spec_ok
    print("=== ALL 12 V5 / V6 / SFT / GRPO / MULTI-RATE CACHE VERIFICATION TESTS PASSED! ===")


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
    opt = MuonWithAuxAdamW(mp, ad, and_, lr=1e-4, adam_lr_scale=0.5, compile_ns=True)
    router_ctrl = AuxLossFreeRouterController(model.backbone, gamma=1e-3)

    x, y = make_realistic_utf8_batch(micro_bs, seq_bytes, device, seed=123)
    bytes_per_iter = micro_bs * seq_bytes

    t_c0 = time.perf_counter()
    for _ in range(warmup_iters):
        opt.zero_grad(set_to_none=True)
        out = model(x, targets=y, compute_aux=True)
        out["loss"].backward()
        if include_opt_step:
            _, cscale = compute_grad_norm_and_scale(model.parameters(), 1.0)
            opt.step(grad_scale=cscale)
            router_ctrl.step()
    torch.cuda.synchronize(device)
    compile_s = time.perf_counter() - t_c0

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

    opt_ms = 0.0
    grad_accum = max(1, round(4_128_768 / bytes_per_iter))
    if include_opt_step:
        torch.cuda.synchronize(device)
        t_opt0 = time.perf_counter()
        _, cscale = compute_grad_norm_and_scale(model.parameters(), 1.0)
        opt.step(grad_scale=cscale)
        router_ctrl.step()
        torch.cuda.synchronize(device)
        opt_ms = (time.perf_counter() - t_opt0) * 1000.0

    ms_per_iter = ms_fb + (opt_ms / grad_accum)
    dt_eff_per_iter = ms_per_iter / 1000.0
    kb_s = (bytes_per_iter / dt_eff_per_iter) / 1024.0
    fb_kb_s = (bytes_per_iter / (ms_fb / 1000.0)) / 1024.0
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
    print(f"=== ByteWeave Blackwell Benchmark | GPU={gpu_name} (sm_{cc[0]}{cc[1]}, {tot_vram_gb:.1f} GB) | profile={profile} ===")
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
        mbs = 4
        warmup, meas = 3, 10
        suite = [
            ("v4_2b_8.4b_bf16", ByteWeaveConfig.preset_2b_h2_turbo(), mbs),
            ("v5_2b_pareto", ByteWeaveConfig.preset_2b_v5_pareto(), mbs),
            ("v6_2b_pareto", ByteWeaveConfig.preset_2b_v6_pareto(), mbs),
            ("v5_2b_12b_jepa_mod_gdn", ByteWeaveConfig.preset_2b_v5(12.0, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn"), mbs),
        ]
    elif profile == "pro6000_pareto":
        warmup, meas = 5, 12
        suite = [
            ("v4_2b_8.4b_bs24", ByteWeaveConfig.preset_2b_h2_turbo(), 24),
            ("v5_2b_pareto_bs32", ByteWeaveConfig.preset_2b_v5_pareto(), 32),
            ("v6_2b_pareto_bs32", ByteWeaveConfig.preset_2b_v6_pareto(), 32),
            ("v5_7.5b_pareto_bs24", ByteWeaveConfig.preset_7_5b_v5_pareto(), 24),
            ("v6_7.5b_pareto_bs24", ByteWeaveConfig.preset_7_5b_v6_pareto(), 24),
        ]
    else:
        mbs = 32
        warmup, meas = 5, 12
        suite = [
            ("v4_2b_8.4b_bf16_bs24", ByteWeaveConfig.preset_2b_h2_turbo(), 24),
            ("v4_2b_8.4b_bf16_bs32", ByteWeaveConfig.preset_2b_h2_turbo(), mbs),
            ("v5_2b_pareto_bs32", ByteWeaveConfig.preset_2b_v5_pareto(), mbs),
            ("v6_2b_pareto_bs32", ByteWeaveConfig.preset_2b_v6_pareto(), mbs),
            ("v5_2b_12b_jepa_mod_bs48", ByteWeaveConfig.preset_2b_v5(12.0, jepa_weight=0.15, mod_mode="ffn_topk", mod_capacity=0.5, mod_layers="gdn"), 48),
        ]
        for _, _c, _ in suite:
            _c.ratio_weight = max(_c.ratio_weight, 1.5)
        if has_torchao_fp8:
            c_fp8 = ByteWeaveConfig.preset_2b_v6_pareto()
            c_fp8.use_fp8 = True
            c_fp8.ratio_weight = 1.5
            suite.append(("v6_2b_pareto_fp8", c_fp8, mbs))
        if tot_vram_gb >= 80.0:
            c_75 = ByteWeaveConfig.preset_7_5b_v6_pareto()
            c_75.ratio_weight = 1.5
            suite.append(("v6_7.5b_pareto_bs24", c_75, 24))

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
    print("| Config | Params | B/chk | KB/s | BPE-tok/s | B-tok/day | 20B ETA | Speedup | VRAM |")
    print("| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |")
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
