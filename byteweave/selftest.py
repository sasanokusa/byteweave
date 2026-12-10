"""Comprehensive 12-test CPU + CUDA unit verification suite for Carbon & V6 ByteWeave."""
import os
import torch
import torch.nn.functional as F

from .dataset import EOS_BYTE, PAD_BYTE, VOCAB_SIZE, build_subdoc_cu_seqlens
from .kernels import (
    HAS_TRITON,
    _flat_ema_pytorch_ref,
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
from .modeling import (
    AuxLossFreeRouterController,
    ByteWeaveConfig,
    ByteWeaveForCausalLM,
    compute_varlen_pos_and_seq_start,
    get_utf8_dfa_tables,
)
from .muon import (
    MuonWithAuxAdamW,
    SRGradAccumulator,
    compute_grad_norm_and_scale,
    split_params_for_muon,
    zeropower_via_newtonschulz5,
)


def test_ema_exactness(device: str):
    torch.manual_seed(0)
    N, D = 777, 192
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    xr = torch.randn(N, D, device=device, dtype=dtype, requires_grad=True)
    pr = torch.rand(N, device=device, dtype=torch.float32).clamp(0.05, 0.95)
    pr[0] = 1.0
    pr[256] = 1.0
    pr[413] = 1.0
    pr.requires_grad_(True)
    xt = xr.detach().clone().requires_grad_(True)
    pt = pr.detach().clone().requires_grad_(True)

    go = torch.randn(N, D, device=device, dtype=torch.float32)
    hr = _flat_ema_pytorch_ref(xr, pr)
    (hr.float() * go).sum().backward()
    ht = triton_flat_ema(xt, pt)
    (ht.float() * go).sum().backward()

    f_cos = F.cosine_similarity(hr.float().flatten(), ht.float().flatten(), dim=0).item()
    dx_cos = F.cosine_similarity(xr.grad.float().flatten(), xt.grad.float().flatten(), dim=0).item()
    dp_cos = F.cosine_similarity(pr.grad.float().flatten(), pt.grad.float().flatten(), dim=0).item()
    assert f_cos > 0.9999 and dx_cos > 0.9999 and dp_cos > 0.9999, f"EMA mismatch: {f_cos}, {dx_cos}, {dp_cos}"
    print(f"[PASS] 1. 2-Level EMA Fwd+Bwd ({device}): fwd={f_cos:.6f}, dx={dx_cos:.6f}, dp={dp_cos:.6f}")


def test_varlen_conv4_silu(device: str):
    torch.manual_seed(2)
    lens = [131, 64, 259, 17, 3]
    T, C = sum(lens), 192
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), device=device, dtype=torch.int32)
    _, seq_start = compute_varlen_pos_and_seq_start(cu, T)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    xr = torch.randn(T, C, device=device, dtype=dtype, requires_grad=True)
    wr = torch.randn(C, 4, device=device, dtype=dtype, requires_grad=True)
    xt = xr.detach().clone().requires_grad_(True)
    wt = wr.detach().clone().requires_grad_(True)
    go = torch.randn(T, C, device=device, dtype=dtype)

    outs = []
    w3 = wr.float().unsqueeze(1)
    for s, e in zip(cu[:-1].tolist(), cu[1:].tolist()):
        seg = xr[s:e].float().transpose(0, 1).unsqueeze(0)
        y = F.silu(F.conv1d(F.pad(seg, (3, 0)), w3, groups=C)).squeeze(0).transpose(0, 1)
        outs.append(y)
    yr = torch.cat(outs, dim=0)
    (yr * go.float()).sum().backward()

    yt = triton_varlen_conv4_silu(xt, wt, seq_start)
    (yt.float() * go.float()).sum().backward()

    f_cos = F.cosine_similarity(yr.flatten(), yt.float().flatten(), dim=0).item()
    dx_cos = F.cosine_similarity(xr.grad.float().flatten(), xt.grad.float().flatten(), dim=0).item()
    dw_cos = F.cosine_similarity(wr.grad.float().flatten(), wt.grad.float().flatten(), dim=0).item()
    assert f_cos > 0.9999 and dx_cos > 0.9999 and dw_cos > 0.9999, f"Conv4 mismatch: {f_cos}, {dx_cos}, {dw_cos}"
    print(f"[PASS] 2. Triton Varlen Conv4+SiLU Fwd+Bwd ({device}): fwd={f_cos:.6f}, dx={dx_cos:.6f}, dw={dw_cos:.6f}")


def test_moe_kernels_and_zero_expert(device: str):
    torch.manual_seed(3)
    T, D, K, E = 256, 128, 2, 16
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    # 3a. Verify 2-pass Counting Sort + Zero-Atomic Gather + Checkpointed SwiGLU + Zero-Atomic Combine
    top_idx = torch.stack([
        torch.randint(0, E // 2, (T,), device=device),
        torch.randint(E // 2, E, (T,), device=device),
    ], dim=-1)
    flat_idx = top_idx.reshape(-1)
    counts, offs, tok_ids, inv_order = triton_moe_counting_sort_top2(flat_idx, E, K)
    assert int(counts.sum().item()) == T * K and int(offs[-1].item()) == T * K
    # Check permutation bijectivity: tok_ids[inv_order[m]] == m // K
    expected_tok = torch.arange(T * K, device=device, dtype=torch.int32) // K
    assert torch.equal(tok_ids[inv_order.long()], expected_tok), "Counting-sort inv_order mismatch!"

    x_r = torch.randn(T, D, device=device, dtype=dtype, requires_grad=True)
    x_t = x_r.detach().clone().requires_grad_(True)
    w_gu = torch.randn(2 * D, D, device=device, dtype=dtype)
    tw_r = F.softmax(torch.randn(T, K, device=device, dtype=torch.float32), dim=-1).to(dtype).detach().requires_grad_(True)
    tw_t = tw_r.detach().clone().requires_grad_(True)
    go = torch.randn(T, D, device=device, dtype=dtype)

    # Reference gather -> swiglu -> combine
    xp_r = x_r[tok_ids.long()]
    gu_r = F.linear(xp_r, w_gu)
    g_r, u_r = gu_r.chunk(2, dim=-1)
    yp_r = F.silu(g_r) * u_r
    out_r = (yp_r[inv_order.long()].view(T, K, D).float() * tw_r.float().unsqueeze(-1)).sum(dim=1)
    (out_r * go.float()).sum().backward()

    xp_t = triton_moe_gather_top2(x_t, tok_ids, inv_order)
    yp_t = triton_swiglu_checkpointed(F.linear(xp_t, w_gu))
    out_t = triton_moe_combine_top2(yp_t, None, tw_t, inv_order=inv_order)
    (out_t.float() * go.float()).sum().backward()

    f_cos = F.cosine_similarity(out_r.flatten(), out_t.float().flatten(), dim=0).item()
    dx_cos = F.cosine_similarity(x_r.grad.float().flatten(), x_t.grad.float().flatten(), dim=0).item()
    dw_cos = F.cosine_similarity(tw_r.grad.float().flatten(), tw_t.grad.float().flatten(), dim=0).item()
    assert f_cos > 0.9998 and dx_cos > 0.9998 and dw_cos > 0.9998, f"MoE pipeline mismatch: {f_cos}, {dx_cos}, {dw_cos}"
    print(f"[PASS] 3. CountingSort + ZeroAtomic Gather + CkptSwiGLU + Combine ({device}): fwd={f_cos:.6f}, dx={dx_cos:.6f}")

    if device == "cuda" and hasattr(torch, "_grouped_mm"):
        counts_g = torch.tensor([64, 0, 128, 0, 32, 0, 96, 0], device=device, dtype=torch.int32)
        offs_g = counts_g.cumsum(0).to(torch.int32)
        zmask = (counts_g == 0)
        xg = torch.randn(int(counts_g.sum()), 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        wg = torch.randn(8, 256, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        yg = safe_grouped_mm(xg, wg, offs_g, zmask)
        yg.sum().backward()
        assert torch.isfinite(wg.grad).all(), "NaN/Inf in safe_grouped_mm grad!"
        for dead_e in [1, 3, 5, 7]:
            assert wg.grad[dead_e].abs().max().item() == 0.0
        print(f"[PASS] 4. Blackwell Safe GroupedMM Zero-Expert Guard (cuda): dead experts exact 0.0, 0 NaNs")


def test_fused_byte_linear_ce_zloss(device: str):
    torch.manual_seed(9)
    N, D, V = 317, 128, VOCAB_SIZE
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    h_r = torch.randn(N, D, device=device, dtype=dtype, requires_grad=True)
    w_r = (torch.randn(V, D, device=device, dtype=dtype) * 0.05).detach().requires_grad_(True)
    h_t = h_r.detach().clone().requires_grad_(True)
    w_t = w_r.detach().clone().requires_grad_(True)

    y = torch.randint(0, 256, (N,), device=device, dtype=torch.long)
    y[:25] = -100
    y[290:] = PAD_BYTE
    z_coef = 1e-4

    # Exact FP32 reference
    logits_ref = F.linear(h_r.float(), w_r.float())
    valid = (y != -100) & (y != PAD_BYTE)
    y_safe = torch.where(valid, y, torch.zeros_like(y))
    lse = torch.logsumexp(logits_ref, dim=-1)
    nll = (lse - logits_ref.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)) * valid.float()
    den = valid.float().sum()
    ce_ref = nll.sum() / den
    loss_ref = ce_ref + z_coef * ((lse.pow(2) * valid.float()).sum() / den)
    loss_ref.backward()

    loss_t, ce_t = fast_byte_ce_zloss(
        h_t, w_t, y, z_loss_coef=z_coef, ignore_index=-100, extra_ignore_index=PAD_BYTE, tile_size=128
    )
    loss_t.backward()

    loss_err = abs(loss_ref.item() - loss_t.item())
    ce_err = abs(ce_ref.item() - ce_t.item())
    dh_cos = F.cosine_similarity(h_r.grad.float().flatten(), h_t.grad.float().flatten(), dim=0).item()
    dw_cos = F.cosine_similarity(w_r.grad.float().flatten(), w_t.grad.float().flatten(), dim=0).item()
    tol_l = 5e-3 if dtype == torch.bfloat16 else 1e-5
    assert loss_err < tol_l and ce_err < tol_l and dh_cos > 0.9995 and dw_cos > 0.9995, (
        f"Fused CE mismatch: loss_err={loss_err}, dh_cos={dh_cos}, dw_cos={dw_cos}"
    )

    # Also verify non-multiple-of-64 fallback path (D=80) matches FP32 autograd in both forward & backward!
    h_fb = torch.randn(192, 80, device=device, dtype=dtype, requires_grad=True)
    w_fb = torch.randn(260, 80, device=device, dtype=dtype, requires_grad=True)
    h_fbr = h_fb.detach().clone().requires_grad_(True)
    w_fbr = w_fb.detach().clone().requires_grad_(True)
    y_fb = torch.randint(0, 256, (192,), device=device, dtype=torch.int32)
    lf_ref = F.linear(h_fbr.float(), w_fbr.float())
    lse_fb = torch.logsumexp(lf_ref, dim=-1)
    ce_fbr = (lse_fb - lf_ref.gather(-1, y_fb.long().unsqueeze(-1)).squeeze(-1)).mean()
    (ce_fbr + z_coef * lse_fb.pow(2).mean()).backward()
    l_fb, _ = fast_byte_ce_zloss(h_fb, w_fb, y_fb, z_loss_coef=z_coef, tile_size=64)
    l_fb.backward()
    dh_fb_cos = F.cosine_similarity(h_fbr.grad.float().flatten(), h_fb.grad.float().flatten(), dim=0).item()
    dw_fb_cos = F.cosine_similarity(w_fbr.grad.float().flatten(), w_fb.grad.float().flatten(), dim=0).item()
    assert abs((ce_fbr + z_coef * lse_fb.pow(2).mean()).item() - l_fb.item()) < tol_l and dh_fb_cos > 0.9999 and dw_fb_cos > 0.9999
    print(f"[PASS] 5. SRAM V=260 Fused Linear-CE-ZLoss ({device}): err={loss_err:.2e}, dh={dh_cos:.6f}, dw={dw_cos:.6f} (fb_cos={dh_fb_cos:.6f})")


def test_muon_syrk_ns4_and_sr_accum(device: str):
    torch.manual_seed(17)
    dt = torch.bfloat16 if device == "cuda" else torch.float32
    G = torch.randn(4, 128, 256, device=device, dtype=dt)
    U4 = zeropower_via_newtonschulz5(G, use_compile=False, mode="cheb4_l8", use_syrk=True).float()
    U5 = zeropower_via_newtonschulz5(G, use_compile=False, mode="jordan5", use_syrk=False).float()
    eye = torch.eye(128, device=device, dtype=torch.float32).unsqueeze(0)
    err4 = ((U4 @ U4.mT) - eye).pow(2).mean().sqrt().item()
    err5 = ((U5 @ U5.mT) - eye).pow(2).mean().sqrt().item()
    assert err4 < err5 and err4 < 0.08, f"Cheb4-L8 orthogonalization worse than expected: err4={err4}, err5={err5}"

    # Dead-expert tiny-residual & zero-matrix underflow guard (must never produce NaN/Inf or amplify 1e-14 noise!)
    for sc in (1e-12, 1e-13, 1e-14, 0.0):
        u_dead = zeropower_via_newtonschulz5(G * sc, use_compile=False, mode="cheb4_l8", use_syrk=True).float()
        assert torch.isfinite(u_dead).all().item(), f"Cheb4-L8 non-finite on dead expert scale={sc}"
        assert u_dead.abs().max().item() < 1e-2, f"Cheb4-L8 amplified dead expert scale={sc}: max={u_dead.abs().max().item()}"

    # Legacy V4/V5 optimizer checkpoint resume compatibility (missing split_gate_up / ns_mode / use_syrk keys)
    p_m = torch.nn.Parameter(torch.randn(16, 16, device=device, dtype=dt))
    p_a = torch.nn.Parameter(torch.randn(16, device=device, dtype=dt))
    opt_old = MuonWithAuxAdamW([p_m], [], [p_a], lr=1e-3, compile_ns=False)
    sd_legacy = opt_old.state_dict()
    for pg in sd_legacy["param_groups"]:
        for k in ("split_gate_up", "ns_mode", "use_syrk"):
            pg.pop(k, None)
    opt_new = MuonWithAuxAdamW([p_m], [], [p_a], lr=1e-3, compile_ns=False)
    opt_new.load_state_dict(sd_legacy)
    p_m.grad = torch.randn_like(p_m)
    p_a.grad = torch.randn_like(p_a)
    opt_new.step()
    print(f"[PASS] 6. Split-GateUp SYRK-NS4 Muon ({device}): cheb4_l8_rms={err4:.4f} < jordan5_rms={err5:.4f} (dead-exp & legacy-resume OK)")


def test_causal_chunk_planner(device: str):
    torch.manual_seed(1)
    lens = [37, 64, 19, 55]
    N = sum(lens)
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), device=device, dtype=torch.int32)
    b_raw = (torch.rand(N, device=device) < 0.15)
    eos = (torch.rand(N, device=device) < 0.05)
    b_out, pos_out, cid_out, counts = triton_causal_chunk_plan(b_raw, cu, max_chunk_len=8, max_pos_emb=16, eos_mask=eos)
    b_ref, pos_ref, cid_ref, cnt_ref = triton_causal_chunk_plan(b_raw.cpu(), cu.cpu(), max_chunk_len=8, max_pos_emb=16, eos_mask=eos.cpu())
    assert torch.equal(b_out.cpu(), b_ref) and torch.equal(pos_out.cpu(), pos_ref) and torch.equal(cid_out.cpu(), cid_ref) and torch.equal(counts.cpu(), cnt_ref)
    print(f"[PASS] 7. Causal Chunk Planner ({device}): exact match, total_chunks={int(counts.sum().item())}")


def test_model_full_invariants_and_cache(stages: int, v6_mode: bool, device: str):
    torch.manual_seed(42 + stages + (10 if v6_mode else 0))
    cfg = ByteWeaveConfig.preset_tiny(stages=stages)
    if v6_mode:
        cfg.isolate_docs = True
        cfg.utf8_cp_end_prior = True
        cfg.causal_seg_pool = True
        cfg.ngram_hash_vocab = 256
        cfg.moe_score_mode = "sigmoid"
        cfg.gdn_allow_neg_eigval = True
        cfg.jepa_weight = 0.05
        cfg.jepa_action_cond = True
        cfg.mod_mode = "ffn_topk"
        cfg.mod_capacity = 0.6875

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = ByteWeaveForCausalLM(cfg).to(device=device, dtype=dtype)
    model.eval()

    muon_p, ad_d, ad_nd = split_params_for_muon(model)
    muon_ids = {id(p) for p in muon_p}
    for n, p in model.named_parameters():
        if n.endswith(".in_proj_ba.weight") or n.startswith("ngram_gate.") or ".ngram_gate." in n:
            assert id(p) not in muon_ids, f"{n} leaked into Muon!"
        if n.endswith(".gate_up_proj") and p.ndim == 3:
            assert getattr(p, "_is_muon_gate_up", False), f"{n} missing _is_muon_gate_up tag!"

    B, L = 2, 48
    x = torch.randint(32, 126, (B, L), device=device, dtype=torch.long)
    x[0, 18] = EOS_BYTE
    x[1, 11] = EOS_BYTE

    with torch.no_grad():
        logits1 = model(x, targets=None, compute_aux=False)["logits"].float()
        x_fut = x.clone()
        x_fut[:, 30:] = torch.randint(128, 240, (B, L - 30), device=device, dtype=torch.long)
        logits_fut = model(x_fut, targets=None, compute_aux=False)["logits"].float()
        fut_diff = (logits1[:, :30] - logits_fut[:, :30]).abs().max().item()

        x_row = x.clone()
        x_row[1] = torch.randint(128, 240, (L,), device=device, dtype=torch.long)
        logits_row = model(x_row, targets=None, compute_aux=False)["logits"].float()
        row_diff = (logits1[0] - logits_row[0]).abs().max().item()

        # V6 Sub-Document Isolation check: mutating Doc 0 [0..17] MUST NOT affect Doc 1 [19..47]!
        doc_leak = 0.0
        if v6_mode:
            x_doc = x.clone()
            x_doc[0, :18] = torch.randint(65, 120, (18,), device=device, dtype=torch.long)
            logits_doc = model(x_doc, targets=None, compute_aux=False)["logits"].float()
            doc_leak = (logits1[0, 19:] - logits_doc[0, 19:]).abs().max().item()

        # 3-Tier Multi-Rate Incremental Cache exact step-by-step logit parity against parallel forward!
        cache = model.init_incremental_cache(batch_size=B, device=torch.device(device), dtype=dtype)
        inc_steps = []
        for t in range(L):
            lt, _ = model.step_bytes_incremental(x[:, t], cache, freeze_backbone=False)
            inc_steps.append(lt.float())
        logits_inc = torch.stack(inc_steps, dim=1)
        cache_diff = (logits1 - logits_inc).abs().max().item()

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert fut_diff <= tol and row_diff <= tol, f"Stage-{stages} LEAK: fut={fut_diff}, row={row_diff}"
    if v6_mode:
        assert doc_leak <= tol, f"Stage-{stages} V6 Cross-Doc LEAK: doc_leak={doc_leak}"
    assert cache_diff <= tol, f"Stage-{stages} 3-Tier Cache MISMATCH: cache_diff={cache_diff}"

    tag = f"V6-H{stages}" if v6_mode else f"V5-H{stages}"
    print(
        f"[PASS] 8. {tag} Causality + DocIso + 3-Tier Cache ({device}): "
        f"fut={fut_diff:.2e}, doc={doc_leak:.2e}, cache_diff={cache_diff:.2e} "
        f"(S2_calls={cache.backbone_calls}/{L})"
    )

    # Train step + SRGradAccumulator + compute_grad_norm_and_scale + Greedy Self-Speculative Parity
    model.train()
    x_tr = torch.randint(32, 126, (B, 65), device=device, dtype=torch.long)
    sr_acc = SRGradAccumulator(model) if dtype == torch.bfloat16 else None
    if sr_acc is not None:
        sr_acc.zero_grad()
    out = model(x_tr[:, :-1], targets=x_tr[:, 1:], compute_aux=True, use_compiled_ce=False)
    out["loss"].backward()
    if sr_acc is not None:
        sr_acc.finalize_to_grads()
    gn, cscale = compute_grad_norm_and_scale(model.parameters(), 1.0)
    assert torch.isfinite(gn).item() and float(gn.item()) > 0.0

    ctrl = AuxLossFreeRouterController(model.backbone, gamma=2e-3)
    opt = MuonWithAuxAdamW(muon_p, ad_d, ad_nd, lr=1e-3, compile_ns=False)
    opt.step(grad_scale=cscale)
    opt.zero_grad(set_to_none=True)
    if sr_acc is not None:
        sr_acc.remove()
    m_stat = ctrl.step(decay_factor=1.0)
    assert m_stat["moe_entropy"] > 0.0

    # Verify greedy decode parity: legacy uncached == 3-tier cached == intra-chunk self-speculative,
    # including when prompt + generation crosses `max_ctx_bytes`!
    g_ref = model.generate_text("日本AI", max_new_bytes=18, temperature=0.0, use_cache=False)
    g_cac = model.generate_text("日本AI", max_new_bytes=18, temperature=0.0, use_cache=True, speculative_k=0)
    g_spc = model.generate_text("日本AI", max_new_bytes=18, temperature=0.0, use_cache=True, speculative_k=6)
    g_cap_ref = model.generate_text("0123456789abcdefghij", max_new_bytes=8, temperature=0.0, max_ctx_bytes=12, use_cache=False)
    g_cap_cac = model.generate_text("0123456789abcdefghij", max_new_bytes=8, temperature=0.0, max_ctx_bytes=12, use_cache=True, speculative_k=0)
    if dtype == torch.float32:
        assert g_ref == g_cac == g_spc, f"Greedy parity mismatch: ref={g_ref!r}, cac={g_cac!r}, spc={g_spc!r}"
        assert g_cap_ref == g_cap_cac, f"max_ctx_bytes parity mismatch: ref={g_cap_ref!r}, cac={g_cap_cac!r}"
    else:
        assert g_cac == g_spc, f"Speculative greedy mismatch: cac={g_cac!r}, spc={g_spc!r}"
    assert model.training
    print(f"[PASS] 9. {tag} FusedClip+Muon + Self-Speculative Exact Parity ({device}): gn={float(gn):.2f}, gen={g_spc[:16]!r}")


def test_utf8_gpu_dfa_exactness(device: str):
    allowed_lut, next_lut = get_utf8_dfa_tables(EOS_BYTE, torch.device(device))
    test_seqs = [
        [],
        list("日本語とEnglishと🚀絵文字".encode("utf-8")),
        [0xE0],
        [0xED],
        [0xF0],
        [0xF4],
        [0xE3, 0x81],
        [0xF0, 0x9F, 0x9A],
    ]
    for seq in test_seqs:
        st = 0
        for b in seq:
            st = int(next_lut[st, b].item())
        ref_mask = ByteWeaveForCausalLM.utf8_allowed_next_bytes(seq, eos_byte=EOS_BYTE)
        lut_mask = allowed_lut[st].cpu()
        assert torch.equal(ref_mask, lut_mask), f"UTF-8 DFA mismatch for seq={seq} (state={st})"
    print(f"[PASS] 10. 4KiB 8-State RFC-3629 UTF-8 GPU DFA ({device}): exact match across all lead/surrogate/4B states")


def test_varlen_flash_attn(device: str):
    if device != "cuda" or not HAS_TRITON:
        print(f"[SKIP] 2b. Triton Varlen FlashAttention-2 ({device}: CUDA+Triton required)")
        return
    import math
    torch.manual_seed(17)
    lens = [1, 2, 13, 64, 65, 193]
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lens), 0).tolist()), dtype=torch.int32, device=device)
    T = int(cu[-1].item())
    for (Hq, Hkv, D, win) in [(8, 2, 64, -1), (8, 4, 128, 128)]:
        q = torch.randn(T, Hq, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(T, Hkv, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(T, Hkv, D, device=device, dtype=torch.bfloat16, requires_grad=True)
        do = torch.randn(T, Hq, D, device=device, dtype=torch.bfloat16)
        qr, kr, vr = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True)
        o = triton_varlen_flash_attn(q, k, v, cu, window=win)
        o.backward(do)
        rep = Hq // Hkv
        outs = []
        cu_l = cu.tolist()
        for i in range(len(cu_l) - 1):
            s, e = cu_l[i], cu_l[i + 1]
            L = e - s
            qi = qr[s:e].transpose(0, 1).unsqueeze(0).float()
            ki = kr[s:e].repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0).float()
            vi = vr[s:e].repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0).float()
            sc = torch.matmul(qi, ki.transpose(-2, -1)) * (1.0 / math.sqrt(D))
            row = torch.arange(L, device=device)[:, None]
            col = torch.arange(L, device=device)[None, :]
            mask = (col > row) | ((row - col) > win if win > 0 else torch.zeros_like(col > row))
            p = torch.softmax(sc.masked_fill(mask, float("-inf")), dim=-1)
            outs.append(torch.matmul(p, vi).squeeze(0).transpose(0, 1))
        o_ref = torch.cat(outs, dim=0)
        o_ref.backward(do.float())
        for name, a, b in [("O", o, o_ref), ("dQ", q.grad, qr.grad), ("dK", k.grad, kr.grad), ("dV", v.grad, vr.grad)]:
            assert torch.isfinite(a).all(), f"Varlen FA {name} non-finite!"
            cos = F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
            assert cos > 0.9999, f"Varlen FA {name} mismatch (D={D}, win={win}): cos={cos:.6f}"
    print(f"[PASS] 2b. Triton Varlen FlashAttention-2 Fwd+Bwd ({device}): exact GQA/SWA/multi-doc parity (cos > 0.9999)")


def test_cpp_loader_if_available():
    tok_json = os.environ.get("BYTEWEAVE_TOKENIZER_JSON", "")
    data_root = os.environ.get("BYTEWEAVE_DATA_ROOT", "")
    shard = os.path.join(data_root, "domains/fineweb2_edu_ja/shard_0000.bin") if data_root else ""
    if not (tok_json and shard and os.path.exists(tok_json) and os.path.exists(shard)):
        print("[SKIP] 11. C++ byte loader test (set BYTEWEAVE_DATA_ROOT & BYTEWEAVE_TOKENIZER_JSON to enable)")
        return
    import time
    import numpy as np
    from tokenizers import Tokenizer
    from .dataset import FastMultiDomainByteDataset, REFINED_WEIGHTS_MAIN

    ds = FastMultiDomainByteDataset(
        data_root, tok_json, REFINED_WEIGHTS_MAIN,
        seq_bytes=4096, clean_ctrl=False, so_dir="/tmp/so_test2",
    )
    assert ds.lib is not None
    tok = Tokenizer.from_file(tok_json)
    arr = np.memmap(shard, dtype=np.uint16, mode="r")[:300].copy()
    cpp_bytes = ds.decode_uint16_array(arr)
    parts, cur = [], []
    for tid in arr.tolist():
        if tid == ds.eos_id:
            if cur:
                parts.append(tok.decode(cur, skip_special_tokens=False).encode("utf-8"))
                cur = []
            if parts:
                parts.append(bytes([EOS_BYTE]))
        else:
            cur.append(tid)
    if cur:
        parts.append(tok.decode(cur, skip_special_tokens=False).encode("utf-8"))
    ref_bytes = b"".join(parts)
    assert bytes(cpp_bytes.tolist()) == ref_bytes
    t0 = time.perf_counter()
    out_buf = torch.empty((32, 4097), dtype=torch.uint8)
    for _ in range(50):
        ds.next_batch(32, out_tensor=out_buf)
    dt = (time.perf_counter() - t0) / 50 * 1000.0
    print(f"[PASS] 11. C++ OpenMP fast_byte_loader.so EXACT match! 32x4096 zero-copy decode = {dt:.3f} ms")


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Running Carbon & V6 ByteWeave Selftest on {dev} ===")
    test_ema_exactness(dev)
    test_varlen_conv4_silu(dev)
    test_varlen_flash_attn(dev)
    test_moe_kernels_and_zero_expert(dev)
    test_fused_byte_linear_ce_zloss(dev)
    test_muon_syrk_ns4_and_sr_accum(dev)
    test_causal_chunk_planner(dev)
    for st in (1, 2):
        test_model_full_invariants_and_cache(st, v6_mode=False, device=dev)
    test_model_full_invariants_and_cache(2, v6_mode=True, device=dev)
    test_utf8_gpu_dfa_exactness(dev)
    test_cpp_loader_if_available()
    print("=== ALL SELFTESTS PASSED! ===")


if __name__ == "__main__":
    main()
