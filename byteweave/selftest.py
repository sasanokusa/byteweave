"""Comprehensive 11-test CPU + CUDA unit verification suite for Carbon-Audited ByteWeave."""
import os
import torch
import torch.nn.functional as F

from .dataset import EOS_BYTE, PAD_BYTE
from .kernels import (
    _flat_ema_pytorch_ref,
    safe_grouped_mm,
    triton_causal_chunk_plan,
    triton_flat_ema,
    triton_moe_combine_top2,
    triton_varlen_conv4_silu,
)
from .modeling import (
    AuxLossFreeRouterController,
    ByteWeaveForCausalLM,
    ByteWeaveConfig,
    compute_varlen_pos_and_seq_start,
)
from .muon import MuonWithAuxAdamW, split_params_for_muon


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

    # Exact reference per-sequence depthwise conv1d + silu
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


def test_moe_combine_and_zero_expert(device: str):
    torch.manual_seed(3)
    T, D, K, E = 256, 128, 2, 8
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    yp_r = torch.randn(T * K, D, device=device, dtype=dtype, requires_grad=True)
    tw_r = F.softmax(torch.randn(T, K, device=device, dtype=torch.float32), dim=-1).to(dtype).detach().requires_grad_(True)
    order = torch.randperm(T * K, device=device, dtype=torch.int32)
    go = torch.randn(T, D, device=device, dtype=dtype)

    # Reference index_add_
    tok_ids = (order // K).long()
    out_r = torch.zeros(T, D, device=device, dtype=torch.float32)
    out_r.index_add_(0, tok_ids, yp_r.float() * tw_r.reshape(-1)[order.long()].float().unsqueeze(-1))
    (out_r * go.float()).sum().backward()

    yp_t = yp_r.detach().clone().requires_grad_(True)
    tw_t = tw_r.detach().clone().requires_grad_(True)
    out_t = triton_moe_combine_top2(yp_t, order, tw_t)
    (out_t.float() * go.float()).sum().backward()

    f_cos = F.cosine_similarity(out_r.flatten(), out_t.float().flatten(), dim=0).item()
    dy_cos = F.cosine_similarity(yp_r.grad.float().flatten(), yp_t.grad.float().flatten(), dim=0).item()
    dw_cos = F.cosine_similarity(tw_r.grad.float().flatten(), tw_t.grad.float().flatten(), dim=0).item()
    assert f_cos > 0.9999 and dy_cos > 0.9999 and dw_cos > 0.9999, f"MoE combine mismatch: {f_cos}, {dy_cos}, {dw_cos}"
    print(f"[PASS] 3. Triton Zero-Atomic MoE Combine Fwd+Bwd ({device}): fwd={f_cos:.6f}, dyp={dy_cos:.6f}, dw={dw_cos:.6f}")

    # Test Blackwell #172439 safe_grouped_mm zero-token expert backward on CUDA!
    if device == "cuda" and hasattr(torch, "_grouped_mm"):
        counts = torch.tensor([64, 0, 128, 0, 32, 0, 96, 0], device=device, dtype=torch.int32)
        offs = counts.cumsum(0).to(torch.int32)
        zmask = (counts == 0)
        xg = torch.randn(int(counts.sum()), 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        wg = torch.randn(8, 256, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        yg = safe_grouped_mm(xg, wg, offs, zmask)
        yg.sum().backward()
        assert torch.isfinite(wg.grad).all(), "NaN/Inf in safe_grouped_mm grad!"
        for dead_e in [1, 3, 5, 7]:
            assert wg.grad[dead_e].abs().max().item() == 0.0, f"Dead expert {dead_e} got non-zero grad!"
        print(f"[PASS] 4. Blackwell Safe GroupedMM Zero-Expert Guard (cuda): dead experts exact 0.0, 0 NaNs")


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
    print(f"[PASS] 5. Causal Chunk Planner ({device}): exact match, total_chunks={int(counts.sum().item())}")


def test_model_full_invariants(stages: int, device: str):
    torch.manual_seed(42 + stages)
    cfg = ByteWeaveConfig.preset_tiny(stages=stages)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = ByteWeaveForCausalLM(cfg).to(device=device, dtype=dtype)
    model.eval()

    # Check P0-5: in_proj_ba MUST be in AdamW, NOT Muon!
    muon_p, ad_d, ad_nd = split_params_for_muon(model)
    muon_ids = {id(p) for p in muon_p}
    for n, p in model.named_parameters():
        if n.endswith(".in_proj_ba.weight"):
            assert id(p) not in muon_ids, f"{n} leaked into Muon!"

    B, L = 2, 48
    x = torch.randint(32, 126, (B, L), device=device, dtype=torch.long)
    x[0, 20] = EOS_BYTE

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

    tol = 1e-4 if dtype == torch.bfloat16 else 1e-6
    assert fut_diff <= tol and row_diff <= tol, f"Stage-{stages} LEAK: fut={fut_diff}, row={row_diff}"
    print(f"[PASS] 6. Stage-{stages} Causality & Isolation ({device}): fut={fut_diff:.2e}, row={row_diff:.2e}")

    # Pure-CE STE + Batched Muon + AuxBias + generate_text
    model.train()
    cfg.ratio_weight = 0.0
    x_tr = torch.randint(32, 126, (B, 65), device=device, dtype=torch.long)
    out = model(x_tr[:, :-1], targets=x_tr[:, 1:], compute_aux=False, use_compiled_ce=False)
    out["loss"].backward()
    g0 = model.stage0.r_qkl.weight.grad
    assert g0 is not None and g0.abs().max().item() > 1e-7
    if stages == 2:
        g1 = model.stage1.r_qkl.weight.grad
        assert g1 is not None and g1.abs().max().item() > 1e-7

    ctrl = AuxLossFreeRouterController(model.backbone, gamma=2e-3)
    opt = MuonWithAuxAdamW(muon_p, ad_d, ad_nd, lr=1e-3, compile_ns=False)
    opt.step()
    opt.zero_grad(set_to_none=True)
    m_stat = ctrl.step(decay_factor=1.0)
    assert m_stat["moe_entropy"] > 0.0

    gen = model.generate_text("Hello日本語", max_new_bytes=16, temperature=0.8)
    assert model.training
    print(f"[PASS] 7. Stage-{stages} Pure-CE STE + BatchedMuon(in_proj_ba=AdamW) + Gen ({device}): bpc={out['bpc']:.2f}, moe_ent={m_stat['moe_entropy']}")


def test_cpp_loader_if_available():
    tok_json = os.environ.get("BYTEWEAVE_TOKENIZER_JSON", "")
    data_root = os.environ.get("BYTEWEAVE_DATA_ROOT", "")
    shard = os.path.join(data_root, "domains/fineweb2_edu_ja/shard_0000.bin") if data_root else ""
    if not (tok_json and shard and os.path.exists(tok_json) and os.path.exists(shard)):
        print("[SKIP] 8. C++ byte loader test (set BYTEWEAVE_DATA_ROOT & BYTEWEAVE_TOKENIZER_JSON to enable)")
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
    for _ in range(50):
        ds.next_batch(32)
    dt = (time.perf_counter() - t0) / 50 * 1000.0
    print(f"[PASS] 8. C++ OpenMP fast_byte_loader.so EXACT match! 32x4096 decode = {dt:.3f} ms")


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Running Carbon-Audited ByteWeave Selftest on {dev} ===")
    test_ema_exactness(dev)
    test_varlen_conv4_silu(dev)
    test_moe_combine_and_zero_expert(dev)
    test_causal_chunk_planner(dev)
    for st in (1, 2):
        test_model_full_invariants(st, dev)
    test_cpp_loader_if_available()
    print("=== ALL SELFTESTS PASSED! ===")


if __name__ == "__main__":
    main()
