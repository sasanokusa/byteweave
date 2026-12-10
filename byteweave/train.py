"""Production high-throughput trainer for ByteWeave (Carbon & V6 Audited).

All P0/P1/P2 & V6 optimizations integrated:
- Zero mid-step `.item()` syncs (pure 0-D GPU scalar accumulation across all microsteps; synced only at log).
- Zero-HBM-mutation global FP32 gradient norm + scale (`compute_grad_norm_and_scale` absorbed into `opt.step`),
  plus optional `+0 GB` VRAM `SRGradAccumulator` (`--sr_grad_accum`) eliminating BF16 RNE micro-step swamping.
- Split-GateUp Batched Triton SYRK + 4-step Chebyshev-L8 Muon (`--ns_mode cheb4_l8`).
- Background pinned-ring prefetcher with optional CPU `cu0` sub-document precomputation (`--isolate_docs`).
- Supports `--preset {2b-v6, 7.5b-v6, 2b-pareto, 7.5b-pareto, 2b-h2-turbo, 2b-h2, 2b-h2-fast, 2b-h1, tiny}`.
"""
import argparse
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Optional, Tuple

import torch

from .dataset import (
    AsyncPinnedBytePrefetcher,
    FastMultiDomainByteDataset,
    FixedByteEvalSuite,
    REFINED_WEIGHTS_DECAY,
    REFINED_WEIGHTS_MAIN,
    evaluate_jblimp_bytes,
)
from .modeling import (
    AuxLossFreeRouterController,
    ByteWeaveConfig,
    ByteWeaveForCausalLM,
)
from .muon import (
    MuonWithAuxAdamW,
    SRGradAccumulator,
    compute_grad_norm_and_scale,
    split_params_for_muon,
)

SAMPLE_PROMPTS = [
    "人工知能と人間の関係について考えると、",
    "昨日の夜、駅前のラーメン屋に行ったら",
    "def fibonacci(n: int) -> list[int]:\n    \"\"\"Return the first n Fibonacci numbers.\"\"\"\n",
    "The key advantage of tokenizer-free language models is",
]


def clean_state_dict(sd: dict) -> dict:
    return {k.replace("._orig_mod.", "."): v.detach().cpu() for k, v in sd.items()}


def lr_wsd_schedule(
    step: int,
    total_steps: int,
    warmup: int,
    decay_start: int,
    max_lr: float,
    min_ratio: float,
) -> Tuple[float, float]:
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1), 1.0
    if step < decay_start or decay_start >= total_steps:
        return max_lr, 1.0
    prog = min(1.0, max(0.0, (step - decay_start) / max(total_steps - decay_start, 1)))
    cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
    lr = max_lr * (min_ratio + (1.0 - min_ratio) * cos_f)
    return lr, 1.0 - prog


def save_checkpoint(
    out_dir: str,
    tag: str,
    model: ByteWeaveForCausalLM,
    opt: torch.optim.Optimizer,
    router_ctrl: AuxLossFreeRouterController,
    prefetcher: AsyncPinnedBytePrefetcher,
    step: int,
    bytes_seen: int,
    src_tokens_seen: int,
    cfg: ByteWeaveConfig,
    weights_only: bool = False,
):
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
    dst = Path(out_dir) / tag
    tmp = Path(out_dir) / f".{tag}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    with open(tmp / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    torch.save(clean_state_dict(model.state_dict()), tmp / "model.pt")
    if not weights_only:
        torch.save(
            {
                "step": step,
                "bytes_seen": bytes_seen,
                "src_tokens_seen": src_tokens_seen,
                "opt": opt.state_dict(),
                "router_ctrl": router_ctrl.state_dict(),
                "dataset": prefetcher.state_dict(),
            },
            tmp / "state.pt",
        )
    if dst.exists():
        old = Path(out_dir) / f".{tag}.old"
        if old.exists():
            shutil.rmtree(old, ignore_errors=True)
        os.replace(dst, old)
        os.replace(tmp, dst)
        shutil.rmtree(old, ignore_errors=True)
    else:
        os.replace(tmp, dst)
    print(f"[save] Saved atomic checkpoint -> {dst} (step={step:,}, bytes={bytes_seen/1e9:.3f}GB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--preset",
        choices=[
            "2b-v6",
            "2b-v6-pareto",
            "7.5b-v6",
            "7.5b-v6-pareto",
            "2b-pareto",
            "7.5b-pareto",
            "2b-h2-turbo",
            "2b-h2",
            "2b-h2-fast",
            "2b-h1",
            "2b-v5-pareto",
            "7.5b-v5-pareto",
            "tiny",
        ],
        default="2b-pareto",
    )
    ap.add_argument("--stages", type=int, default=0)
    ap.add_argument("--d0", type=int, default=0)
    ap.add_argument("--d1", type=int, default=0)
    ap.add_argument("--target_bpc0", type=float, default=0.0)
    ap.add_argument("--target_bpc1", type=float, default=0.0)
    ap.add_argument("--ratio_weight", type=float, default=-1.0)
    ap.add_argument("--z_loss", type=float, default=1e-4)
    ap.add_argument("--jepa_weight", type=float, default=-1.0)
    ap.add_argument("--mod_mode", type=str, default="")
    ap.add_argument("--mod_capacity", type=float, default=-1.0)
    ap.add_argument("--mod_layers", type=str, default="")
    ap.add_argument("--use_fp8", action="store_true")

    # V6 architectural & optimizer flags (backward-compatible overrides)
    ap.add_argument("--isolate_docs", action="store_true")
    ap.add_argument("--utf8_cp_end_prior", action="store_true")
    ap.add_argument("--causal_seg_pool", action="store_true")
    ap.add_argument("--ngram_hash_vocab", type=int, default=-1)
    ap.add_argument("--moe_score_mode", type=str, default="", choices=["", "softmax", "sigmoid", "pre_softmax"])
    ap.add_argument("--gdn_allow_neg_eigval", action="store_true")
    ap.add_argument("--jepa_action_cond", action="store_true")
    ap.add_argument("--sac_local_shells", action="store_true")
    ap.add_argument("--sr_grad_accum", action="store_true")
    ap.add_argument("--ns_mode", type=str, default="cheb4_l8", choices=["cheb4_l8", "jordan5"])
    ap.add_argument("--no_split_gate_up", action="store_true")
    ap.add_argument("--speculative_k", type=int, default=0, help=">1 enables experimental boundary rejection sampling; 0 uses pure 3-tier cache (fastest)")

    ap.add_argument("--data_root", type=str, default=os.environ.get("BYTEWEAVE_DATA_ROOT", "./data"))
    ap.add_argument("--synth_edu_dir", type=str, default=os.environ.get("BYTEWEAVE_SYNTH_EDU_DIR", ""))
    ap.add_argument("--tokenizer_json", type=str, default=os.environ.get("BYTEWEAVE_TOKENIZER_JSON", "./tokenizer.json"))
    ap.add_argument("--jblimp_path", type=str, default=os.environ.get("BYTEWEAVE_JBLIMP_PATH", ""))
    ap.add_argument("--so_dir", type=str, default=os.environ.get("BYTEWEAVE_SO_DIR", "./.cache/so"))

    ap.add_argument("--seq_bytes", type=int, default=8192)
    ap.add_argument("--micro_bs", type=int, default=32)
    ap.add_argument("--batch_bytes", type=int, default=4194304)
    ap.add_argument("--total_bytes", type=float, default=90e9)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--max_minutes", type=float, default=0.0)

    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--adam_lr_scale", type=float, default=0.8)
    ap.add_argument("--min_lr_ratio", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0, help="Global L2 gradient clip norm (<=0 disables clipping)")
    ap.add_argument("--warmup_steps", type=int, default=200)
    ap.add_argument("--decay_frac", type=float, default=0.15)
    ap.add_argument("--aux_bias_gamma", type=float, default=2e-3)

    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile_mode", type=str, default="default")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--eval_windows", type=int, default=8)
    ap.add_argument("--jblimp_every", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=300)
    ap.add_argument("--milestone_every", type=int, default=2000)
    ap.add_argument("--resume", type=str, default="auto")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch._dynamo.config.cache_size_limit = 64

    if args.preset in ("2b-v6", "2b-v6-pareto"):
        cfg = ByteWeaveConfig.preset_2b_v6_pareto()
    elif args.preset in ("7.5b-v6", "7.5b-v6-pareto"):
        cfg = ByteWeaveConfig.preset_7_5b_v6_pareto()
    elif args.preset == "2b-h2":
        cfg = ByteWeaveConfig.preset_2b_h2()
    elif args.preset == "2b-h2-turbo":
        cfg = ByteWeaveConfig.preset_2b_h2_turbo()
    elif args.preset == "2b-h2-fast":
        cfg = ByteWeaveConfig.preset_2b_h2_fast()
    elif args.preset == "2b-h1":
        cfg = ByteWeaveConfig.preset_2b_h1()
    elif args.preset in ("2b-pareto", "2b-v5-pareto"):
        cfg = ByteWeaveConfig.preset_2b_v5_pareto()
    elif args.preset in ("7.5b-pareto", "7.5b-v5-pareto"):
        cfg = ByteWeaveConfig.preset_7_5b_v5_pareto()
    else:
        cfg = ByteWeaveConfig.preset_tiny(stages=(args.stages or 2))

    if args.stages > 0:
        cfg.stages = args.stages
    if args.d0 > 0:
        cfg.d0 = args.d0
    if args.d1 > 0:
        cfg.d1 = args.d1
    if args.target_bpc0 > 0:
        cfg.target_bpc0 = args.target_bpc0
    if args.target_bpc1 > 0:
        cfg.target_bpc1 = args.target_bpc1
    if args.ratio_weight >= 0.0:
        cfg.ratio_weight = args.ratio_weight
    if args.jepa_weight >= 0.0:
        cfg.jepa_weight = args.jepa_weight
    if args.mod_mode:
        cfg.mod_mode = args.mod_mode
    if args.mod_capacity > 0.0:
        cfg.mod_capacity = args.mod_capacity
    if args.mod_layers:
        cfg.mod_layers = args.mod_layers
    if args.use_fp8:
        cfg.use_fp8 = True
    if args.isolate_docs:
        cfg.isolate_docs = True
    if args.utf8_cp_end_prior:
        cfg.utf8_cp_end_prior = True
    if args.causal_seg_pool:
        cfg.causal_seg_pool = True
    if args.ngram_hash_vocab >= 0:
        cfg.ngram_hash_vocab = args.ngram_hash_vocab
    if args.moe_score_mode:
        cfg.moe_score_mode = args.moe_score_mode
    if args.gdn_allow_neg_eigval:
        cfg.gdn_allow_neg_eigval = True
    if args.jepa_action_cond:
        cfg.jepa_action_cond = True
    if args.sac_local_shells:
        cfg.sac_local_shells = True
    cfg.z_loss_coef = args.z_loss
    base_jepa_weight = float(cfg.jepa_weight)

    model = ByteWeaveForCausalLM(cfg)
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model.to(device=dev, dtype=dtype)
    if cfg.use_fp8 and dev == "cuda":
        n_fp8 = model.apply_fp8_training()
        print(f"[fp8] Converted {n_fp8} bucket-aligned backbone mixer Linear layers to FP8", flush=True)

    pstats = model.count_params()
    print(
        f"[model] ByteWeave-H{cfg.stages} ({args.preset}) total={pstats['total']/1e9:.4f}B "
        f"active={pstats['active']/1e6:.2f}M (backbone={pstats['backbone_total']/1e9:.4f}B, "
        f"shell={pstats['shell_total']/1e6:.2f}M, d0={cfg.d0} {cfg.n_enc0}+{cfg.n_dec0}L, "
        f"d1={cfg.d1 if cfg.stages==2 else 0} {cfg.n_enc1}+{cfg.n_dec1}L, "
        f"target_bpc={cfg.target_bpc0 * (cfg.target_bpc1 if cfg.stages==2 else 1.0):.2f}, "
        f"isolate_docs={cfg.isolate_docs}, pool={'2slot' if cfg.causal_seg_pool else '1tok'})",
        flush=True,
    )

    extra_dirs = {}
    if args.synth_edu_dir and os.path.isdir(args.synth_edu_dir):
        extra_dirs["synth_edu_ja"] = args.synth_edu_dir

    train_ds = FastMultiDomainByteDataset(
        args.data_root, args.tokenizer_json, REFINED_WEIGHTS_MAIN,
        seq_bytes=args.seq_bytes, seed=args.seed,
        extra_domain_dirs=extra_dirs, clean_ctrl=True, so_dir=args.so_dir,
    )
    print(
        f"[data] C++ OpenMP fast_byte_loader={'ON' if train_ds.lib else 'FALLBACK'} | "
        f"pool={train_ds.total_pool_tokens()/1e9:.2f}B src_tok (~{train_ds.total_pool_tokens()*4.5/1e9:.1f} GB UTF-8) "
        f"across {len(train_ds.names)} domains",
        flush=True,
    )

    # Evict stale shard page cache at startup to maximize free unified RAM on GB10
    train_ds.evict_page_cache()
    eval_dir = os.path.join(args.data_root, "eval")
    val_suite = FixedByteEvalSuite(eval_dir, train_ds, seq_bytes=min(args.seq_bytes, 4096)) if os.path.isdir(eval_dir) else None
    if val_suite is not None:
        print(f"[eval] Loaded {len(val_suite.domains)} fixed raw-byte validation domains into RAM", flush=True)

    bytes_per_micro = args.micro_bs * args.seq_bytes
    accum = max(1, round(args.batch_bytes / bytes_per_micro))
    step_bytes = accum * bytes_per_micro
    total_steps = max(1, int(args.total_bytes // step_bytes))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup = min(args.warmup_steps, max(1, total_steps // 10))
    decay_start = int(total_steps * (1.0 - args.decay_frac))
    print(
        f"[schedule] step_bytes={step_bytes:,} ({step_bytes/1e6:.2f} MB = micro {args.micro_bs}x{args.seq_bytes} x accum {accum}), "
        f"total_steps={total_steps:,} ({total_steps*step_bytes/1e9:.2f} GB ~ {total_steps*step_bytes/3.91e9:.2f}B BPE-tok), "
        f"warmup={warmup}, decay_start={decay_start}",
        flush=True,
    )

    router_ctrl = AuxLossFreeRouterController(model.backbone, gamma=args.aux_bias_gamma)
    muon_p, adam_d, adam_nd = split_params_for_muon(model)
    opt = MuonWithAuxAdamW(
        muon_p, adam_d, adam_nd,
        lr=args.lr, adam_lr_scale=args.adam_lr_scale, weight_decay=args.wd,
        muon_momentum_bf16=True, compile_ns=(args.compile and dev == "cuda"),
        split_gate_up=(not args.no_split_gate_up),
        ns_mode=args.ns_mode,
        use_syrk=True,
    )
    sr_accum: Optional[SRGradAccumulator] = (
        SRGradAccumulator(model, seed=args.seed + 7919)
        if (args.sr_grad_accum and dtype == torch.bfloat16 and accum > 1)
        else None
    )
    print(
        f"[opt] Batched Muon({args.ns_mode}, split_gu={not args.no_split_gate_up}, sr_accum={sr_accum is not None})+ForeachAdamW: "
        f"muon={sum(p.numel() for p in muon_p)/1e6:.1f}M, "
        f"adam_decay={sum(p.numel() for p in adam_d)/1e6:.2f}M, "
        f"adam_nodecay={sum(p.numel() for p in adam_nd)/1e6:.2f}M",
        flush=True,
    )

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    with open(os.path.join(args.out, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    start_step = 0
    bytes_seen = 0
    src_tokens_seen = 0
    resume_dir = args.resume
    if resume_dir == "auto":
        cand = os.path.join(args.out, "latest")
        resume_dir = cand if os.path.exists(os.path.join(cand, "state.pt")) else None
    if resume_dir and os.path.exists(os.path.join(resume_dir, "state.pt")):
        print(f"[resume] Loading checkpoint from {resume_dir} ...", flush=True)
        sd = torch.load(os.path.join(resume_dir, "model.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        st = torch.load(os.path.join(resume_dir, "state.pt"), map_location="cpu", weights_only=False)
        start_step = int(st["step"])
        bytes_seen = int(st["bytes_seen"])
        src_tokens_seen = int(st.get("src_tokens_seen", 0))
        opt.load_state_dict(st["opt"])
        router_ctrl.load_state_dict(st["router_ctrl"])
        train_ds.load_state_dict(st["dataset"])
        print(f"[resume] Resumed at step={start_step:,}, bytes_seen={bytes_seen/1e9:.3f} GB", flush=True)

    # Set WSD decay weights BEFORE starting prefetcher if resuming in decay phase (P0-6.2)!
    switched_decay = False
    if start_step >= decay_start and args.decay_frac > 0:
        train_ds.set_weights(REFINED_WEIGHTS_DECAY)
        switched_decay = True

    if args.compile and dev == "cuda":
        print(f"[compile] Compiling hot paths (mode={args.compile_mode}) ...", flush=True)
        model.compile_hot_paths(mode=args.compile_mode)

    prefetcher = AsyncPinnedBytePrefetcher(
        train_ds, args.micro_bs, prefetch=4, pin=(dev == "cuda"), precompute_doc_cu=cfg.isolate_docs
    )
    metrics_path = os.path.join(args.out, "metrics.jsonl")

    t_run_start = time.perf_counter()
    t_win_start = None
    win_bytes = 0
    win_src_toks = 0
    win_steps = 0
    next_step = start_step

    model.train()
    try:
        for step in range(start_step, total_steps):
            if args.max_minutes > 0 and (time.perf_counter() - t_run_start) >= args.max_minutes * 60.0:
                print(f"[limit] Reached max_minutes={args.max_minutes:.1f}m at step={step}.", flush=True)
                break

            if (not switched_decay) and step >= decay_start and args.decay_frac > 0:
                print(f"[wsd] Switching to refined WSD Decay dataset weights at step {step}", flush=True)
                prefetcher.set_weights(REFINED_WEIGHTS_DECAY)
                switched_decay = True

            lr, decay_factor = lr_wsd_schedule(step, total_steps, warmup, decay_start, args.lr, args.min_lr_ratio)
            for pg in opt.param_groups:
                pg["lr"] = lr
            if base_jepa_weight > 0.0:
                cfg.jepa_weight = base_jepa_weight * (0.2 + 0.8 * decay_factor)

            t_step0 = time.perf_counter()
            if sr_accum is not None:
                sr_accum.zero_grad()
            else:
                opt.zero_grad(set_to_none=True)

            # Pure 0-D GPU scalar accumulators — ZERO mid-step .item() syncs (P1-1.2)!
            ce_gpu = torch.zeros((), device=dev, dtype=torch.float32)
            rat_gpu = torch.zeros((), device=dev, dtype=torch.float32)
            bpc_sum = 0.0
            bpc0_sum = 0.0
            bpc1_sum = 0.0
            step_src_toks = 0

            for _ in range(accum):
                batch_u8, stoks = prefetcher.next_batch()
                doc_cu_host = prefetcher.last_doc_cu
                step_src_toks += stoks
                batch_dev = batch_u8.to(device=dev, non_blocking=True)
                doc_cu_dev = doc_cu_host.to(device=dev, non_blocking=True) if doc_cu_host is not None else None
                out = model(
                    batch_dev[:, :-1],
                    targets=batch_dev[:, 1:],
                    compute_aux=True,
                    use_compiled_ce=(args.compile and dev == "cuda"),
                    has_pad=False,
                    doc_cu0=doc_cu_dev,
                )
                (out["loss"] / accum).backward()
                ce_gpu.add_(out["ce"].detach())
                rat_gpu.add_(out["ratio_loss"].detach())
                bpc_sum += float(out["bpc"])
                bpc0_sum += float(out["bpc0"])
                bpc1_sum += float(out["bpc1"])

            if sr_accum is not None:
                sr_accum.finalize_to_grads()
            grad_norm, clip_scale = compute_grad_norm_and_scale(model.parameters(), args.grad_clip)
            opt.step(grad_scale=clip_scale)
            moe_stat = router_ctrl.step(decay_factor=decay_factor)

            bytes_seen += step_bytes
            src_tokens_seen += step_src_toks
            next_step = step + 1

            if step == start_step:
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_win_start = time.perf_counter()
                win_bytes = 0
                win_src_toks = 0
                win_steps = 0
                compile_s = t_win_start - t_step0
                print(
                    f"[warmup] Step {next_step} (incl. compile/JIT) finished in {compile_s:.1f}s | "
                    f"bpb={(ce_gpu.item()/accum)/math.log(2):.4f} bpc={bpc_sum/accum:.2f} "
                    f"gn={float(grad_norm):.2f}",
                    flush=True,
                )
            else:
                win_bytes += step_bytes
                win_src_toks += step_src_toks
                win_steps += 1

            if (next_step % args.log_every == 0 or next_step == total_steps) and win_steps > 0:
                if dev == "cuda":
                    torch.cuda.synchronize()
                dt = max(time.perf_counter() - t_win_start, 1e-6)
                kb_s = (win_bytes / 1024.0) / dt
                bpe_tok_s = win_src_toks / dt
                btok_day = (bpe_tok_s * 86400.0) / 1e9
                ce_avg = ce_gpu.item() / accum
                rat_avg = rat_gpu.item() / accum
                bpb = ce_avg / math.log(2.0)
                bpc = bpc_sum / accum
                gn_val = float(grad_norm.item())
                vram = (torch.cuda.max_memory_allocated() / 1e9) if dev == "cuda" else 0.0
                eta_d = max(0.0, (args.total_bytes - bytes_seen) / max(win_bytes / dt, 1.0) / 86400.0)
                rec = {
                    "step": next_step,
                    "bytes_seen": bytes_seen,
                    "src_tokens_seen": src_tokens_seen,
                    "bpb": round(bpb, 4),
                    "ce": round(ce_avg, 4),
                    "ratio_loss": round(rat_avg, 4),
                    "bpc": round(bpc, 2),
                    "bpc0": round(bpc0_sum / accum, 2),
                    "bpc1": round(bpc1_sum / accum, 2),
                    "kb_s": round(kb_s, 1),
                    "bpe_tok_s": round(bpe_tok_s, 0),
                    "btok_day": round(btok_day, 2),
                    "lr": lr,
                    "gnorm": round(gn_val, 3),
                    "vram_gb": round(vram, 1),
                    **moe_stat,
                }
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                bpc_str = f"{bpc:.2f} ({bpc0_sum/accum:.2f}x{bpc1_sum/accum:.2f})" if cfg.stages == 2 else f"{bpc:.2f}"
                print(
                    f"step {next_step:6d}/{total_steps} | {bytes_seen/1e9:6.3f}GB ({src_tokens_seen/1e9:5.2f}B tok) | "
                    f"BPB={bpb:.4f} rat={rat_avg:.3f} B/chk={bpc_str} | "
                    f"{kb_s:6.1f} KB/s ({bpe_tok_s/1e3:5.1f}k tok/s = {btok_day:.2f}B/d, ETA {eta_d:.1f}d) | "
                    f"lr={lr:.2e} gn={gn_val:.2f} moe={moe_stat['moe_max_load']:.2f}x/d{moe_stat['moe_dead']} "
                    f"VRAM={vram:.1f}GB",
                    flush=True,
                )
                t_win_start = time.perf_counter()
                win_bytes = 0
                win_src_toks = 0
                win_steps = 0

            if val_suite is not None and args.eval_every > 0 and (next_step % args.eval_every == 0):
                ev_t0 = time.perf_counter()
                # Swap to eager for eval when FP8 or MoD is active (avoids eval-only recompiles / data-dependent MoD eval shapes)
                bb_eval_mod = model.backbone._orig_mod if hasattr(model.backbone, "_orig_mod") else model.backbone
                need_eager_eval = bool(cfg.use_fp8 or bb_eval_mod.n_mod_layers > 0)
                if need_eager_eval:
                    model._swap_eager(True)
                try:
                    ev = val_suite.evaluate(
                        model, device=dev, batch_size=min(args.micro_bs, 16),
                        max_windows_per_domain=args.eval_windows,
                    )
                finally:
                    if need_eager_eval:
                        model._swap_eager(False)
                jbl = {}
                if args.jblimp_every > 0 and (next_step % args.jblimp_every == 0) and args.jblimp_path and os.path.exists(args.jblimp_path):
                    model._swap_eager(True)
                    try:
                        jbl = evaluate_jblimp_bytes(model, args.jblimp_path, device=dev, batch_size=32)
                    finally:
                        model._swap_eager(False)
                ov = ev.get("_overall", {})
                jbl_str = f"JBLiMP={jbl['acc']:.2%}" if jbl else ""
                print(
                    f"[eval@{next_step}] AVG={ov.get('bpb', 0):.4f} JA={ov.get('ja_bpb', 0):.4f} "
                    f"EN={ov.get('en_bpb', 0):.4f} CODE={ov.get('code_bpb', 0):.4f} "
                    f"{jbl_str} ({time.perf_counter()-ev_t0:.1f}s)",
                    flush=True,
                )
                for p_txt in SAMPLE_PROMPTS[:2]:
                    gen = model.generate_text(
                        p_txt, max_new_bytes=96, temperature=0.8, use_cache=True, speculative_k=args.speculative_k
                    )
                    print(f"  [gen] {p_txt!r} -> {gen!r}", flush=True)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"eval_step": next_step, "val": ev, "jblimp": jbl}, ensure_ascii=False) + "\n")
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_win_start = time.perf_counter()
                win_bytes = 0
                win_src_toks = 0
                win_steps = 0

            if args.save_every > 0 and (next_step % args.save_every == 0):
                save_checkpoint(args.out, "latest", model, opt, router_ctrl, prefetcher, next_step, bytes_seen, src_tokens_seen, cfg)
                if args.milestone_every > 0 and (next_step % args.milestone_every == 0):
                    save_checkpoint(
                        args.out, f"step_{next_step:07d}", model, opt, router_ctrl, prefetcher,
                        next_step, bytes_seen, src_tokens_seen, cfg, weights_only=True,
                    )
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_win_start = time.perf_counter()
                win_bytes = 0
                win_src_toks = 0
                win_steps = 0

        save_checkpoint(args.out, "latest", model, opt, router_ctrl, prefetcher, next_step, bytes_seen, src_tokens_seen, cfg)
        if val_suite is not None:
            bb_eval_mod = model.backbone._orig_mod if hasattr(model.backbone, "_orig_mod") else model.backbone
            need_eager_eval = bool(cfg.use_fp8 or bb_eval_mod.n_mod_layers > 0)
            if need_eager_eval:
                model._swap_eager(True)
            try:
                ev = val_suite.evaluate(model, device=dev, batch_size=min(args.micro_bs, 16), max_windows_per_domain=args.eval_windows)
            finally:
                if need_eager_eval:
                    model._swap_eager(False)
            ov = ev.get("_overall", {})
            print(f"[final_eval] AVG={ov.get('bpb', 0):.4f} JA={ov.get('ja_bpb', 0):.4f} EN={ov.get('en_bpb', 0):.4f} CODE={ov.get('code_bpb', 0):.4f}", flush=True)
    finally:
        if sr_accum is not None:
            sr_accum.remove()
        prefetcher.close()


if __name__ == "__main__":
    main()
