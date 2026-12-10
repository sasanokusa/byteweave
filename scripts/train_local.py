"""Resumable Local Single-GPU ByteWeave V6 Trainer (Windows & Linux Safe).

Features:
- Full ByteWeave V6 stack: 2-Stage H-Net + 3:1 GDN/FullAttn + Sparse MoE + Selective MoD (11/16)
  + Action-Conditioned JEPA + Split-GateUp SYRK-NS4 Muon + BF16 SRGradAccumulator.
- Zero-disk-overhead background shard prefetcher: reads packed uint8 shards (converting legacy
  0xFE pad / 0xFFx3 EOS on-the-fly in RAM to pure UTF-8 + EOS_BYTE=0x1E) with pinned memory
  and precomputed sub-document `cu0` arrays for zero I/O or CPU stalls.
- Exact time-based 72-hour WSD schedule (Warmup -> Stable -> 15% Cosine Decay + Anneal shards),
  tracking active training seconds across arbitrary Pause / Resume sessions.
- Atomic Pause/Resume via `control.json` & `status.json` (integrates with `scripts/control_panel.py`),
  Windows `WinError 5` retry-safe atomic replacement, single-instance PID guard, and live
  held-out EN/JA BPB evaluation + 3-tier multi-rate cached generation samples.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from byteweave.dataset import EOS_BYTE, build_subdoc_cu_seqlens
from byteweave.modeling import (
    AuxLossFreeRouterController,
    ByteWeaveConfig,
    ByteWeaveForCausalLM,
)
from byteweave.muon import (
    MuonWithAuxAdamW,
    SRGradAccumulator,
    compute_grad_norm_and_scale,
    split_params_for_muon,
)

SAMPLE_PROMPTS = [
    ("JA", "人工知能と人間の関係について考えると、"),
    ("EN", "The key advantage of tokenizer-free language models is"),
    ("CODE", "def fibonacci(n: int) -> list[int]:\n    \"\"\"Return the first n Fibonacci numbers.\"\"\"\n"),
]


# ======================================================================================
# Windows-Safe Atomic File I/O, Logging & Single-Instance Guard
# ======================================================================================

def atomic_replace_retry(src: Path, dst: Path, retries: int = 12) -> None:
    for i in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(0.05 * (i + 1))


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    atomic_replace_retry(tmp, path)


def atomic_torch_save(obj: dict, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    atomic_replace_retry(tmp, dst)


def is_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0 or pid == os.getpid():
        return False
    if os.name != "nt":
        try:
            os.kill(int(pid), 0)
            return True
        except OSError:
            return False
    try:
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259
    except Exception:
        return False


class _TeeStream:
    def __init__(self, log_file, orig_stream):
        self._f = log_file
        self._orig = orig_stream

    def write(self, s: str):
        try:
            self._f.write(s)
            self._f.flush()
        except Exception:
            pass
        if self._orig is not None:
            try:
                self._orig.write(s)
                self._orig.flush()
            except Exception:
                pass
        return len(s)

    def flush(self):
        try:
            self._f.flush()
        except Exception:
            pass
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass


def setup_logging(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "stdout.log", "a", encoding="utf-8", buffering=1)
    if os.environ.get("BYTEWEAVE_INTERNAL_LOG") == "1":
        sys.stdout = _TeeStream(log_f, None)
        sys.stderr = _TeeStream(log_f, None)
    else:
        sys.stdout = _TeeStream(log_f, sys.stdout)
        sys.stderr = _TeeStream(log_f, sys.stderr)
    return log_f


# ======================================================================================
# 16GB-Class ByteWeave V6 Presets
# ======================================================================================

def build_preset_config(preset: str, sac_local_shells: Optional[bool] = None) -> Tuple[ByteWeaveConfig, str]:
    common = dict(
        stages=2,
        target_bpc0=3.0, max_chunk0=12,
        target_bpc1=3.2, max_chunk1=12,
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
    if preset == "0.9b-v6-16gb":
        cfg = ByteWeaveConfig(
            d0=256, n_enc0=1, n_dec0=2, swa_win0=128,
            d1=512, n_enc1=1, n_dec1=1, swa_win1=256,
            d_model=1024, n_layers=16, full_attn_interval=4,
            n_attn_heads=8, n_kv_heads=2, head_dim=128,
            gdn_nk=4, gdn_nv=8, gdn_kd=128, gdn_vd=128,
            n_experts=32, top_k=2, moe_inter=512, shared_inter=384,
            sac_local_shells=False if sac_local_shells is None else sac_local_shells,
            **common,
        )
        label = "ByteWeave-V6-0.91B-A154M (32E)"
    elif preset == "0.8b-v6-64e-16gb":
        cfg = ByteWeaveConfig(
            d0=256, n_enc0=1, n_dec0=2, swa_win0=128,
            d1=384, n_enc1=1, n_dec1=1, swa_win1=256,
            d_model=768, n_layers=16, full_attn_interval=4,
            n_attn_heads=6, n_kv_heads=2, head_dim=128,
            gdn_nk=3, gdn_nv=6, gdn_kd=128, gdn_vd=128,
            n_experts=64, top_k=2, moe_inter=320, shared_inter=256,
            sac_local_shells=False if sac_local_shells is None else sac_local_shells,
            **common,
        )
        label = "ByteWeave-V6-0.82B-A86M (64E)"
    elif preset == "0.9b-v6-64e-16gb":
        cfg = ByteWeaveConfig(
            d0=256, n_enc0=1, n_dec0=2, swa_win0=128,
            d1=512, n_enc1=1, n_dec1=1, swa_win1=256,
            d_model=1024, n_layers=16, full_attn_interval=4,
            n_attn_heads=8, n_kv_heads=2, head_dim=128,
            gdn_nk=4, gdn_nv=8, gdn_kd=128, gdn_vd=128,
            n_experts=64, top_k=2, moe_inter=256, shared_inter=384,
            sac_local_shells=False if sac_local_shells is None else sac_local_shells,
            **common,
        )
        label = "ByteWeave-V6-0.91B-A129M (64E)"
    else:
        raise ValueError(f"Unknown preset: {preset}")
    return cfg, label


def count_model_params(cfg: ByteWeaveConfig, model: ByteWeaveForCausalLM) -> Tuple[int, int]:
    tot = sum(p.numel() for p in model.parameters())
    expert_p = sum(
        p.numel() for n, p in model.named_parameters()
        if p.ndim == 3 and ("gate_up_proj" in n or "down_proj" in n)
    )
    active = int((tot - expert_p) + expert_p * (cfg.top_k / max(cfg.n_experts, 1)))
    return tot, active


def clean_state_dict(sd: dict) -> dict:
    return {k.replace("._orig_mod.", "."): v.detach().cpu() for k, v in sd.items()}


# ======================================================================================
# Zero-Disk-Overhead Background Packed UTF-8 Shard Prefetcher
# ======================================================================================

def clean_packed_shard_bytes(raw: np.ndarray, pad_src: int, eos_src: int) -> np.ndarray:
    """Vectorized in-RAM conversion from RGB-packed uint8 shard (0xFE pad, 0xFFx3 EOS) to UTF-8 + EOS_BYTE."""
    if raw.size == 0:
        return raw
    prev_eos = np.empty(raw.shape[0], dtype=np.bool_)
    prev_eos[0] = False
    prev_eos[1:] = raw[:-1] == eos_src
    keep = (raw != pad_src) & ~((raw == eos_src) & prev_eos)
    clean = raw[keep].copy()
    clean[clean == eos_src] = EOS_BYTE
    return clean


class PackedUTF8StreamPrefetcher:
    """Background pinned-memory streamer over packed binary shards with exact resumable cursor."""

    def __init__(
        self,
        data_dir: Path,
        micro_bs: int,
        seq_bytes: int,
        seed: int = 42,
        pin_memory: bool = True,
        precompute_doc_cu: bool = True,
        prefetch_batches: int = 4,
        init_state: Optional[dict] = None,
    ):
        self.data_dir = Path(data_dir)
        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"manifest.json not found in {self.data_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.pad_src = int(manifest.get("pad_byte", 254))
        self.eos_src = int(manifest.get("eos_byte", 255))

        def _resolve(entries: list) -> List[Path]:
            paths = []
            for e in entries:
                p = Path(e["path"])
                if not p.exists():
                    p = self.data_dir / p.name
                if p.exists():
                    paths.append(p)
            return paths

        self.train_shards = _resolve(manifest["train"]["shards"])
        self.anneal_shards = _resolve(manifest.get("anneal", {}).get("shards", []))
        if not self.train_shards:
            raise RuntimeError(f"No train shards found in {self.data_dir}")
        if not self.anneal_shards:
            self.anneal_shards = list(self.train_shards[-min(8, len(self.train_shards)):])

        self.micro_bs = int(micro_bs)
        self.seq_bytes = int(seq_bytes)
        self.seed = int(seed)
        self.pin_memory = bool(pin_memory)
        self.precompute_doc_cu = bool(precompute_doc_cu)

        st = init_state or {}
        self._phase = str(st.get("phase", "train"))
        self._epoch = int(st.get("epoch", 0))
        self._shard_pos = int(st.get("shard_pos", 0))
        self._byte_offset = int(st.get("byte_offset", 0))
        self.committed_state = {
            "phase": self._phase,
            "epoch": self._epoch,
            "shard_pos": self._shard_pos,
            "byte_offset": self._byte_offset,
        }

        self._q: queue.Queue = queue.Queue(maxsize=max(2, prefetch_batches))
        self._stop = threading.Event()
        self._switch_lock = threading.Lock()
        self._pending_phase: Optional[str] = None
        self._thread = threading.Thread(target=self._worker, daemon=True, name="byteweave-prefetch")
        self._thread.start()

    def _ordered_shards(self, phase: str, epoch: int) -> List[Path]:
        shards = self.anneal_shards if phase == "anneal" else self.train_shards
        if epoch == 0:
            return list(shards)
        rng = np.random.default_rng(self.seed + 10007 * epoch + (97 if phase == "anneal" else 0))
        idx = rng.permutation(len(shards))
        return [shards[int(i)] for i in idx]

    def switch_phase(self, new_phase: str) -> None:
        if new_phase not in ("train", "anneal"):
            return
        with self._switch_lock:
            self._pending_phase = new_phase

    def _load_clean_shard(self, path: Path) -> np.ndarray:
        raw = np.fromfile(path, dtype=np.uint8)
        return clean_packed_shard_bytes(raw, self.pad_src, self.eos_src)

    def _worker(self) -> None:
        try:
            phase = self._phase
            epoch = self._epoch
            shard_pos = self._shard_pos
            byte_off = self._byte_offset
            stride = self.seq_bytes + 1
            batch_bytes = self.micro_bs * stride

            shards = self._ordered_shards(phase, epoch)
            if shard_pos >= len(shards):
                shard_pos = 0
                byte_off = 0
            buf = self._load_clean_shard(shards[shard_pos])
            if byte_off >= len(buf):
                byte_off = 0

            while not self._stop.is_set():
                with self._switch_lock:
                    if self._pending_phase is not None and self._pending_phase != phase:
                        phase = self._pending_phase
                        self._pending_phase = None
                        epoch = 0
                        shard_pos = 0
                        byte_off = 0
                        shards = self._ordered_shards(phase, epoch)
                        buf = self._load_clean_shard(shards[shard_pos])

                # Ensure we have enough bytes for one micro-batch; stitch across shard boundary cleanly
                if byte_off + batch_bytes > len(buf):
                    rem = buf[byte_off:]
                    shard_pos += 1
                    if shard_pos >= len(shards):
                        epoch += 1
                        shard_pos = 0
                        shards = self._ordered_shards(phase, epoch)
                    nxt = self._load_clean_shard(shards[shard_pos])
                    if rem.size > 0:
                        buf = np.concatenate([rem, nxt])
                        byte_off = 0
                    else:
                        buf = nxt
                        byte_off = 0
                    if len(buf) < batch_bytes:
                        continue

                chunk = buf[byte_off : byte_off + batch_bytes]
                byte_off += batch_bytes
                arr = chunk.reshape(self.micro_bs, stride)
                xy = torch.from_numpy(arr.copy())
                cu0 = None
                if self.precompute_doc_cu:
                    cu0 = build_subdoc_cu_seqlens(xy[:, :-1].to(torch.long), eos_byte=EOS_BYTE)
                if self.pin_memory:
                    xy = xy.pin_memory()
                    if cu0 is not None:
                        cu0 = cu0.pin_memory()

                cursor = {
                    "phase": phase,
                    "epoch": epoch,
                    "shard_pos": shard_pos,
                    "byte_offset": byte_off,
                }
                while not self._stop.is_set():
                    try:
                        self._q.put((xy, cu0, cursor), timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            self._q.put(("__ERROR__", exc, None))

    def next_batch(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        xy, cu0, cursor = self._q.get()
        if isinstance(xy, str) and xy == "__ERROR__":
            raise RuntimeError(f"Prefetch worker failed: {cu0}") from cu0
        self.committed_state = cursor
        return xy, cu0

    def state_dict(self) -> dict:
        return dict(self.committed_state)

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=3.0)


# ======================================================================================
# Fixed Held-Out EN/JA Validation Suite (Direct Apples-to-Apples BPB)
# ======================================================================================

class LocalBilingualValSuite:
    def __init__(self, data_dir: Path, seq_bytes: int = 4096, max_windows: int = 32):
        self.seq_bytes = int(seq_bytes)
        self.domains: Dict[str, torch.Tensor] = {}
        for name, fname in [("en", "val_en_docs.jsonl"), ("ja", "val_ja_docs.jsonl")]:
            p = Path(data_dir) / fname
            if not p.exists():
                continue
            buf = bytearray()
            need = (max_windows * (self.seq_bytes + 1)) + 8192
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        txt = json.loads(line).get("text", "")
                    except Exception:
                        continue
                    if not txt:
                        continue
                    if buf:
                        buf.append(EOS_BYTE)
                    buf.extend(txt.encode("utf-8", errors="ignore"))
                    if len(buf) >= need:
                        break
            stride = self.seq_bytes + 1
            n_win = min(max_windows, len(buf) // stride)
            if n_win > 0:
                arr = np.frombuffer(memoryview(buf)[: n_win * stride], dtype=np.uint8).reshape(n_win, stride).copy()
                self.domains[name] = torch.from_numpy(arr)

    @torch.no_grad()
    def evaluate(self, model: ByteWeaveForCausalLM, device: str, batch_size: int = 8) -> Dict[str, float]:
        was_training = model.training
        model.eval()
        res: Dict[str, float] = {}
        try:
            for name, wins in self.domains.items():
                total_ce = 0.0
                total_toks = 0
                n = wins.size(0)
                for i in range(0, n, batch_size):
                    xy = wins[i : i + batch_size].to(device=device, dtype=torch.long, non_blocking=True)
                    x, y = xy[:, :-1], xy[:, 1:]
                    out = model(x, targets=y, compute_aux=False, use_compiled_ce=False)
                    cnt = y.numel()
                    total_ce += float(out["ce"].item()) * cnt
                    total_toks += cnt
                res[f"{name}_bpb"] = (total_ce / max(total_toks, 1)) / math.log(2.0)
            vals = [v for k, v in res.items() if k.endswith("_bpb")]
            res["avg_bpb"] = sum(vals) / max(len(vals), 1)
        finally:
            if was_training:
                model.train()
        return res


# ======================================================================================
# Time-Based WSD Schedule
# ======================================================================================

def wsd_time_schedule(
    step: int,
    elapsed_sec: float,
    target_sec: float,
    warmup_steps: int,
    decay_frac: float,
    max_lr: float,
    min_lr_ratio: float,
) -> Tuple[float, float, str]:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(warmup_steps, 1)), 1.0, "warmup"
    decay_start_sec = target_sec * (1.0 - decay_frac)
    if elapsed_sec < decay_start_sec or decay_frac <= 0.0:
        return max_lr, 1.0, "stable"
    prog = min(1.0, max(0.0, (elapsed_sec - decay_start_sec) / max(target_sec - decay_start_sec, 1.0)))
    cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
    lr = max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_f)
    return lr, 1.0 - prog, "anneal_decay"


# ======================================================================================
# Main Training Loop
# ======================================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--preset",
        choices=["0.9b-v6-16gb", "0.8b-v6-64e-16gb", "0.9b-v6-64e-16gb"],
        default="0.9b-v6-16gb",
    )
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sac_local_shells", action="store_true")
    ap.add_argument("--no_sac_local_shells", action="store_true")

    ap.add_argument("--target_hours", type=float, default=72.0)
    ap.add_argument("--seq_bytes", type=int, default=4096)
    ap.add_argument("--micro_bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=16)  # 8 * 4096 * 16 = 524,288 B/step (~134K BPE tok)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--adam_lr_scale", type=float, default=0.6)
    ap.add_argument("--min_lr_ratio", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--warmup_steps", type=int, default=250)
    ap.add_argument("--decay_frac", type=float, default=0.15)
    ap.add_argument("--aux_bias_gamma", type=float, default=1.5e-2)

    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--eval_every", type=int, default=150)
    ap.add_argument("--eval_windows", type=int, default=32)
    ap.add_argument("--save_every_min", type=float, default=20.0)
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = setup_logging(out_dir)

    # Single-instance guard
    status_path = out_dir / "status.json"
    control_path = out_dir / "control.json"
    run_cfg_path = out_dir / "run_config.json"
    resume_ckpt_path = out_dir / "checkpoint_resume.pt"
    best_ckpt_path = out_dir / "checkpoint_best.pt"
    metrics_path = out_dir / "metrics.jsonl"

    if status_path.exists():
        try:
            old_st = json.loads(status_path.read_text(encoding="utf-8"))
            if is_pid_alive(old_st.get("pid")):
                print(f"[guard] Another trainer instance is already running (PID {old_st['pid']}). Exiting.", flush=True)
                return
        except Exception:
            pass

    # If resuming without CLI overrides, restore original run_config.json settings
    saved_run_cfg = {}
    if args.resume and run_cfg_path.exists():
        try:
            saved_run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            saved_run_cfg = {}

    if saved_run_cfg:
        preset = saved_run_cfg.get("preset", args.preset)
        data_dir = Path(saved_run_cfg.get("data_dir", args.data_dir))
        seq_bytes = int(saved_run_cfg.get("seq_bytes", args.seq_bytes))
        micro_bs = int(saved_run_cfg.get("micro_bs", args.micro_bs))
        grad_accum = int(saved_run_cfg.get("grad_accum", args.grad_accum))
        target_hours = float(saved_run_cfg.get("target_hours", args.target_hours))
        cfg = ByteWeaveConfig.from_dict(saved_run_cfg["model_config"])
        model_label = saved_run_cfg.get("model_label", f"ByteWeave-V6 ({preset})")
        lr_max = float(saved_run_cfg.get("lr", args.lr))
        adam_lr_scale = float(saved_run_cfg.get("adam_lr_scale", args.adam_lr_scale))
        min_lr_ratio = float(saved_run_cfg.get("min_lr_ratio", args.min_lr_ratio))
        wd = float(saved_run_cfg.get("wd", args.wd))
        grad_clip = float(saved_run_cfg.get("grad_clip", args.grad_clip))
        warmup_steps = int(saved_run_cfg.get("warmup_steps", args.warmup_steps))
        decay_frac = float(saved_run_cfg.get("decay_frac", args.decay_frac))
        aux_bias_gamma = float(saved_run_cfg.get("aux_bias_gamma", args.aux_bias_gamma))
        seed = int(saved_run_cfg.get("seed", args.seed))
    else:
        preset = args.preset
        data_dir = Path(args.data_dir)
        seq_bytes = args.seq_bytes
        micro_bs = args.micro_bs
        grad_accum = args.grad_accum
        target_hours = args.target_hours
        sac_flag = True if args.sac_local_shells else (False if args.no_sac_local_shells else None)
        cfg, model_label = build_preset_config(preset, sac_local_shells=sac_flag)
        lr_max = args.lr
        adam_lr_scale = args.adam_lr_scale
        min_lr_ratio = args.min_lr_ratio
        wd = args.wd
        grad_clip = args.grad_clip
        warmup_steps = args.warmup_steps
        decay_frac = args.decay_frac
        aux_bias_gamma = args.aux_bias_gamma
        seed = args.seed

    base_jepa_weight = float(cfg.jepa_weight)
    target_sec = target_hours * 3600.0
    step_bytes = micro_bs * seq_bytes * grad_accum

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch._dynamo.config.cache_size_limit = 64

    status: dict = {
        "state": "starting",
        "pid": os.getpid(),
        "launch_pid": None,
        "model_label": model_label,
        "preset": preset,
        "step": 0,
        "elapsed_hours": 0.0,
        "target_hours": target_hours,
        "phase": "warmup",
        "bytes_seen": 0,
        "train_bpb": None,
        "val_en_bpb": None,
        "val_ja_bpb": None,
        "val_avg_bpb": None,
        "best_val_bpb": None,
        "kb_s": 0.0,
        "bpe_tok_s": 0.0,
        "bpc": 0.0,
        "moe_entropy": 0.0,
        "moe_dead": 0,
        "updated_at": datetime.now().isoformat(),
    }
    atomic_write_json(status_path, status)
    if not control_path.exists():
        atomic_write_json(control_path, {"command": "run", "updated_at": datetime.now().isoformat()})

    print(f"=== ByteWeave V6 Local Trainer Starting (PID={os.getpid()}) ===", flush=True)
    model = ByteWeaveForCausalLM(cfg).to(device=dev, dtype=dtype)
    tot_p, act_p = count_model_params(cfg, model)
    print(
        f"[model] {model_label} | total={tot_p/1e6:.1f}M active={act_p/1e6:.1f}M | "
        f"d0={cfg.d0}({cfg.n_enc0}+{cfg.n_dec0}L) d1={cfg.d1}({cfg.n_enc1}+{cfg.n_dec1}L) "
        f"d_bb={cfg.d_model}x{cfg.n_layers}L hd={cfg.head_dim} {cfg.n_experts}E Top-{cfg.top_k} "
        f"SAC={cfg.sac_local_shells} MoD={cfg.mod_capacity:.4f}",
        flush=True,
    )
    print(
        f"[batch] micro_bs={micro_bs} x seq_bytes={seq_bytes} x grad_accum={grad_accum} = "
        f"{step_bytes:,} B/step ({step_bytes/1024:.0f} KB ~ {step_bytes/3.92e3:.1f}k BPE-tok/step) | "
        f"target={target_hours:.1f}h",
        flush=True,
    )

    router_ctrl = AuxLossFreeRouterController(model.backbone, gamma=aux_bias_gamma)
    muon_p, adam_d, adam_nd = split_params_for_muon(model)
    use_compile = (not args.no_compile) and (dev == "cuda")
    opt = MuonWithAuxAdamW(
        muon_p, adam_d, adam_nd,
        lr=lr_max, adam_lr_scale=adam_lr_scale, weight_decay=wd,
        muon_momentum_bf16=True, compile_ns=use_compile,
        split_gate_up=True, ns_mode="cheb4_l8", use_syrk=True,
    )
    sr_accum: Optional[SRGradAccumulator] = (
        SRGradAccumulator(model, seed=seed + 7919)
        if (dtype == torch.bfloat16 and grad_accum > 1)
        else None
    )

    step = 0
    elapsed_sec = 0.0
    bytes_seen = 0
    best_val_bpb: Optional[float] = None
    data_state: Optional[dict] = None

    if args.resume and resume_ckpt_path.exists():
        print(f"[resume] Loading {resume_ckpt_path} ...", flush=True)
        ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        opt.load_state_dict(ckpt["opt"])
        router_ctrl.load_state_dict(ckpt["router_ctrl"])
        step = int(ckpt["step"])
        elapsed_sec = float(ckpt["elapsed_sec"])
        bytes_seen = int(ckpt["bytes_seen"])
        best_val_bpb = ckpt.get("best_val_bpb")
        data_state = ckpt.get("data_state")
        status["step"] = step
        status["elapsed_hours"] = round(elapsed_sec / 3600.0, 4)
        status["bytes_seen"] = bytes_seen
        status["best_val_bpb"] = best_val_bpb
        status["val_en_bpb"] = ckpt.get("val_en_bpb")
        status["val_ja_bpb"] = ckpt.get("val_ja_bpb")
        status["val_avg_bpb"] = ckpt.get("val_avg_bpb")
        del ckpt
        gc.collect()
        print(
            f"[resume] Restored step={step:,} | elapsed={elapsed_sec/3600:.2f}h/{target_hours:.1f}h | "
            f"bytes={bytes_seen/1e9:.3f}GB | best_bpb={best_val_bpb} | cursor={data_state}",
            flush=True,
        )

    # Save immutable run_config.json for future resumes
    atomic_write_json(
        run_cfg_path,
        {
            "preset": preset,
            "model_label": model_label,
            "data_dir": str(data_dir),
            "seq_bytes": seq_bytes,
            "micro_bs": micro_bs,
            "grad_accum": grad_accum,
            "target_hours": target_hours,
            "lr": lr_max,
            "adam_lr_scale": adam_lr_scale,
            "min_lr_ratio": min_lr_ratio,
            "wd": wd,
            "grad_clip": grad_clip,
            "warmup_steps": warmup_steps,
            "decay_frac": decay_frac,
            "aux_bias_gamma": aux_bias_gamma,
            "seed": seed,
            "total_params": tot_p,
            "active_params": act_p,
            "model_config": cfg.to_dict(),
        },
    )

    val_suite = LocalBilingualValSuite(data_dir, seq_bytes=seq_bytes, max_windows=args.eval_windows)
    print(f"[val] Loaded fixed validation windows: { {k: int(v.size(0)) for k, v in val_suite.domains.items()} }", flush=True)

    prefetcher = PackedUTF8StreamPrefetcher(
        data_dir=data_dir,
        micro_bs=micro_bs,
        seq_bytes=seq_bytes,
        seed=seed,
        pin_memory=(dev == "cuda"),
        precompute_doc_cu=cfg.isolate_docs,
        prefetch_batches=4,
        init_state=data_state,
    )
    print(
        f"[data] Streaming {len(prefetcher.train_shards)} train shards + {len(prefetcher.anneal_shards)} anneal shards "
        f"(phase={prefetcher.committed_state['phase']}, ep={prefetcher.committed_state['epoch']}, "
        f"shard={prefetcher.committed_state['shard_pos']})",
        flush=True,
    )

    if use_compile:
        status["state"] = "compiling"
        status["updated_at"] = datetime.now().isoformat()
        atomic_write_json(status_path, status)
        print("[compile] Calling model.compile_hot_paths(mode='default') ...", flush=True)
        model.compile_hot_paths(mode="default")

    def read_control_cmd() -> str:
        if not control_path.exists():
            return "run"
        try:
            return str(json.loads(control_path.read_text(encoding="utf-8-sig")).get("command", "run")).lower()
        except Exception:
            return "run"

    def save_resume_checkpoint(tag: str = "resume") -> None:
        if dev == "cuda":
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
        payload = {
            "step": step,
            "elapsed_sec": elapsed_sec,
            "bytes_seen": bytes_seen,
            "best_val_bpb": best_val_bpb,
            "val_en_bpb": status.get("val_en_bpb"),
            "val_ja_bpb": status.get("val_ja_bpb"),
            "val_avg_bpb": status.get("val_avg_bpb"),
            "model_config": cfg.to_dict(),
            "model": clean_state_dict(model.state_dict()),
            "opt": opt.state_dict(),
            "router_ctrl": router_ctrl.state_dict(),
            "data_state": prefetcher.state_dict(),
        }
        dst = resume_ckpt_path if tag == "resume" else (out_dir / f"checkpoint_{tag}.pt")
        atomic_torch_save(payload, dst)
        print(
            f"[save] Atomic checkpoint saved -> {dst.name} (step={step:,}, "
            f"{elapsed_sec/3600:.2f}h, {bytes_seen/1e9:.3f}GB)",
            flush=True,
        )

    def run_eval_and_samples(cur_step: int) -> None:
        nonlocal best_val_bpb
        t_ev0 = time.perf_counter()
        bb_mod = model.backbone._orig_mod if hasattr(model.backbone, "_orig_mod") else model.backbone
        need_eager = bool(cfg.use_fp8 or bb_mod.n_mod_layers > 0)
        if need_eager:
            model._swap_eager(True)
        try:
            ev = val_suite.evaluate(model, device=dev, batch_size=min(micro_bs, 8))
            samples = {}
            for tag, ptxt in SAMPLE_PROMPTS:
                gen = model.generate_text(
                    ptxt, max_new_bytes=96, temperature=0.8, use_cache=True, speculative_k=0
                )
                samples[tag] = gen
        finally:
            if need_eager:
                model._swap_eager(False)

        en_bpb = ev.get("en_bpb", 0.0)
        ja_bpb = ev.get("ja_bpb", 0.0)
        avg_bpb = ev.get("avg_bpb", 0.0)
        status["val_en_bpb"] = round(en_bpb, 4)
        status["val_ja_bpb"] = round(ja_bpb, 4)
        status["val_avg_bpb"] = round(avg_bpb, 4)

        is_best = best_val_bpb is None or avg_bpb < best_val_bpb
        if is_best:
            best_val_bpb = avg_bpb
            status["best_val_bpb"] = round(best_val_bpb, 4)
            atomic_torch_save(
                {
                    "step": cur_step,
                    "elapsed_sec": elapsed_sec,
                    "bytes_seen": bytes_seen,
                    "val_en_bpb": en_bpb,
                    "val_ja_bpb": ja_bpb,
                    "val_avg_bpb": avg_bpb,
                    "model_config": cfg.to_dict(),
                    "model": clean_state_dict(model.state_dict()),
                },
                best_ckpt_path,
            )

        dt_ev = time.perf_counter() - t_ev0
        star = " ★NEW BEST!" if is_best else ""
        print(
            f"[eval@{cur_step}] AVG={avg_bpb:.4f} EN={en_bpb:.4f} JA={ja_bpb:.4f} ({dt_ev:.1f}s){star}",
            flush=True,
        )
        for tag, ptxt in SAMPLE_PROMPTS:
            print(f"  [gen/{tag}] {ptxt!r} -> {samples[tag]!r}", flush=True)
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(
                json.dumps(
                    {
                        "eval_step": cur_step,
                        "elapsed_hours": round(elapsed_sec / 3600.0, 4),
                        "bytes_seen": bytes_seen,
                        "val_en_bpb": round(en_bpb, 4),
                        "val_ja_bpb": round(ja_bpb, 4),
                        "val_avg_bpb": round(avg_bpb, 4),
                        "best_val_bpb": round(best_val_bpb, 4) if best_val_bpb is not None else None,
                        "samples": samples,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    switched_anneal = prefetcher.committed_state.get("phase") == "anneal"
    last_save_t = time.perf_counter()
    win_start_t: Optional[float] = None
    win_bytes = 0
    win_steps = 0
    first_step_done = False

    model.train()
    try:
        while elapsed_sec < target_sec:
            cmd = read_control_cmd()
            if cmd == "pause":
                print(f"[control] Pause requested at step={step:,}. Saving checkpoint & freeing GPU...", flush=True)
                status["state"] = "pausing"
                status["updated_at"] = datetime.now().isoformat()
                atomic_write_json(status_path, status)
                save_resume_checkpoint("resume")
                status["state"] = "paused"
                status["pid"] = None
                status["updated_at"] = datetime.now().isoformat()
                atomic_write_json(status_path, status)
                print("[control] Paused cleanly. GPU VRAM released.", flush=True)
                return
            elif cmd == "save_now":
                print(f"[control] Manual save requested at step={step:,}.", flush=True)
                save_resume_checkpoint("resume")
                atomic_write_json(control_path, {"command": "run", "updated_at": datetime.now().isoformat()})
                last_save_t = time.perf_counter()
            elif cmd == "stop_and_eval":
                print(f"[control] Early finish requested at step={step:,}. Running final eval & save...", flush=True)
                run_eval_and_samples(step)
                save_resume_checkpoint("resume")
                save_resume_checkpoint("final")
                status["state"] = "completed"
                status["pid"] = None
                status["updated_at"] = datetime.now().isoformat()
                atomic_write_json(status_path, status)
                return

            lr, decay_factor, phase = wsd_time_schedule(
                step, elapsed_sec, target_sec, warmup_steps, decay_frac, lr_max, min_lr_ratio
            )
            if phase == "anneal_decay" and not switched_anneal:
                print(f"[wsd] Entering final {decay_frac*100:.0f}% Anneal+Decay phase at step={step:,} ({elapsed_sec/3600:.2f}h)", flush=True)
                prefetcher.switch_phase("anneal")
                switched_anneal = True

            for pg in opt.param_groups:
                pg["lr"] = lr
            if base_jepa_weight > 0.0:
                cfg.jepa_weight = base_jepa_weight * (0.2 + 0.8 * decay_factor)

            t_step0 = time.perf_counter()
            if sr_accum is not None:
                sr_accum.zero_grad()
            else:
                opt.zero_grad(set_to_none=True)

            ce_gpu = torch.zeros((), device=dev, dtype=torch.float32)
            rat_gpu = torch.zeros((), device=dev, dtype=torch.float32)
            bpc_sum = 0.0
            bpc0_sum = 0.0
            bpc1_sum = 0.0

            for _ in range(grad_accum):
                xy_cpu, cu0_cpu = prefetcher.next_batch()
                xy = xy_cpu.to(device=dev, dtype=torch.long, non_blocking=True)
                cu0 = cu0_cpu.to(device=dev, dtype=torch.int32, non_blocking=True) if cu0_cpu is not None else None
                out = model(xy[:, :-1], targets=xy[:, 1:], compute_aux=True, use_compiled_ce=True, doc_cu0=cu0)
                (out["loss"] / grad_accum).backward()
                ce_gpu = ce_gpu + out["ce"].detach().float()
                rat_gpu = rat_gpu + out["ratio_loss"].detach().float()
                bpc_sum += float(out.get("bpc", 0.0))
                bpc0_sum += float(out.get("bpc0", 0.0))
                bpc1_sum += float(out.get("bpc1", 0.0))

            if sr_accum is not None:
                sr_accum.finalize_to_grads()
            grad_norm, clip_scale = compute_grad_norm_and_scale(model.parameters(), grad_clip)
            opt.step(grad_scale=clip_scale)
            opt.zero_grad(set_to_none=True)
            moe_stat = router_ctrl.step(decay_factor=decay_factor)

            step += 1
            bytes_seen += step_bytes

            if not first_step_done:
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_now = time.perf_counter()
                compile_s = t_now - t_step0
                first_step_done = True
                win_start_t = t_now
                win_bytes = 0
                win_steps = 0
                tr_bpb = (ce_gpu.item() / grad_accum) / math.log(2.0)
                status.update(
                    {
                        "state": "running",
                        "step": step,
                        "phase": phase,
                        "bytes_seen": bytes_seen,
                        "train_bpb": round(tr_bpb, 4),
                        "bpc": round(bpc_sum / grad_accum, 2),
                        "moe_entropy": round(float(moe_stat.get("moe_entropy", 0.0)), 3),
                        "moe_dead": int(moe_stat.get("moe_dead", 0)),
                        "updated_at": datetime.now().isoformat(),
                    }
                )
                atomic_write_json(status_path, status)
                print(
                    f"[warmup] Step {step:,} (incl. compile/JIT) finished in {compile_s:.1f}s | "
                    f"BPB={tr_bpb:.4f} B/chk={bpc_sum/grad_accum:.2f} gn={float(grad_norm):.2f}",
                    flush=True,
                )
            else:
                dt_step = time.perf_counter() - t_step0
                elapsed_sec += dt_step
                win_bytes += step_bytes
                win_steps += 1

            if win_steps > 0 and (step % args.log_every == 0):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_now = time.perf_counter()
                dt = max(t_now - (win_start_t or t_now), 1e-6)
                kb_s = (win_bytes / 1000.0) / dt
                bpe_tok_s = (win_bytes / 3.92) / dt
                ce_avg = ce_gpu.item() / grad_accum
                rat_avg = rat_gpu.item() / grad_accum
                tr_bpb = ce_avg / math.log(2.0)
                bpc_avg = bpc_sum / grad_accum
                gn_val = float(grad_norm.item())
                vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if dev == "cuda" else 0.0
                moe_ent = float(moe_stat.get("moe_entropy", 0.0))
                moe_max = float(moe_stat.get("moe_max_load", 0.0))
                moe_dead = int(moe_stat.get("moe_dead", 0))

                status.update(
                    {
                        "state": "running",
                        "step": step,
                        "elapsed_hours": round(elapsed_sec / 3600.0, 4),
                        "phase": phase,
                        "bytes_seen": bytes_seen,
                        "train_bpb": round(tr_bpb, 4),
                        "kb_s": round(kb_s, 1),
                        "bpe_tok_s": round(bpe_tok_s, 0),
                        "bpc": round(bpc_avg, 2),
                        "moe_entropy": round(moe_ent, 3),
                        "moe_dead": moe_dead,
                        "updated_at": datetime.now().isoformat(),
                    }
                )
                atomic_write_json(status_path, status)

                rec = {
                    "step": step,
                    "elapsed_hours": round(elapsed_sec / 3600.0, 4),
                    "bytes_seen": bytes_seen,
                    "phase": phase,
                    "bpb": round(tr_bpb, 4),
                    "ce": round(ce_avg, 4),
                    "ratio_loss": round(rat_avg, 4),
                    "bpc": round(bpc_avg, 2),
                    "bpc0": round(bpc0_sum / grad_accum, 2),
                    "bpc1": round(bpc1_sum / grad_accum, 2),
                    "kb_s": round(kb_s, 1),
                    "bpe_tok_s": round(bpe_tok_s, 0),
                    "lr": lr,
                    "gnorm": round(gn_val, 3),
                    "vram_gb": round(vram_gb, 2),
                    **moe_stat,
                }
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")

                print(
                    f"step {step:6d} | {elapsed_sec/3600:5.2f}h/{target_hours:.0f}h | {bytes_seen/1e9:6.3f}GB | "
                    f"BPB={tr_bpb:.4f} rat={rat_avg:.3f} B/chk={bpc_avg:.2f} ({bpc0_sum/grad_accum:.2f}x{bpc1_sum/grad_accum:.2f}) | "
                    f"{kb_s:5.1f} KB/s ({bpe_tok_s/1e3:4.1f}k tok/s) | lr={lr:.2e} gn={gn_val:.2f} "
                    f"moe={moe_max:.2f}x/e{moe_ent:.2f}/d{moe_dead} VRAM={vram_gb:.2f}GB",
                    flush=True,
                )
                win_start_t = time.perf_counter()
                win_bytes = 0
                win_steps = 0

            if args.eval_every > 0 and (step % args.eval_every == 0):
                run_eval_and_samples(step)
                atomic_write_json(status_path, status)
                win_start_t = time.perf_counter()
                win_bytes = 0
                win_steps = 0

            if (time.perf_counter() - last_save_t) >= args.save_every_min * 60.0:
                save_resume_checkpoint("resume")
                last_save_t = time.perf_counter()
                win_start_t = time.perf_counter()
                win_bytes = 0
                win_steps = 0

        # Target hours reached cleanly!
        print(f"[done] Reached target {target_hours:.1f}h at step={step:,} ({bytes_seen/1e9:.2f}GB)!", flush=True)
        run_eval_and_samples(step)
        save_resume_checkpoint("resume")
        save_resume_checkpoint("final")
        status["state"] = "completed"
        status["pid"] = None
        status["updated_at"] = datetime.now().isoformat()
        atomic_write_json(status_path, status)

    except KeyboardInterrupt:
        print(f"\n[interrupt] Caught KeyboardInterrupt at step={step:,}. Saving checkpoint...", flush=True)
        save_resume_checkpoint("resume")
        status["state"] = "paused"
        status["pid"] = None
        status["updated_at"] = datetime.now().isoformat()
        atomic_write_json(status_path, status)
    finally:
        if sr_accum is not None:
            sr_accum.remove()
        prefetcher.close()
        try:
            log_f.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
