"""ByteWeave V6 Local Training Control Panel (Native Windows Tkinter GUI).

One-click Pause (saves full atomic checkpoint + frees 100% GPU VRAM) and Resume
(restores exact step, Muon/AdamW state, router aux bias, cumulative wall-clock time,
and exact shard byte cursor) anytime, plus live GPU/Disk/BPB/Speed monitoring.

Environment variables:
  BYTEWEAVE_RUN_DIR   Target run directory (default: ./runs/byteweave_v6_local)
  BYTEWEAVE_DATA_DIR  Packed dataset directory (used if run_config.json not created yet)
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
RUN_DIR = Path(os.environ.get("BYTEWEAVE_RUN_DIR", str(_REPO_ROOT / "runs" / "byteweave_v6_local")))
DATA_DIR = os.environ.get("BYTEWEAVE_DATA_DIR", "")
TRAIN_SCRIPT = _THIS_DIR / "train_local.py"
PYTHON_EXE = Path(sys.executable)
_console_py = PYTHON_EXE.with_name("python.exe")
TRAIN_PYTHON_EXE = _console_py if _console_py.exists() else PYTHON_EXE
NO_CONSOLE_DIR = _THIS_DIR / "_no_console"


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    for i in range(12):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (i + 1))
    os.replace(tmp, path)


def is_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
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
        return code.value == 259  # STILL_ACTIVE
    except Exception:
        return False


def get_gpu_stats() -> str:
    try:
        cf = 0x08000000 if os.name == "nt" else 0
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            creationflags=cf,
            timeout=2,
            text=True,
        ).strip()
        u, mu, mt, temp, pwr = [x.strip() for x in out.split(",")]
        return f"GPU {u}% | VRAM {mu}/{mt} MiB | {temp}°C | {pwr}W"
    except Exception:
        return "GPU: 取得中..."


def get_disk_stats() -> str:
    parts = []
    targets = [str(RUN_DIR.resolve().anchor or ".")]
    if os.name == "nt" and "C:\\" not in targets:
        targets.insert(0, "C:\\")
    for drv in targets:
        try:
            u = shutil.disk_usage(drv)
            parts.append(f"{drv.rstrip('/\\')}: 空き {u.free/1e9:.1f} GB")
        except Exception:
            pass
    return "  |  ".join(parts)


class ByteWeaveControlPanel:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ByteWeave V6 72h 学習コントロールパネル（一時停止 / 再開）")
        self.root.geometry("820x660")
        self.root.configure(bg="#11161f")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TProgressbar", troughcolor="#1e2533", background="#10b981", thickness=18)

        hdr = tk.Frame(root, bg="#11161f")
        hdr.pack(fill="x", padx=18, pady=(14, 6))
        tk.Label(
            hdr, text="ByteWeave V6 爆速学習 コントロールパネル",
            font=("Yu Gothic UI", 16, "bold"), fg="#f8fafc", bg="#11161f",
        ).pack(side="left")
        self.badge = tk.Label(
            hdr, text="待機中", font=("Yu Gothic UI", 11, "bold"),
            fg="#ffffff", bg="#475569", padx=12, pady=4,
        )
        self.badge.pack(side="right")

        btn_frame = tk.Frame(root, bg="#1a2230", bd=0, highlightthickness=1, highlightbackground="#2c374b")
        btn_frame.pack(fill="x", padx=18, pady=8)

        self.main_btn = tk.Button(
            btn_frame,
            text="⏸ 一時停止してGPUを解放 (Pause)",
            font=("Yu Gothic UI", 14, "bold"),
            bg="#dc2626", fg="#ffffff", activebackground="#b91c1c", activeforeground="#ffffff",
            relief="flat", cursor="hand2", height=2,
            command=self.on_toggle_pause_resume,
        )
        self.main_btn.pack(fill="x", padx=14, pady=(14, 8))

        sub_btns = tk.Frame(btn_frame, bg="#1a2230")
        sub_btns.pack(fill="x", padx=14, pady=(0, 12))

        self.save_btn = tk.Button(
            sub_btns, text="💾 今すぐ保存", font=("Yu Gothic UI", 10, "bold"),
            bg="#334155", fg="#e2e8f0", relief="flat", cursor="hand2", padx=12, pady=6,
            command=self.on_save_now,
        )
        self.save_btn.pack(side="left", padx=(0, 8))

        self.folder_btn = tk.Button(
            sub_btns, text="📁 出力フォルダを開く", font=("Yu Gothic UI", 10),
            bg="#334155", fg="#e2e8f0", relief="flat", cursor="hand2", padx=12, pady=6,
            command=self.on_open_folder,
        )
        self.folder_btn.pack(side="left", padx=(0, 8))

        self.finish_btn = tk.Button(
            sub_btns, text="🏁 ここで学習終了＆最終保存", font=("Yu Gothic UI", 10),
            bg="#7c2d12", fg="#fed7aa", relief="flat", cursor="hand2", padx=12, pady=6,
            command=self.on_early_finish,
        )
        self.finish_btn.pack(side="right")

        prog_card = tk.Frame(root, bg="#1a2230", highlightthickness=1, highlightbackground="#2c374b")
        prog_card.pack(fill="x", padx=18, pady=6)

        self.prog_lbl = tk.Label(
            prog_card, text="進捗: 0.00h / 72.0h (0.0%)  |  Step: 0  |  Phase: -",
            font=("Yu Gothic UI", 11, "bold"), fg="#e2e8f0", bg="#1a2230", anchor="w",
        )
        self.prog_lbl.pack(fill="x", padx=14, pady=(10, 4))

        self.pbar = ttk.Progressbar(prog_card, orient="horizontal", mode="determinate", maximum=100.0)
        self.pbar.pack(fill="x", padx=14, pady=(0, 8))

        self.metrics_lbl = tk.Label(
            prog_card,
            text="Train BPB: -  |  EN BPB: -  |  JA BPB: -  |  Best AVG: -  |  速度: - KB/s (-k BPE-tok/s)",
            font=("Consolas", 10), fg="#6ee7b7", bg="#1a2230", anchor="w",
        )
        self.metrics_lbl.pack(fill="x", padx=14, pady=(0, 4))

        self.arch_lbl = tk.Label(
            prog_card,
            text="Model: ByteWeave V6  |  B/chk: -  |  MoE: -  |  Processed: - GB",
            font=("Consolas", 9), fg="#93c5fd", bg="#1a2230", anchor="w",
        )
        self.arch_lbl.pack(fill="x", padx=14, pady=(0, 4))

        self.hw_lbl = tk.Label(
            prog_card, text="GPU: -   |   Disk: -",
            font=("Consolas", 9), fg="#94a3b8", bg="#1a2230", anchor="w",
        )
        self.hw_lbl.pack(fill="x", padx=14, pady=(0, 10))

        log_frame = tk.Frame(root, bg="#1a2230", highlightthickness=1, highlightbackground="#2c374b")
        log_frame.pack(fill="both", expand=True, padx=18, pady=(6, 14))
        tk.Label(
            log_frame, text="リアルタイム学習ログ & 最新生成サンプル (3-Tier Multi-Rate Cache)",
            font=("Yu Gothic UI", 10, "bold"), fg="#cbd5e1", bg="#1a2230", anchor="w",
        ).pack(fill="x", padx=12, pady=(8, 4))

        self.log_text = tk.Text(
            log_frame, bg="#0b1120", fg="#e2e8f0", font=("Consolas", 9),
            relief="flat", wrap="word", state="disabled",
        )
        self.log_text.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        self.launch_proc: subprocess.Popen | None = None
        self.launch_until: float = 0.0
        self.refresh()

    def write_cmd(self, cmd: str):
        atomic_write_json(RUN_DIR / "control.json", {"command": cmd, "updated_at": datetime.now().isoformat()})

    def read_status(self) -> dict:
        p = RUN_DIR / "status.json"
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def on_toggle_pause_resume(self):
        st = self.read_status()
        alive = is_pid_alive(st.get("pid")) or is_pid_alive(st.get("launch_pid"))
        if self.launch_proc is not None and self.launch_proc.poll() is None:
            alive = True
        if alive:
            if not is_pid_alive(st.get("pid")):
                return
            self.write_cmd("pause")
            self.badge.config(text="一時停止中（保存処理中...）", bg="#d97706")
            self.main_btn.config(state="disabled", text="⏳ チェックポイント保存 & GPU解放中...")
        else:
            if not (RUN_DIR / "checkpoint_resume.pt").exists() and not (RUN_DIR / "run_config.json").exists():
                messagebox.showwarning("未開始", "まだ本番学習のチェックポイントが作成されていません。")
                return
            self.write_cmd("run")
            with open(RUN_DIR / "stdout.log", "a", encoding="utf-8") as log_f:
                log_f.write(f"\n=== RESUMED VIA CONTROL PANEL AT {datetime.now().isoformat()} ===\n")
            env = os.environ.copy()
            env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(RUN_DIR.parent / "inductor_cache"))
            env.setdefault("TRITON_CACHE_DIR", str(RUN_DIR.parent / "triton_cache"))
            env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128" if os.name == "nt" else "expandable_segments:True"
            env["BYTEWEAVE_INTERNAL_LOG"] = "1"
            cur_pp = env.get("PYTHONPATH", "")
            pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
            for needed in (str(NO_CONSOLE_DIR), str(_REPO_ROOT)):
                if needed not in pp_parts:
                    pp_parts.insert(0, needed)
            env["PYTHONPATH"] = os.pathsep.join(pp_parts)

            cmd = [str(TRAIN_PYTHON_EXE), "-u", str(TRAIN_SCRIPT), "--out_dir", str(RUN_DIR), "--resume"]
            if DATA_DIR:
                cmd += ["--data_dir", DATA_DIR]
            cf = (0x08000000 | 0x00000200) if os.name == "nt" else 0
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                creationflags=cf,
            )
            self.launch_proc = proc
            self.launch_until = time.time() + 180.0
            st["state"] = "starting"
            st["launch_pid"] = proc.pid
            st["updated_at"] = datetime.now().isoformat()
            try:
                atomic_write_json(RUN_DIR / "status.json", st)
            except Exception:
                pass
            self.badge.config(text="再開中 (モデル読込・コンパイル中...)", bg="#2563eb")
            self.main_btn.config(state="disabled", text="⏳ モデル復元・コンパイル中...")

    def on_save_now(self):
        st = self.read_status()
        if is_pid_alive(st.get("pid")):
            self.write_cmd("save_now")
            messagebox.showinfo("保存指示", "現在のステップ完了時にチェックポイントを保存します。")
        else:
            messagebox.showinfo("情報", "現在学習は停止中です（最新チェックポイントは保存済みです）。")

    def on_early_finish(self):
        st = self.read_status()
        if not is_pid_alive(st.get("pid")):
            messagebox.showinfo("情報", "現在学習プロセスは稼働していません。")
            return
        if messagebox.askyesno("確認", "ここで学習を終了し、最終評価＆チェックポイント保存を行いますか？"):
            self.write_cmd("stop_and_eval")

    def on_open_folder(self):
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(RUN_DIR))

    def refresh(self):
        st = self.read_status()
        pid = st.get("pid")
        alive = is_pid_alive(pid)
        launching = False
        if not alive:
            if self.launch_proc is not None and self.launch_proc.poll() is None and time.time() < self.launch_until:
                launching = True
            elif st.get("state") == "starting" and is_pid_alive(st.get("launch_pid")):
                launching = True
        else:
            self.launch_proc = None
        state = st.get("state", "not_started")

        if alive:
            if state == "pausing":
                self.badge.config(text="保存＆GPU解放中...", bg="#d97706")
                self.main_btn.config(state="disabled", text="⏳ 保存＆GPU解放中...", bg="#92400e")
            elif state in ("starting", "compiling"):
                self.badge.config(text="起動 / コンパイル中", bg="#2563eb")
                self.main_btn.config(state="normal", text="⏸ 一時停止を予約 (Pause)", bg="#dc2626")
            else:
                self.badge.config(text=f"学習稼働中 (PID {pid})", bg="#059669")
                self.main_btn.config(state="normal", text="⏸ 一時停止してGPUを解放 (Pause)", bg="#dc2626")
        elif launching:
            self.badge.config(text="再開プロセス起動中...", bg="#2563eb")
            self.main_btn.config(state="disabled", text="⏳ モデル復元・コンパイル中...", bg="#1d4ed8")
        else:
            if state == "completed":
                self.badge.config(text="72h 学習完了！", bg="#059669")
                self.main_btn.config(state="normal", text="▶ 追加学習で再開 (Resume)", bg="#16a34a")
            elif state == "paused":
                self.badge.config(text="一時停止中（GPU解放済み）", bg="#64748b")
                self.main_btn.config(state="normal", text="▶ 学習を再開する (Resume)", bg="#16a34a")
            else:
                self.badge.config(text="停止中 / 待機中", bg="#475569")
                self.main_btn.config(state="normal", text="▶ 学習を開始 / 再開する (Resume)", bg="#16a34a")

        elapsed_h = float(st.get("elapsed_hours", 0.0))
        target_h = float(st.get("target_hours", 72.0))
        pct = min(100.0, (elapsed_h / max(target_h, 1e-6)) * 100.0)
        step = int(st.get("step", 0))
        phase = st.get("phase", "-")
        self.prog_lbl.config(
            text=f"進捗: {elapsed_h:.2f}h / {target_h:.1f}h ({pct:.1f}%)  |  Step: {step:,}  |  Phase: {phase}"
        )
        self.pbar["value"] = pct

        tr_bpb = st.get("train_bpb")
        en_bpb = st.get("val_en_bpb")
        ja_bpb = st.get("val_ja_bpb")
        best_bpb = st.get("best_val_bpb")
        kbs = st.get("kb_s", 0.0)
        btoks = st.get("bpe_tok_s", 0.0)
        self.metrics_lbl.config(
            text=(
                f"Train BPB: {tr_bpb:.4f}" if isinstance(tr_bpb, (int, float)) else "Train BPB: -"
            )
            + (f" | EN: {en_bpb:.4f}" if isinstance(en_bpb, (int, float)) else " | EN: -")
            + (f" | JA: {ja_bpb:.4f}" if isinstance(ja_bpb, (int, float)) else " | JA: -")
            + (f" | Best: {best_bpb:.4f}" if isinstance(best_bpb, (int, float)) else " | Best: -")
            + f" | {kbs:.1f} KB/s ({btoks/1000:.1f}k BPE-tok/s)"
        )

        m_label = st.get("model_label", "ByteWeave V6")
        bpc = st.get("bpc", 0.0)
        moe_ent = st.get("moe_entropy", 0.0)
        moe_dead = st.get("moe_dead", 0)
        gb_seen = float(st.get("bytes_seen", 0)) / 1e9
        self.arch_lbl.config(
            text=f"Model: {m_label}  |  B/chk: {bpc:.2f}  |  MoE ent={moe_ent:.2f} dead={moe_dead}  |  Seen: {gb_seen:.3f} GB"
        )
        self.hw_lbl.config(text=f"{get_gpu_stats()}   |   {get_disk_stats()}")

        log_path = RUN_DIR / "stdout.log"
        if log_path.exists():
            try:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-38:]
                txt = "\n".join(lines)
                self.log_text.config(state="normal")
                self.log_text.delete("1.0", "end")
                self.log_text.insert("end", txt)
                self.log_text.see("end")
                self.log_text.config(state="disabled")
            except Exception:
                pass

        self.root.after(2000, self.refresh)


def main():
    root = tk.Tk()
    ByteWeaveControlPanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
