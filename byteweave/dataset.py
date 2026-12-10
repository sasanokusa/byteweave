"""Ultra-fast C++ OpenMP multi-domain byte dataset & evaluation suite for ByteWeave.

Carbon & V6 upgrades applied:
- Per-epoch deterministic phase jitter in `_DomainByteStream` eliminates the 28% Japanese shard dead zone.
- Pre-allocated pinned `uint8` ring buffer in `AsyncPinnedBytePrefetcher` eliminates per-batch `malloc` +
  `cudaHostRegister` (`pin_memory()`) overhead, with optional background CPU `cu0` sub-document precomputation.
- Length-sorted + `has_pad=True` `evaluate_jblimp_bytes` suppresses `PAD_BYTE` chunk spawns and cuts eval padding.
"""
import copy
import ctypes
import glob
import json
import math
import os
import queue
import re
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

EOS_BYTE = 0x1E
PAD_BYTE = 256
BOS_BYTE = 257
VOCAB_SIZE = 260

_BYTE_HEX_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

REFINED_WEIGHTS_MAIN: Dict[str, float] = {
    "fineweb2_edu_ja": 0.285,
    "ja_fineweb-2": 0.125,
    "ja_wiki_fine": 0.065,
    "web_c": 0.055,
    "ja_kaken": 0.032,
    "ja_warp_html": 0.020,
    "ja_warp_pdf": 0.012,
    "ja_kokkai_giji": 0.011,
    "ja_aozorabunko": 0.007,
    "ja_e-gov": 0.006,
    "synth_edu_ja": 0.012,
    "fineweb_edu_en": 0.100,
    "math_en": 0.085,
    "code_multi": 0.070,
    "code_olmo": 0.055,
    "textbook_en": 0.060,
}

REFINED_WEIGHTS_DECAY: Dict[str, float] = {
    "fineweb2_edu_ja": 0.300,
    "ja_fineweb-2": 0.050,
    "ja_wiki_fine": 0.085,
    "web_c": 0.025,
    "ja_kaken": 0.045,
    "ja_warp_html": 0.015,
    "ja_warp_pdf": 0.015,
    "ja_kokkai_giji": 0.015,
    "ja_aozorabunko": 0.015,
    "ja_e-gov": 0.010,
    "synth_edu_ja": 0.035,
    "fineweb_edu_en": 0.105,
    "math_en": 0.095,
    "code_multi": 0.060,
    "code_olmo": 0.060,
    "textbook_en": 0.070,
}


def build_subdoc_cu_seqlens(byte_ids: torch.Tensor, eos_byte: int = EOS_BYTE) -> torch.Tensor:
    """Build exact sub-document `cu_seqlens` (int32) splitting each row `(B, L)` right after `eos_byte`.

    Guarantees zero cross-document leakage across Conv4, SWA, Gated DeltaNet recurrent state, Full Attention,
    and RoPE positions (`pos=0` at every document start) with zero padding overhead.
    """
    B, L = byte_ids.shape
    dev = byte_ids.device
    is_start = torch.zeros((B, L), dtype=torch.bool, device=dev)
    is_start[:, 0] = True
    if L > 1:
        is_start[:, 1:] = (byte_ids[:, :-1] == int(eos_byte))
    starts = torch.nonzero(is_start.reshape(-1), as_tuple=False).squeeze(-1).to(torch.int32)
    tail = torch.tensor([B * L], dtype=torch.int32, device=dev)
    return torch.cat([starts, tail], dim=0)


def build_vocab_byte_table(tokenizer_json_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    raw = json.load(open(tokenizer_json_path, encoding="utf-8"))
    model_vocab = raw["model"]["vocab"]
    n_base = len(model_vocab)

    added_specials = {}
    eos_id = 2
    for item in raw.get("added_tokens", []):
        tid = int(item["id"])
        content = item["content"]
        added_specials[tid] = (content, bool(item.get("special", False)))
        if content == "<|endoftext|>":
            eos_id = tid

    vocab_size = max(n_base, (max(added_specials.keys()) + 1) if added_specials else 0)
    chunks: List[bytes] = []
    offs = np.zeros(vocab_size, dtype=np.int32)
    lens = np.zeros(vocab_size, dtype=np.int32)
    cur = 0

    for tid in range(vocab_size):
        if tid in added_specials:
            content, is_sp = added_specials[tid]
            if is_sp or content in ("<unk>", "<|pad|>", "<|endoftext|>"):
                b = b""
            else:
                b = content.replace("▁", " ").encode("utf-8")
        elif tid < n_base:
            piece = model_vocab[tid][0] if isinstance(model_vocab[tid], list) else str(model_vocab[tid])
            if piece in ("<unk>", "<|pad|>", "<|endoftext|>"):
                b = b""
            else:
                m = _BYTE_HEX_RE.match(piece)
                if m:
                    b = bytes([int(m.group(1), 16)])
                else:
                    b = piece.replace("▁", " ").encode("utf-8")
        else:
            b = b""
        offs[tid] = cur
        lens[tid] = len(b)
        chunks.append(b)
        cur += len(b)

    flat = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
    return flat, offs, lens, eos_id


def load_cpp_decoder(so_dir: Optional[str] = None) -> Optional[ctypes.CDLL]:
    here = Path(__file__).resolve().parent
    src = here / "fast_byte_loader.cpp"
    out_dir = Path(so_dir) if so_dir else here
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / "fast_byte_loader.so"

    if os.name == "nt":
        return None

    if (not so_path.exists()) or (src.exists() and src.stat().st_mtime > so_path.stat().st_mtime):
        cmd = [
            "g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            str(src), "-o", str(so_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception:
            cmd_fb = ["g++", "-O3", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(so_path)]
            subprocess.run(cmd_fb, check=True)

    lib = ctypes.CDLL(str(so_path))
    lib.decode_batch_from_shards.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_uint8,
    ]
    lib.decode_batch_from_shards.restype = None

    lib.decode_contiguous_to_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_uint8,
    ]
    lib.decode_contiguous_to_bytes.restype = ctypes.c_int64
    return lib


class _DomainByteStream:
    """Resumable per-domain uint16 shard stream with deterministic per-epoch phase jitter."""

    def __init__(self, name: str, domain_dir: str, approx_tok_step: int, seed: int):
        self.name = name
        self.domain_dir = domain_dir
        self.approx_tok_step = max(256, int(approx_tok_step))
        self.seed = int(seed)
        self.shards: List[str] = []
        self.mmaps: List[np.memmap] = []
        self.ptrs: List[int] = []
        self.lens: List[int] = []
        self.shard_nwin: List[int] = []
        self.shard_idx = 0
        self.pos = 0
        self.epoch = 0
        self.phase_jitter = 0
        self.tokens_consumed = 0
        self.order: Optional[np.ndarray] = None

        found = sorted(glob.glob(os.path.join(domain_dir, "shard_*.bin")))
        for p in found:
            sz = os.path.getsize(p)
            n_tok = sz // 2
            n_win = max(1, (n_tok - 16) // self.approx_tok_step)
            if n_tok < 64:
                continue
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            self.shards.append(p)
            self.mmaps.append(mm)
            self.ptrs.append(int(mm.ctypes.data))
            self.lens.append(int(n_tok))
            self.shard_nwin.append(int(n_win))
        if not self.shards:
            raise FileNotFoundError(f"No valid shard_*.bin in {domain_dir}")
        self._build_order()

    @property
    def total_tokens(self) -> int:
        return sum(self.lens)

    def _build_order(self):
        n = self.shard_nwin[self.shard_idx]
        h = sum((i + 1) * ord(c) for i, c in enumerate(self.name)) % (2**31)
        rng = np.random.default_rng([self.seed, h, self.epoch, self.shard_idx])
        self.order = rng.permutation(n)
        self.phase_jitter = int(rng.integers(0, self.approx_tok_step))

    def next_start(self) -> Tuple[int, int, int, int]:
        if self.pos >= len(self.order):
            self.shard_idx += 1
            self.pos = 0
            if self.shard_idx >= len(self.shards):
                self.shard_idx = 0
                self.epoch += 1
            self._build_order()
        s_idx = self.shard_idx
        win = int(self.order[self.pos])
        self.pos += 1
        n_tok = self.lens[s_idx]
        start = (win * self.approx_tok_step + self.phase_jitter) % max(1, n_tok)
        return s_idx, self.ptrs[s_idx], n_tok, start

    def state_dict(self) -> dict:
        return {
            "shard_idx": self.shard_idx,
            "pos": self.pos,
            "epoch": self.epoch,
            "tokens_consumed": self.tokens_consumed,
        }

    def load_state_dict(self, st: dict):
        self.epoch = int(st.get("epoch", 0))
        self.shard_idx = int(st.get("shard_idx", 0)) % len(self.shards)
        self.tokens_consumed = int(st.get("tokens_consumed", 0))
        self._build_order()
        self.pos = min(int(st.get("pos", 0)), len(self.order))


class FastMultiDomainByteDataset:
    """Zero-disk-overhead multi-domain UTF-8 byte sampler backed by C++ OpenMP decoder."""

    def __init__(
        self,
        data_root: str,
        tokenizer_json: str,
        weights: Dict[str, float],
        seq_bytes: int = 8192,
        seed: int = 42,
        extra_domain_dirs: Optional[Dict[str, str]] = None,
        clean_ctrl: bool = True,
        so_dir: Optional[str] = None,
    ):
        self.data_root = data_root
        self.seq_bytes = int(seq_bytes)
        self.seed = int(seed)
        self.clean_ctrl = bool(clean_ctrl)
        self.vocab_bytes, self.vocab_off, self.vocab_len, self.eos_id = build_vocab_byte_table(tokenizer_json)
        self.vocab_size = int(len(self.vocab_off))
        self.lib = load_cpp_decoder(so_dir=so_dir)

        self.streams: Dict[str, _DomainByteStream] = {}
        dom_root = os.path.join(data_root, "domains")
        extra_dirs = extra_domain_dirs or {}

        for name, w in weights.items():
            if w <= 0:
                continue
            dpath = extra_dirs.get(name, os.path.join(dom_root, name))
            if os.path.isdir(dpath) and glob.glob(os.path.join(dpath, "shard_*.bin")):
                bpt = 5.4 if (name.startswith("ja_") or "ja" in name or name == "web_c") else 3.8
                tok_step = max(256, int(seq_bytes / bpt))
                self.streams[name] = _DomainByteStream(name, dpath, tok_step, seed)

        if not self.streams:
            raise RuntimeError(f"No domains found under {dom_root} matching weights={list(weights.keys())}")

        self.names = sorted(self.streams.keys())
        self.set_weights(weights)
        self.rng = np.random.default_rng(seed + 1337)
        self.total_bytes_emitted = 0
        self.total_src_tokens = 0
        self._batches_served = 0

    def evict_page_cache(self):
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return
        for st in self.streams.values():
            for p in st.shards:
                try:
                    fd = os.open(p, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass

    def set_weights(self, weights: Dict[str, float]):
        raw_w = np.array([max(0.0, float(weights.get(n, 0.0))) for n in self.names], dtype=np.float64)
        s = raw_w.sum()
        if s <= 0:
            raw_w = np.ones_like(raw_w)
            s = raw_w.sum()
        self.probs = raw_w / s

    def total_pool_tokens(self) -> int:
        return sum(st.total_tokens for st in self.streams.values())

    def _decode_python_fallback(self, b_specs: List[Tuple[str, int, int]], out_stride: int) -> Tuple[np.ndarray, int]:
        out = np.empty((len(b_specs), out_stride), dtype=np.uint8)
        tot_toks = 0
        vb = self.vocab_bytes.tobytes()
        for bi, (dname, s_idx, start) in enumerate(b_specs):
            st = self.streams[dname]
            mm = st.mmaps[s_idx]
            n_toks = len(mm)
            pos = start % max(1, n_toks)
            buf = bytearray()
            prev_eos = True
            consumed = 0
            for _ in range(16):
                if pos >= n_toks:
                    break
                tid = int(mm[pos])
                if tid == self.eos_id or tid >= self.vocab_size or int(self.vocab_len[tid]) <= 0:
                    pos += 1
                    consumed += 1
                    continue
                b0 = vb[int(self.vocab_off[tid])]
                if (b0 & 0xC0) == 0x80:
                    pos += 1
                    consumed += 1
                    continue
                break
            while len(buf) < out_stride and consumed < out_stride * 16 + 1024:
                if pos >= n_toks:
                    pos = 0
                    if not prev_eos:
                        buf.append(EOS_BYTE)
                        prev_eos = True
                tid = int(mm[pos])
                pos += 1
                consumed += 1
                if tid == self.eos_id:
                    if not prev_eos:
                        buf.append(EOS_BYTE)
                        prev_eos = True
                    continue
                if tid >= self.vocab_size:
                    continue
                vlen = int(self.vocab_len[tid])
                if vlen <= 0:
                    continue
                voff = int(self.vocab_off[tid])
                for c in vb[voff : voff + vlen]:
                    if not self.clean_ctrl or ((c >= 0x20 and c != 0x7F) or c in (9, 10, 13)):
                        buf.append(c)
                        prev_eos = False
                        if len(buf) >= out_stride:
                            break
            while len(buf) < out_stride:
                buf.append(EOS_BYTE)
            out[bi] = np.frombuffer(buf[:out_stride], dtype=np.uint8)
            st.tokens_consumed += consumed
            tot_toks += consumed
        return out, tot_toks

    def next_batch(self, batch_size: int, out_tensor: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, int]:
        out_stride = self.seq_bytes + 1
        dom_choices = self.rng.choice(len(self.names), size=batch_size, p=self.probs)

        if self.lib is not None:
            ptrs = (ctypes.c_void_p * batch_size)()
            lens = (ctypes.c_int64 * batch_size)()
            starts = (ctypes.c_int64 * batch_size)()
            toks_out = (ctypes.c_int64 * batch_size)()
            chosen_streams = []
            for bi, di in enumerate(dom_choices):
                st = self.streams[self.names[int(di)]]
                _, p, ln, s0 = st.next_start()
                ptrs[bi] = ctypes.c_void_p(p)
                lens[bi] = ln
                starts[bi] = s0
                chosen_streams.append(st)

            if out_tensor is not None and out_tensor.shape == (batch_size, out_stride) and out_tensor.dtype == torch.uint8:
                buf_t = out_tensor
            else:
                buf_t = torch.empty((batch_size, out_stride), dtype=torch.uint8)

            self.lib.decode_batch_from_shards(
                ptrs, lens, starts, batch_size, out_stride,
                ctypes.c_void_p(buf_t.data_ptr()),
                toks_out,
                ctypes.c_void_p(self.vocab_bytes.ctypes.data),
                self.vocab_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.vocab_len.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.vocab_size,
                self.eos_id,
                EOS_BYTE,
                1 if self.clean_ctrl else 0,
            )
            step_toks = 0
            for bi, st in enumerate(chosen_streams):
                c = int(toks_out[bi])
                st.tokens_consumed += c
                step_toks += c
        else:
            specs = []
            for di in dom_choices:
                dname = self.names[int(di)]
                st = self.streams[dname]
                s_idx, _, _, s0 = st.next_start()
                specs.append((dname, s_idx, s0))
            arr, step_toks = self._decode_python_fallback(specs, out_stride)
            if out_tensor is not None and out_tensor.shape == (batch_size, out_stride) and out_tensor.dtype == torch.uint8:
                out_tensor.copy_(torch.from_numpy(arr))
                buf_t = out_tensor
            else:
                buf_t = torch.from_numpy(arr)

        self.total_bytes_emitted += batch_size * self.seq_bytes
        self.total_src_tokens += step_toks
        self._batches_served += 1
        if self._batches_served % 256 == 0:
            self.evict_page_cache()
        return buf_t, step_toks

    def decode_uint16_array(self, arr: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(arr, dtype=np.uint16)
        max_bytes = max(1024, int(len(arr) * 16))
        if self.lib is not None:
            out = np.empty(max_bytes, dtype=np.uint8)
            n = int(
                self.lib.decode_contiguous_to_bytes(
                    ctypes.c_void_p(arr.ctypes.data),
                    len(arr),
                    ctypes.c_void_p(out.ctypes.data),
                    max_bytes,
                    ctypes.c_void_p(self.vocab_bytes.ctypes.data),
                    self.vocab_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self.vocab_len.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self.vocab_size,
                    self.eos_id,
                    EOS_BYTE,
                    1 if self.clean_ctrl else 0,
                )
            )
            return out[:n].copy()
        vb = self.vocab_bytes.tobytes()
        buf = bytearray()
        prev_eos = True
        for tid in arr.tolist():
            if tid == self.eos_id:
                if not prev_eos:
                    buf.append(EOS_BYTE)
                    prev_eos = True
                continue
            if tid >= self.vocab_size:
                continue
            vlen = int(self.vocab_len[tid])
            if vlen <= 0:
                continue
            voff = int(self.vocab_off[tid])
            for c in vb[voff : voff + vlen]:
                if not self.clean_ctrl or ((c >= 0x20 and c != 0x7F) or c in (9, 10, 13)):
                    buf.append(c)
                    prev_eos = False
        return np.frombuffer(buf, dtype=np.uint8).copy()

    def state_dict(self) -> dict:
        return {
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "total_bytes_emitted": self.total_bytes_emitted,
            "total_src_tokens": self.total_src_tokens,
            "streams": {k: v.state_dict() for k, v in self.streams.items()},
        }

    def load_state_dict(self, st: dict):
        if "rng_state" in st:
            self.rng.bit_generator.state = copy.deepcopy(st["rng_state"])
        self.total_bytes_emitted = int(st.get("total_bytes_emitted", 0))
        self.total_src_tokens = int(st.get("total_src_tokens", 0))
        for k, sst in st.get("streams", {}).items():
            if k in self.streams:
                self.streams[k].load_state_dict(sst)


class AsyncPinnedBytePrefetcher:
    """Background thread pre-decoding directly into a pre-registered Pinned RAM ring buffer."""

    def __init__(
        self,
        dataset: FastMultiDomainByteDataset,
        batch_size: int,
        prefetch: int = 4,
        pin: bool = True,
        precompute_doc_cu: bool = False,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.pin = bool(pin and torch.cuda.is_available())
        self.precompute_doc_cu = bool(precompute_doc_cu)
        out_stride = dataset.seq_bytes + 1

        # Pre-allocate pinned ring buffer slots (prefetch + 2 so consumer & producer never collide!)
        self._n_slots = max(3, int(prefetch) + 2)
        self._ring: List[torch.Tensor] = []
        for _ in range(self._n_slots):
            t = torch.empty((self.batch_size, out_stride), dtype=torch.uint8)
            if self.pin:
                t = t.pin_memory()
            self._ring.append(t)

        self._q: "queue.Queue[Optional[Tuple[torch.Tensor, int, dict, Optional[torch.Tensor]]]]" = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._last_consumed_state: dict = dataset.state_dict()
        self._last_doc_cu: Optional[torch.Tensor] = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        slot = 0
        while not self._stop.is_set():
            buf_slot = self._ring[slot]
            slot = (slot + 1) % self._n_slots
            with self._lock:
                if self._stop.is_set():
                    break
                buf, toks = self.dataset.next_batch(self.batch_size, out_tensor=buf_slot)
                snap = self.dataset.state_dict()
            doc_cu = None
            if self.precompute_doc_cu:
                doc_cu = build_subdoc_cu_seqlens(buf[:, :-1], eos_byte=EOS_BYTE)
                if self.pin:
                    doc_cu = doc_cu.pin_memory()
            while not self._stop.is_set():
                try:
                    self._q.put((buf, toks, snap, doc_cu), timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> Tuple[torch.Tensor, int]:
        item = self._q.get()
        assert item is not None
        buf, toks, snap, doc_cu = item
        self._last_consumed_state = snap
        self._last_doc_cu = doc_cu
        return buf, toks

    @property
    def last_doc_cu(self) -> Optional[torch.Tensor]:
        return self._last_doc_cu

    def set_weights(self, weights: Dict[str, float]):
        with self._lock:
            self.dataset.set_weights(weights)

    def state_dict(self) -> dict:
        return self._last_consumed_state

    def close(self):
        self._stop.set()
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except Exception:
            pass
        self._thread.join(timeout=2.0)


class FixedByteEvalSuite:
    """16-domain raw-UTF8 validation suite (exact window BPB & BPC) decoded once into RAM."""

    def __init__(self, eval_dir: str, dataset: FastMultiDomainByteDataset, seq_bytes: int = 4096):
        self.eval_dir = eval_dir
        self.seq_bytes = int(seq_bytes)
        self.domains: Dict[str, np.ndarray] = {}

        for p in sorted(glob.glob(os.path.join(eval_dir, "*.bin"))):
            name = Path(p).stem
            arr = np.fromfile(p, dtype=np.uint16)
            if len(arr) < 16:
                continue
            b = dataset.decode_uint16_array(arr)
            if len(b) < 128:
                continue
            self.domains[name] = b

    @torch.no_grad()
    def evaluate(
        self,
        model: torch.nn.Module,
        device: str = "cuda",
        batch_size: int = 16,
        max_windows_per_domain: int = 16,
        subset: Optional[List[str]] = None,
    ) -> dict:
        was_training = model.training
        model.eval()
        results = {}
        tot_nll, tot_bytes = 0.0, 0
        ja_nll, ja_bytes = 0.0, 0
        en_nll, en_bytes = 0.0, 0
        code_nll, code_bytes = 0.0, 0

        names = subset if subset is not None else sorted(self.domains.keys())
        for name in names:
            if name not in self.domains:
                continue
            b = self.domains[name]
            L = self.seq_bytes
            starts = list(range(0, max(0, len(b) - L - 1), L))[:max_windows_per_domain]
            if not starts:
                continue
            nll = 0.0
            nb = 0
            n_chars = 0
            for i in range(0, len(starts), batch_size):
                grp = starts[i : i + batch_size]
                x_np = np.stack([b[s : s + L + 1] for s in grp])
                n_chars += int(((x_np[:, 1:] & 0xC0) != 0x80).sum())
                x = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
                out = model(x[:, :-1], targets=x[:, 1:], compute_aux=False, use_compiled_ce=False)
                batch_bytes = x[:, 1:].numel()
                nll += float(out["ce"].item()) * batch_bytes
                nb += batch_bytes
            bpb = (nll / max(nb, 1)) / math.log(2.0)
            bpc = (nll / math.log(2.0)) / max(n_chars, 1)
            results[name] = {"bytes": nb, "bpb": round(bpb, 4), "bpc": round(bpc, 4)}
            tot_nll += nll
            tot_bytes += nb
            if name.startswith("ja_") or "edu_ja" in name or name in ("web_c", "synth_b_deepseek", "synth_b_gemma"):
                ja_nll += nll
                ja_bytes += nb
            elif name.startswith("code_"):
                code_nll += nll
                code_bytes += nb
            else:
                en_nll += nll
                en_bytes += nb

        if tot_bytes > 0:
            results["_overall"] = {
                "bytes": tot_bytes,
                "bpb": round((tot_nll / tot_bytes) / math.log(2.0), 4),
                "ja_bpb": round((ja_nll / max(ja_bytes, 1)) / math.log(2.0), 4),
                "en_bpb": round((en_nll / max(en_bytes, 1)) / math.log(2.0), 4),
                "code_bpb": round((code_nll / max(code_bytes, 1)) / math.log(2.0), 4),
            }
        if was_training:
            model.train()
        return results


@torch.no_grad()
def evaluate_jblimp_bytes(
    model: torch.nn.Module,
    jblimp_jsonl: str,
    device: str = "cuda",
    batch_size: int = 32,
) -> dict:
    if not os.path.exists(jblimp_jsonl):
        return {}
    was_training = model.training
    model.eval()
    pairs = [json.loads(line) for line in open(jblimp_jsonl, encoding="utf-8") if line.strip()]
    seqs: List[List[int]] = []
    for p in pairs:
        g = [EOS_BYTE] + list(p["good_sentence"].encode("utf-8")) + [EOS_BYTE]
        b = [EOS_BYTE] + list(p["bad_sentence"].encode("utf-8")) + [EOS_BYTE]
        seqs.append(g)
        seqs.append(b)

    # Sort sequences by length to minimize right-padding waste, then restore exact original order!
    indexed_seqs = sorted(enumerate(seqs), key=lambda kv: len(kv[1]))
    lps: List[Optional[List[float]]] = [None] * len(seqs)

    for i in range(0, len(indexed_seqs), batch_size):
        part = indexed_seqs[i : i + batch_size]
        raw_max = max(len(s) for _, s in part)
        # Bucket padded length to multiples of 32 bytes (+1 for target shift)
        L = ((raw_max + 31) // 32) * 32
        ids = torch.full((len(part), L), PAD_BYTE, dtype=torch.long, device=device)
        for j, (_, s) in enumerate(part):
            ids[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        out = model(ids[:, :-1], targets=None, compute_aux=False, use_compiled_ce=False, has_pad=True)
        logits = out["logits"][..., :256].float()
        tgt = ids[:, 1:].clamp(max=255)
        lp = torch.nn.functional.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        for j, (orig_idx, s) in enumerate(part):
            lps[orig_idx] = lp[j, : len(s) - 1].tolist()

    def judge(a: float, b: float) -> float:
        return 1.0 if a > b else (0.5 if a == b else 0.0)

    corr = corr_eos = corr_mean = 0.0
    for i in range(len(pairs)):
        g, b = lps[2 * i], lps[2 * i + 1]
        assert g is not None and b is not None
        corr += judge(sum(g[:-1]), sum(b[:-1]))
        corr_eos += judge(sum(g), sum(b))
        corr_mean += judge(sum(g[:-1]) / max(len(g) - 1, 1), sum(b[:-1]) / max(len(b) - 1, 1))
    n = max(len(pairs), 1)
    if was_training:
        model.train()
    return {
        "n": len(pairs),
        "acc": round(corr / n, 4),
        "acc_eos": round(corr_eos / n, 4),
        "acc_mean": round(corr_mean / n, 4),
    }
