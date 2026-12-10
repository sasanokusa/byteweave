# ByteWeave

**English** | [日本語](README.ja.md)

**Tokenizer-Free Hierarchical Byte-Level Language Model Architecture**

ByteWeave is an end-to-end **tokenizer-free** language model architecture that operates directly on raw UTF-8 byte streams — weaving them through a **2-Stage Dynamic Hierarchical H-Net** into a **3:1 Gated DeltaNet / Gated Full-Attention Sparse MoE** backbone with **GDN-Preserving Selective Mixture-of-Depths (MoD)** and **Varlen Chunk-Space JEPA**, executed on a zero-pad **C++17 / Triton / `torch.compile`** stack.

> ByteWeave does **not** use BPE, WordPiece, SentencePiece, or fixed RGB byte-triplet packing. Every input byte (`0..255`) is dynamically segmented end-to-end by learned causal boundary routers.

---

## Architecture Overview

```text
Raw UTF-8 Bytes (B × L, e.g. 8192 bytes)
  │
  ▼  Stage 0 — Byte Local Shell (d0 = 384, Conv4+SiLU + SWA w=128, 1+2L asymmetric)
  │  └─ Scale-Invariant Normal-Quantile Router + UTF-8 Lead-Byte Causal Prior (~3.0 B/chk)
  ▼  Stage 1 — Subword Local Shell (d1 = 512 or 768, Conv4+SiLU + SWA w=256, 1+2L)
  │  └─ Learned Semantic Chunk Router (~3.2 subwords/chk → ~9.6 Bytes/chunk total!)
  ▼  Stage 2 — Varlen Zero-Pad Hybrid Sparse MoE Backbone (20L–24L)
  │  ├─ 3:1 Gated DeltaNet (linear O(N) recurrent memory) + Gated Full Attention
  │  ├─ 64 Routed Experts (Top-2, Aux-Loss-Free dynamic bias) + Sigmoid Shared Expert
  │  ├─ GDN-Preserving Selective MoD (100% chunks update GDN state; Top-11/16 enter MoE FFN)
  │  └─ Varlen Multi-Step Chunk-Space JEPA auxiliary objective (h = 1..2, WSD-decayed)
  ▼  Stage 1 & Stage 0 Causal EMA Dechunking + Asymmetric Local Decoders (2L)
  │
  ▼  L2-Resident 32K-Tiled Byte LM Head (260 vocab: 256 UTF-8 bytes + EOS/PAD/BOS)
```

### Core Systems & Mathematical Innovations

- **Zero-Pad Varlen Compilation (`byteweave/kernels.py`, `byteweave/modeling.py`)**:
  - Static-grid Triton `triton_varlen_conv4_silu` (`@torch.library.custom_op`, zero graph breaks), zero-atomic coalesced `triton_moe_combine_top2`, Blackwell (`sm_120`/`sm_121`) `safe_grouped_mm` backward guard, 2-level exact parallel `triton_flat_ema` with hard `EOS_BYTE` resets, and single-launch `triton_causal_chunk_plan`.
  - Bucket-aligned static compile buffers with multi-segment dummy tails (`K_TAIL_SEGS=16`) so `torch.compile` compiles **once** with zero eager fallbacks.
- **GDN-Preserving Selective MoD**:
  - Unlike standard MoD (which skips entire blocks and drops recurrent memory updates), ByteWeave **always runs the GDN / Attention mixer on 100% of chunks** and applies Top-$k$ routing (`bias=False`, `1e-3 * r²` z-loss, unit-centered `1 + 0.5*tanh(r)` gate, `pos_weight`-calibrated causal predictor) **strictly to the MoE FFN** on GDN layers.
- **SFT & GRPO / RLVR Ready Out of the Box**:
  - Simultaneous SFT prompt `-100` masking + `PAD_BYTE` right-padding in compiled tiled CE + z-loss, plus `PAD_BYTE` chunk-spawn suppression (`0` dummy chunks spawned in pad tails).
  - `model.freeze_routers_for_rl()` + `mod_use_causal_mask_in_train=True` guaranteeing **exact `0.00e+00` train/eval log-prob parity** for GRPO/PPO importance sampling ratios.
  - Built-in RFC-3629 4-state `ByteWeaveForCausalLM.utf8_allowed_next_bytes()` decoding mask ensuring 100% structurally valid UTF-8 generation.
- **Zero-Overhead Data & Optimization (`byteweave/dataset.py`, `byteweave/fast_byte_loader.cpp`, `byteweave/muon.py`)**:
  - C++17 + OpenMP on-the-fly shard decoder (`0 GB` extra disk, exact byte-for-byte parity, per-epoch phase jitter, async pinned prefetch, `POSIX_FADV_DONTNEED` page-cache eviction for unified-memory hosts).
  - Batched 3D Newton-Schulz **Muon** + Foreach **AdamW** + Triton BF16 stochastic rounding.

---

## Verified Presets (Carbon-Audited Pareto Frontier)

| Preset | Total Params | Active Params | Local Shells (`d0` / `d1`) | Backbone | Compression | MoD / JEPA | Target Hardware |
|---|---:|---:|---|---|---:|---|---|
| **`2b-pareto`** | `2.01B` | `177.8M` | `384 (1+2L)` / `512 (1+2L)` | `20L d=1024 hd=64`, `64E Top-2` | `~9.6 B/chk` | `GDN-MoD 11/16`, `JEPA 0.05→0.01` | GB10 / PRO 6000 |
| **`7.5b-pareto`** | `7.55B` | `527.8M` | `384 (1+2L)` / `768 (1+2L)` | `24L d=1536 hd=128`, `64E Top-2` | `~9.6 B/chk` | `GDN-MoD 11/16`, `JEPA 0.05→0.01` | **RTX PRO 6000 96GB** / B200 |
| `2b-h2-turbo` | `2.00B` | `172.3M` | `256 (1+2L)` / `512 (1+1L)` | `20L d=1024 hd=64`, `64E Top-2` | `~8.2 B/chk` | Off (pure H2 baseline) | GB10 128GB |

---

## Empirical Benchmarks

### 1. NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`, BF16, `--compile`)

Measured end-to-end (`seq=8192B`, 4.13 MB amortized Muon+AdamW step; raw JSON in [`docs/pro6000_bench.json`](docs/pro6000_bench.json)):

| Configuration | Compression | Step Throughput | BPE-Tok Equiv/s* | Daily Volume | 20B (90 GB) ETA | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| 2B H2 Baseline (`bs=24`) | `9.79 B/chk` | `737.8 KB/s` | `190.2K tok/s` | `16.43 B/day` | `1.22 days` | `32.6 GB` |
| 2B + JEPA + GDN-MoD (`bs=32`) | `9.99 B/chk` | `836.2 KB/s` | `215.5K tok/s` | `18.62 B/day` | `1.07 days` | `37.8 GB` |
| **2B 12B + JEPA + GDN-MoD (`bs=48`)** | **`12.59 B/chk`** | **`947.1 KB/s`** | **`244.1K tok/s`** | **`21.09 B/day`** | **`0.95 days (22.8h)`** | **`47.8 GB`** |
| **7.54B-A515M + JEPA + GDN-MoD (`bs=16`)** | **`12.23 B/chk`** | **`419.4 KB/s`** | **`108.1K tok/s`** | **`9.34 B/day`** | **`2.14 days`** | **`~65 GB`** |

*\*Converted using our live bilingual corpus empirical rate (`3.88–3.91 UTF-8 bytes / BPE token`).*

### 2. From-Scratch Training Validation on NVIDIA GB10 (`sm_121`, `2b-h2-turbo`)

- Throughput: **`102–107 KB/s`** (`~27.5K BPE-tok/s`, `~1.9×` faster than a matched BPE `Qwen3.5-MoE` 2B-A0.2B baseline on the same GB10).
- **Step 1,000 (`1.06B` BPE-equiv tok, 4.6% of 20B schedule)**:
  - Held-out 16-domain validation **`AVG = 1.3008 BPB`** (`JA = 1.1990`, `EN = 1.6975`, `CODE = 1.5144`).
  - **JBLiMP (Japanese grammatical minimal pairs)**: **`72.51%`** (random = `50.0%`), with fluent, zero-mojibake Japanese text generation directly from raw UTF-8 bytes.

---

## Quickstart

```bash
# Install in editable mode
pip install -e .

# 1. Run core unit verification suite (causality, batch isolation, Triton kernels, EMA, Muon)
python -m byteweave.selftest

# 2. Run full 10-check V5 / SFT / GRPO / UTF-8 / Pareto verification suite
python -m byteweave.bench_blackwell --verify

# 3. Benchmark throughput on Blackwell (gb10_safe / pro6000_pareto / pro6000)
python -m byteweave.bench_blackwell --bench --profile pro6000_pareto

# 4. Launch production pretraining (2B or 7.5B Pareto preset)
python -m byteweave.train \
  --preset 2b-pareto \
  --data_root /path/to/corpus \
  --tokenizer_json /path/to/tokenizer.json \
  --seq_bytes 8192 --micro_bs 32 --batch_bytes 4194304 \
  --total_bytes 90000000000 --lr 1.0e-3 --warmup_steps 150 --decay_frac 0.15 \
  --compile --resume auto \
  --out ./runs/byteweave_2b_pareto
```

### Technical Documentation

- [`docs/CARBON_AUDIT.md`](docs/CARBON_AUDIT.md) — Deep mathematical, systems, SFT, and GRPO audit notes (all P0/P1 findings fixed and verified).
- [`docs/PRO6000_ROADMAP.md`](docs/PRO6000_ROADMAP.md) — Scaling analysis and RTX PRO 6000 Blackwell training roadmap.
- [`docs/pro6000_bench.json`](docs/pro6000_bench.json) — Raw RTX PRO 6000 Blackwell 96 GB benchmark measurements.

---

## Acknowledgements & Inspiration

ByteWeave is an independent architecture inspired by and built upon ideas from the open research community:

- **[Pixel (`Summer110622/Pixel`)](https://github.com/Summer110622/Pixel)** — sparked our initial tokenizer-free language modeling experiments.
- **H-Net** — hierarchical dynamic chunking and causal EMA dechunking for end-to-end byte-level sequence compression.
- **Qwen3.5 / Gated DeltaNet & Flash Linear Attention (`fla`)** — 3:1 linear-recurrent + full-attention hybrid backbone design.
- **DeepSeek-V3** — Auxiliary-Loss-Free dynamic routing bias for fine-grained Sparse MoE load balancing.
- **Mixture-of-Depths (MoD) & [Foveated-HyperPixel](https://huggingface.co/Negix/Foveated-HyperPixel-300M-Base)** — selective compute allocation and latent multi-step JEPA auxiliary objectives.

## License

ByteWeave is released under the [MIT License](LICENSE).
