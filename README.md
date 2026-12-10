# ByteWeave

**English** | [日本語](README.ja.md)

**Tokenizer-Free Hierarchical Byte-Level Language Model Architecture**

ByteWeave is an end-to-end **tokenizer-free** language model architecture that operates directly on raw UTF-8 byte streams — weaving them through a **2-Stage Dynamic Hierarchical H-Net** into a **3:1 Gated DeltaNet / Gated Full-Attention Sparse MoE** backbone with **GDN-Preserving Selective Mixture-of-Depths (MoD)**, **Varlen Chunk-Space JEPA**, and a **3-Tier Multi-Rate Incremental Inference Cache**, executed on a zero-pad **C++17 / Triton / `torch.compile`** stack.

> ByteWeave does **not** use BPE, WordPiece, SentencePiece, or fixed RGB byte-triplet packing. Every input byte (`0..255`) is dynamically segmented end-to-end by learned causal boundary routers.

---

## Architecture Overview

```text
Raw UTF-8 Bytes (B × L, e.g. 8192 bytes)
  │  (Optional V6: Context-Gated Causal Rolling {3,6}-gram Hash + Sub-Doc cu0 Isolation)
  ▼  Stage 0 — Byte Local Shell (d0 = 384, Conv4+SiLU + SWA w=128, 1+2L asymmetric)
  │  └─ Scale-Invariant Normal-Quantile Router + UTF-8 Lead/Codepoint-End Causal Prior (~3.0 B/chk)
  ▼  Stage 1 — Subword Local Shell (d1 = 512 or 768, Conv4+SiLU + SWA w=256, 1+2L)
  │  └─ Learned Semantic Chunk Router + 2-Slot Completed-Span Causal Pooling (~9.6 Bytes/chunk total!)
  ▼  Stage 2 — Varlen Zero-Pad Hybrid Sparse MoE Backbone (20L–24L)
  │  ├─ 3:1 Gated DeltaNet (linear O(N) recurrent memory, optional β ∈ (0, 2)) + Gated Full Attention
  │  ├─ 64 Routed Experts (Top-2, Sigmoid/Softmax Aux-Loss-Free bias) + Sigmoid Shared Expert
  │  ├─ GDN-Preserving Selective MoD (100% chunks update GDN state; exact Top-11/16 enter MoE FFN)
  │  └─ Varlen Action-Conditioned Multi-Step Chunk-Space JEPA (h = 1..2, WSD-decayed)
  ▼  Stage 1 & Stage 0 Causal EMA Dechunking + Asymmetric Local Decoders (2L)
  │
  ▼  SRAM/L2-Resident V=260 Single-Pass Fused Linear-CE-ZLoss Head (0 B logit HBM materialization!)
```

### Core Systems & Mathematical Innovations

- **Zero-Pad Varlen & SRAM-Fused Kernels (`byteweave/kernels.py`, `byteweave/modeling.py`)**:
  - Single-pass SRAM/L2-resident `V=260` **Fused Linear-CE-ZLoss** (`64`-wide V-subtile BF16 Tensor Core / FP32-accum backward fitting strictly within Blackwell's 99 KiB shared memory limit, storing only `1D lse[N]` with 0 B `[N, 260]` logit HBM traffic), 2-pass 64-expert **Triton Counting-Sort + Zero-Atomic Gather/Combine**, fused **BF16 SwiGLU** (`triton_swiglu_checkpointed`), static-grid `triton_varlen_conv4_silu`, Blackwell (`sm_120`/`sm_121`) `safe_grouped_mm` zero-expert guard, 2-level exact parallel `triton_flat_ema`, and single-launch `triton_causal_chunk_plan`.
  - Bucket-aligned static compile buffers with multi-segment dummy tails (`K_TAIL_SEGS=16`) and `total_m`-calibrated MoD targets (`in_topk` positive rate strictly `== mod_capacity`, zero padding inflation).
- **Split-GateUp SYRK-NS4 Muon & Unbiased BF16 Accumulation (`byteweave/muon.py`)**:
  - Zero-copy `.gate_up_proj` `(E, 2I, D) -> (2E, I, D)` split orthogonalization + Triton batched lower-triangular `SYRK` (`A = X @ X.mT` & `B = bA + cA²`) + **4-step Chebyshev-Remez polynomial with `$L_8$` Schatten upper-bound pre-scaling** (`2.48×–3.42×` fewer Expert NS FLOPs and `3–5×` lower singular-value error than 5-step Jordan).
  - Zero-HBM-mutation `compute_grad_norm_and_scale` (`grad_scale` absorbed directly into optimizer step) and `+0 GB` VRAM Philox stochastic-rounding micro-step `SRGradAccumulator` (`--sr_grad_accum`).
- **3-Tier Multi-Rate Incremental Cache & Lossless Self-Speculative Decoding**:
  - `ByteWeaveIncrementalCache` updates Stage 0 at byte rate (`O(1)` ring buffers), Stage 1 only on `b_real0` (`~1/3` of bytes), and the 20/24-layer Backbone **only on `b_real0 & b_real1` (`~1/9.6` of bytes)** — requiring just **`37.8 MiB` (`2B`) / `94.4 MiB` (`7.5B`)** total cache at `128 KiB` UTF-8 context (`2.25×` smaller than 3:1 Hybrid BPE, `8.5×` smaller than Full-Attn BPE) with exact logit parity against parallel `forward`.
  - Built-in 4 KiB 8-state RFC-3629 UTF-8 GPU DFA lookup table + optional lossless **Intra-Chunk Self-Speculative Decoding** (`speculative_k > 0`; default `speculative_k=0` uses the pure 3-tier multi-rate cache which already skips Stage 2 inside chunks).
- **SFT & GRPO / RLVR Ready Out of the Box**:
  - Simultaneous SFT prompt `-100` masking + `PAD_BYTE` right-padding + `0` dummy chunk spawns in pad tails.
  - `model.freeze_routers_for_rl()` guaranteeing **exact `0.00e+00` train/eval log-prob parity** for GRPO/PPO importance sampling.

---

## Verified Presets (Pareto Frontier)

| Preset | Total Params | Active Params | Local Shells (`d0` / `d1`) | Backbone | Compression | V6 / MoD / JEPA | Target Hardware |
|---|---:|---:|---|---|---:|---|---|
| **`2b-v6`** | `2.02B` | `191.2M` | `384 (1+2L)` / `512 (1+2L)` | `20L d=1024 hd=128`, `64E Top-2` | `~9.6 B/chk` | Sub-Doc `cu0`, 2-Slot Pool, CP-End, Sigmoid MoE, `β∈(0,2)` | GB10 / PRO 6000 |
| **`7.5b-v6`** | `7.57B` | `553.9M` | `384 (1+2L)` / `768 (1+2L)` | `24L d=1536 hd=128`, `64E Top-2` | `~9.6 B/chk` | All V6 flags + Local-Shell SAC | **RTX PRO 6000 96GB** / B200 |
| `2b-pareto` (V5) | `2.01B` | `177.8M` | `384 (1+2L)` / `512 (1+2L)` | `20L d=1024 hd=64`, `64E Top-2` | `~9.6 B/chk` | `GDN-MoD 11/16`, `JEPA 0.05→0.01` | GB10 / PRO 6000 |
| `7.5b-pareto` (V5) | `7.55B` | `527.8M` | `384 (1+2L)` / `768 (1+2L)` | `24L d=1536 hd=128`, `64E Top-2` | `~9.6 B/chk` | `GDN-MoD 11/16`, `JEPA 0.05→0.01` | **RTX PRO 6000 96GB** / B200 |
| `2b-h2-turbo` | `2.00B` | `172.3M` | `256 (1+2L)` / `512 (1+1L)` | `20L d=1024 hd=64`, `64E Top-2` | `~8.2 B/chk` | Off (pure H2 baseline) | GB10 128GB |

*All V6 structural additions in `ByteWeaveConfig` default to `False` / legacy values so existing V4 and V5 checkpoints load with 100% `strict=True` compatibility.*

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

# 1. Run core unit verification suite (causality, Triton kernels, Split-SYRK-NS4 Muon, V6 doc isolation, 3-Tier Cache)
python -m byteweave.selftest

# 2. Run full 12-check V5 / V6 / SFT / GRPO / UTF-8 DFA / Multi-Rate Cache verification suite
python -m byteweave.bench_blackwell --verify

# 3. Benchmark throughput on Blackwell (gb10_safe / pro6000_pareto / pro6000)
python -m byteweave.bench_blackwell --bench --profile pro6000_pareto

# 4. Launch production pretraining (2B or 7.5B V6 / V5 Pareto preset)
python -m byteweave.train \
  --preset 2b-v6 \
  --data_root /path/to/corpus \
  --tokenizer_json /path/to/tokenizer.json \
  --seq_bytes 8192 --micro_bs 32 --batch_bytes 4194304 \
  --total_bytes 90000000000 --lr 1.0e-3 --warmup_steps 150 --decay_frac 0.15 \
  --sr_grad_accum --compile --resume auto \
  --out ./runs/byteweave_2b_v6
```

### Technical Documentation

- [`docs/CARBON_AUDIT.md`](docs/CARBON_AUDIT.md) — Deep mathematical, systems, SFT, and GRPO audit notes (all P0/P1 findings fixed and verified).
- [`docs/PRO6000_ROADMAP.md`](docs/PRO6000_ROADMAP.md) — Scaling analysis and RTX PRO 6000 Blackwell training roadmap.
- [`docs/pro6000_bench.json`](docs/pro6000_bench.json) — Raw RTX PRO 6000 Blackwell 96 GB benchmark measurements.

---

## Acknowledgements & Inspiration

ByteWeave is an independent architecture inspired by and built upon ideas from the open research community:

- **[Pixel (`Summer110622/Pixel`)](https://github.com/Summer110622/Pixel)** — sparked our initial tokenizer-free language modeling experiments.
- **H-Net / BLT / Bolmo** — hierarchical dynamic chunking, causal EMA dechunking, and byte-level representation learning.
- **Qwen3.5 / Gated DeltaNet & Flash Linear Attention (`fla`)** — 3:1 linear-recurrent + full-attention hybrid backbone design.
- **DeepSeek-V3 & SonicMoE** — Auxiliary-Loss-Free dynamic routing bias and zero-atomic counting-sort MoE execution.
- **Mixture-of-Depths (MoD), NextLat & [Foveated-HyperPixel](https://huggingface.co/Negix/Foveated-HyperPixel-300M-Base)** — selective compute allocation and action-conditioned latent multi-step JEPA auxiliary objectives.

## License

ByteWeave is released under the [MIT License](LICENSE).
