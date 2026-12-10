# ByteWeave

[English](README.md) | **日本語**

**トークナイザ不要（Tokenizer-Free）の階層型バイトレベル言語モデル・アーキテクチャ**

**ByteWeave** は、BPE・WordPiece・SentencePiece などのサブワード語彙を一切使わず、生の UTF-8 バイト列（`0..255`）から直接エンドツーエンドで学習・推論する言語モデル・アーキテクチャです。  
**2段階の動的階層 H-Net** によって意味境界ごとにバイト列を自動圧縮し、**3:1 Gated DeltaNet / Gated Full-Attention Sparse MoE** バックボーン、**GDN 状態保持型 Selective Mixture-of-Depths（MoD）**、**可変長チャンク空間 JEPA**、および **3層マルチレート推論キャッシュ** を、ゼロパディング **C++17 / Triton / `torch.compile`** スタック上で超高速に実行します。

> ByteWeave は BPE トークナイザも固定長 RGB 3バイトパッキングも使用しません。入力バイト列は学習された厳密因果（strictly causal）境界ルータによって動的にチャンク化されます。

---

## アーキテクチャ概要

```text
生 UTF-8 バイト列 (B × L, 例: 8,192 bytes)
  │  (V6 オプション: 文脈ゲート付き因果ローリング {3,6}-gram ハッシュ ＋ サブ文書 cu0 完全分離)
  ▼  Stage 0 — バイト局所シェル (d0 = 384, Conv4+SiLU + SWA w=128, 非対称 1+2層)
  │  └─ スケール不変・正規分位ルータ ＋ UTF-8 先頭/コードポイント終端因果プライア (~3.0 B/chk)
  ▼  Stage 1 — サブワード局所シェル (d1 = 512 / 768, Conv4+SiLU + SWA w=256, 非対称 1+2層)
  │  └─ 学習済み意味チャンクルータ ＋ 2スロット完了スパン因果プーリング (合計 ~9.6 Bytes/chunk 圧縮)
  ▼  Stage 2 — Varlen ゼロパディング・ハイブリッド Sparse MoE バックボーン (20層〜24層)
  │  ├─ 3:1 Gated DeltaNet (線形 O(N) 再帰メモリ, オプション β ∈ (0, 2)) ＋ Gated Full Attention
  │  ├─ 64 Routed Experts (Top-2, Sigmoid/Softmax Aux-Loss-Free 動的バイアス) ＋ Sigmoid Shared Expert
  │  ├─ GDN 状態保持型 Selective MoD (全チャンクで GDN 状態更新、実チャンク上位 11/16 のみ MoE FFN へ)
  │  └─ Varlen Action-Conditioned マルチステップ・チャンク空間 JEPA (h = 1..2, WSD 減衰対応)
  ▼  Stage 1 & Stage 0 因果 EMA 展開 ＋ 非対称局所デコーダ (2層)
  │
  ▼  SRAM/L2 常駐 V=260 単一パス融合 Linear-CE-ZLoss ヘッド (ロジット HBM 書き出し 0 B!)
```

### 主な技術・システム上の特徴

- **ゼロパディング Varlen & SRAM 完全融合カーネル（[`byteweave/kernels.py`](byteweave/kernels.py), [`byteweave/modeling.py`](byteweave/modeling.py)）**:
  - `V=260` `lm_head.weight`（`195 KiB`）の L2 常駐性を活かした単一パス **Fused Linear-CE-ZLoss**（Blackwell 99 KiB 共有メモリ内に収まる `64` 幅 V サブタイル BF16 Tensor Core / FP32 累積逆伝播、`1D lse[N]` のみ保存し `[N, 260]` ロジットの HBM 書き出し 0 B）、64 Expert 2パス **Triton Counting-Sort ＋ ゼロアトミック Gather/Combine**、融合 **BF16 SwiGLU**（`triton_swiglu_checkpointed`）、静的グリッド `triton_varlen_conv4_silu`、Blackwell (`sm_120`/`sm_121`) `safe_grouped_mm` ガード、2段並列厳密 `triton_flat_ema`、単一起動 `triton_causal_chunk_plan` を実装。
  - `total_m` 実チャンク数に厳密較正された Selective MoD（ダミーテールによる選択枠の水増しを排除しつつ静的 `k_buf` 形状で Dynamo 再コンパイルゼロを維持）。
- **Split-GateUp SYRK-NS4 Muon ＆ 無偏 BF16 確率的丸め勾配蓄積（[`byteweave/muon.py`](byteweave/muon.py)）**:
  - `.gate_up_proj` のゼロコピー `(E, 2I, D) -> (2E, I, D)` 分割直交化 ＋ 下三角のみ計算する Triton バッチ化 `SYRK`（`A = X @ X.mT` および `B = bA + cA²`）＋ **`$L_8$` シャッテン上界動的スケーリング付き 4段 Chebyshev-Remez 多項式** により、Expert Newton-Schulz FLOPs を **`2.48〜3.42倍` 削減** しつつ直交化誤差を 5段 Jordan 比 `3〜5分の1` に低減。
  - `.grad` のインプレース書き換えを省略するゼロ同期 `compute_grad_norm_and_scale` と、追加 VRAM `+0 GB` で BF16 マイクロバッチ加算の桁落ちを防ぐ `SRGradAccumulator`（`--sr_grad_accum`）を搭載。
- **3層マルチレート・インクリメンタル推論キャッシュ ＆ 無損失自己投機的デコーディング**:
  - `ByteWeaveIncrementalCache` により、Stage 0 は毎バイト `O(1)` リング更新、Stage 1 は `b_real0` 発火時のみ（約 `1/3` 頻度）、重い 20/24層バックボーンは **`b_real0 & b_real1` 同時発火時のみ（約 `9.6` バイトに1回）** 起動。`128 KiB` UTF-8 コンテキスト時の総キャッシュ容量は **`37.8 MiB`（`2B`）/ `94.4 MiB`（`7.5B`）**（同規模 3:1 Hybrid BPE 比 `2.25倍`、Full-Attn BPE 比 `8.5倍` 省メモリ）で並列 `forward` と厳密一致します。
  - `4 KiB` の 8状態 RFC-3629 UTF-8 GPU DFA テーブルと、オプションの無損失 **Intra-Chunk Self-Speculative Decoding**（`speculative_k > 0`。既定の `speculative_k=0` はチャンク内で Stage 2 を呼ばない純 3層マルチレートキャッシュを使用）を内蔵。
- **SFT・GRPO / RLVR に標準対応**:
  - SFT プロンプト `-100` マスクと `PAD_BYTE` 右パディングの同時処理およびパディング領域のダミーチャンク生成 `0` 抑制。
  - `model.freeze_routers_for_rl()` により、GRPO/PPO 重要度サンプリング比に必要な **学習時・推論時ログ確率の厳密一致（`max_diff = 0.00e+00`）** を保証。

---

## 検証済みプリセット（パレート最適構成）

| プリセット | 総パラメータ | アクティブ | 局所シェル (`d0` / `d1`) | バックボーン | 圧縮率 | V6 / MoD / JEPA | 推奨ハードウェア |
|---|---:|---:|---|---|---:|---|---|
| **`2b-v6`** | `2.02B` | `191.2M` | `384 (1+2層)` / `512 (1+2層)` | `20層 d=1024 hd=128`, `64E Top-2` | `~9.6 B/chk` | サブ文書 `cu0` 分離, 2-Slot Pool, CP終端, Sigmoid MoE, `β∈(0,2)` | GB10 / RTX PRO 6000 |
| **`7.5b-v6`** | `7.57B` | `553.9M` | `384 (1+2層)` / `768 (1+2層)` | `24層 d=1536 hd=128`, `64E Top-2` | `~9.6 B/chk` | 全 V6 機構 ＋ 局所シェル SAC | **RTX PRO 6000 96GB** / B200 |
| `2b-pareto` (V5) | `2.01B` | `177.8M` | `384 (1+2層)` / `512 (1+2層)` | `20層 d=1024 hd=64`, `64E Top-2` | `~9.6 B/chk` | `GDN-MoD 11/16`, `JEPA 0.05→0.01` | GB10 / RTX PRO 6000 |
| `7.5b-pareto` (V5) | `7.55B` | `527.8M` | `384 (1+2層)` / `768 (1+2層)` | `24層 d=1536 hd=128`, `64E Top-2` | `~9.6 B/chk` | `GDN-MoD 11/16`, `JEPA 0.05→0.01` | **RTX PRO 6000 96GB** / B200 |
| `2b-h2-turbo` | `2.00B` | `172.3M` | `256 (1+2層)` / `512 (1+1層)` | `20層 d=1024 hd=64`, `64E Top-2` | `~8.2 B/chk` | オフ（純 H2 ベースライン） | GB10 128GB |

*`ByteWeaveConfig` の全 V6 構造フラグはデフォルト `False` / 従来値に設定されているため、既存の V4 / V5 チェックポイントは `strict=True` のまま 100% 後方互換で読み込めます。*

---

## 実測ベンチマーク

### 1. NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`, BF16, `--compile`)

エンドツーエンド実測値（`seq=8,192B`、実 4.13 MB バッチ償却の Muon+AdamW 更新込み。生データ: [`docs/pro6000_bench.json`](docs/pro6000_bench.json)）：

| 構成 | 実測圧縮率 | 学習スループット | BPE トークン換算* | 1日あたり学習量 | 20B (90 GB) 所要時間 | ピーク VRAM |
|---|---:|---:|---:|---:|---:|---:|
| 2B H2 ベースライン (`bs=24`) | `9.79 B/chk` | `737.8 KB/s` | `190.2K tok/s` | `16.43 B/日` | `1.22 日` | `32.6 GB` |
| 2B + JEPA + GDN-MoD (`bs=32`) | `9.99 B/chk` | `836.2 KB/s` | `215.5K tok/s` | `18.62 B/日` | `1.07 日` | `37.8 GB` |
| **2B 12B圧縮 + JEPA + GDN-MoD (`bs=48`)** | **`12.59 B/chk`** | **`947.1 KB/s`** | **`244.1K tok/s`** | **`21.09 B/日`** | **`0.95 日 (22.8時間)`** | **`47.8 GB`** |
| **7.54B-A515M + JEPA + GDN-MoD (`bs=16`)** | **`12.23 B/chk`** | **`419.4 KB/s`** | **`108.1K tok/s`** | **`9.34 B/日`** | **`2.14 日`** | **`~65 GB`** |

*\*日英バイリンガルコーパスの実測比率（`3.88〜3.91 UTF-8 bytes / BPE token`）による換算値。*

### 2. NVIDIA GB10 (`sm_121`) フルスクラッチ事前学習の実測（`2b-h2-turbo`）

- 学習スループット: **`102〜107 KB/s`**（`~27.5K BPE-tok/s` 相当。同一 GB10 上の同規模 BPE `Qwen3.5-MoE` 2B-A0.2B 比で **`約 1.9倍`** のテキスト処理速度）
- **Step 1,000（`1.06B` BPE換算トークン、20B 計画の 4.6% 時点）**:
  - 16ドメイン検証セット **`AVG = 1.3008 BPB`**（`JA = 1.1990` / `EN = 1.6975` / `CODE = 1.5144`）
  - **JBLiMP（日本語文法ミニマルペア評価）**: **`72.51%`**（ランダム `50.0%`）、文字化けゼロの自然な日本語文を生成。

---

## クイックスタート

```bash
# Editable インストール
pip install -e .

# 1. コア単体検証スイート（厳密因果性・Tritonカーネル・Split-SYRK-NS4 Muon・V6文書分離・3層キャッシュ）
python -m byteweave.selftest

# 2. V5 / V6 / SFT / GRPO / UTF-8 GPU DFA / マルチレートキャッシュ 全12項目の厳密検証
python -m byteweave.bench_blackwell --verify

# 3. Blackwell スループット計測（gb10_safe / pro6000_pareto / pro6000）
python -m byteweave.bench_blackwell --bench --profile pro6000_pareto

# 4. 本番事前学習の起動（2b-v6 / 7.5b-v6 / 2b-pareto / 7.5b-pareto）
python -m byteweave.train \
  --preset 2b-v6 \
  --data_root /path/to/corpus \
  --tokenizer_json /path/to/tokenizer.json \
  --seq_bytes 8192 --micro_bs 32 --batch_bytes 4194304 \
  --total_bytes 90000000000 --lr 1.0e-3 --warmup_steps 150 --decay_frac 0.15 \
  --sr_grad_accum --compile --resume auto \
  --out ./runs/byteweave_2b_v6
```

### 技術ドキュメント

- [`docs/CARBON_AUDIT.md`](docs/CARBON_AUDIT.md) — 数学・システム・SFT・GRPO の詳細監査記録（P0/P1 指摘事項はすべて修正・検証済み）
- [`docs/PRO6000_ROADMAP.md`](docs/PRO6000_ROADMAP.md) — スケーリング分析および RTX PRO 6000 Blackwell 向け検証ロードマップ
- [`docs/pro6000_bench.json`](docs/pro6000_bench.json) — RTX PRO 6000 Blackwell 96 GB 実測ベンチマーク生データ

---

## 謝辞・インスピレーション（Acknowledgements）

ByteWeave はオープンソース研究コミュニティの知見に着想を得て独立に設計・実装されたアーキテクチャです：

- **[Pixel (`Summer110622/Pixel`)](https://github.com/Summer110622/Pixel)** — トークナイザ不要の言語モデル研究を始めるきっかけとなったプロジェクト
- **H-Net / BLT / Bolmo** — 動的階層チャンキング、因果 EMA デチャンキング、バイトレベル表現学習
- **Qwen3.5 / Gated DeltaNet & Flash Linear Attention (`fla`)** — 3:1 線形再帰＋Full Attention ハイブリッド・バックボーン構造
- **DeepSeek-V3 & SonicMoE** — 補助損失不要（Auxiliary-Loss-Free）動的バイアスとゼロアトミック Counting-Sort MoE 実行
- **Mixture-of-Depths (MoD), NextLat & [Foveated-HyperPixel](https://huggingface.co/Negix/Foveated-HyperPixel-300M-Base)** — 選択的計算配分および Action-Conditioned 潜在空間マルチステップ JEPA 補助目的関数

## ライセンス

ByteWeave は [MIT License](LICENSE) の下で公開されています。
