# ByteWeave

[English](README.md) | **日本語**

**トークナイザ不要（Tokenizer-Free）の階層型バイトレベル言語モデル・アーキテクチャ**

**ByteWeave** は、BPE・WordPiece・SentencePiece などのサブワード語彙を一切使わず、生の UTF-8 バイト列（`0..255`）から直接エンドツーエンドで学習・推論する言語モデル・アーキテクチャです。  
**2段階の動的階層 H-Net** によって意味境界ごとにバイト列を自動圧縮し、**3:1 Gated DeltaNet / Gated Full-Attention Sparse MoE** バックボーン、**GDN 状態保持型 Selective Mixture-of-Depths（MoD）**、**可変長チャンク空間 JEPA** を、ゼロパディング **C++17 / Triton / `torch.compile`** スタック上で超高速に実行します。

> ByteWeave は BPE トークナイザも固定長 RGB 3バイトパッキングも使用しません。入力バイト列は学習された厳密因果（strictly causal）境界ルータによって動的にチャンク化されます。

---

## アーキテクチャ概要

```text
生 UTF-8 バイト列 (B × L, 例: 8,192 bytes)
  │
  ▼  Stage 0 — バイト局所シェル (d0 = 384, Conv4+SiLU + SWA w=128, 非対称 1+2層)
  │  └─ スケール不変・正規分位ルータ ＋ UTF-8 先頭バイト因果プライア (~3.0 B/chk)
  ▼  Stage 1 — サブワード局所シェル (d1 = 512 / 768, Conv4+SiLU + SWA w=256, 非対称 1+2層)
  │  └─ 学習済み意味チャンクルータ (~3.2 subwords/chk → 合計 ~9.6 Bytes/chunk 圧縮)
  ▼  Stage 2 — Varlen ゼロパディング・ハイブリッド Sparse MoE バックボーン (20層〜24層)
  │  ├─ 3:1 Gated DeltaNet (線形 O(N) 再帰メモリ) ＋ Gated Full Attention
  │  ├─ 64 Routed Experts (Top-2, Aux-Loss-Free 動的バイアス) ＋ Sigmoid Shared Expert
  │  ├─ GDN 状態保持型 Selective MoD (全チャンクで GDN 状態更新、上位 11/16 のみ MoE FFN へ)
  │  └─ Varlen マルチステップ・チャンク空間 JEPA 補助目的関数 (h = 1..2, WSD 減衰対応)
  ▼  Stage 1 & Stage 0 因果 EMA 展開 ＋ 非対称局所デコーダ (2層)
  │
  ▼  L2 常駐 32K タイル化 Byte LM Head (語彙サイズ 260: 256 UTF-8 バイト + EOS/PAD/BOS)
```

### 主な技術・システム上の特徴

- **ゼロパディング Varlen コンパイル（[`byteweave/kernels.py`](byteweave/kernels.py), [`byteweave/modeling.py`](byteweave/modeling.py)）**:
  - 静的グリッド Triton `triton_varlen_conv4_silu`（`@torch.library.custom_op`、グラフ分断ゼロ）、アトミック演算ゼロの `triton_moe_combine_top2`、Blackwell (`sm_120`/`sm_121`) 向け `safe_grouped_mm` 逆伝播ガード、文書境界・`EOS_BYTE` でハードリセットする 2段並列厳密 `triton_flat_ema`、単一起動 `triton_causal_chunk_plan` を実装。
  - バケット整列した静的バッファと小分割ダミーテール（`K_TAIL_SEGS=16`）により、`torch.compile` が 1回で安定コンパイルされ eager フォールバックを防ぎます。
- **GDN 状態保持型 Selective MoD**:
  - 通常の MoD のようにブロック丸ごとスキップして再帰メモリを欠落させるのではなく、**全チャンク（100%）で GDN / Attention ミキサを必ず更新**し、GDN 層の重い **MoE FFN 部分のみ**に Top-$k$ ルーティングを適用します（`bias=False`、`1e-3 * r²` z-loss、単位中心 `1 + 0.5*tanh(r)` ゲート、`pos_weight=(1-c)/c` 較正済み因果予測器）。
- **SFT・GRPO / RLVR に標準対応**:
  - コンパイル済みタイル化 CE + z-loss で SFT プロンプト `-100` マスクと `PAD_BYTE` 右パディングを同時処理し、パディング領域でのダミーチャンク生成（`pad_spawns`）を完全に `0` に抑制。
  - `model.freeze_routers_for_rl()` と `mod_use_causal_mask_in_train=True` により、GRPO/PPO 重要度サンプリング比に必要な **学習時・推論時ログ確率の厳密一致（`max_diff = 0.00e+00`）** を保証。
  - RFC-3629 準拠の 4状態 UTF-8 デコードマスク `ByteWeaveForCausalLM.utf8_allowed_next_bytes()` を内蔵し、文字化け・不正バイト列の生成を構造的に防止。
- **ゼロオーバーヘッドなデータ供給と最適化（[`byteweave/dataset.py`](byteweave/dataset.py), [`byteweave/fast_byte_loader.cpp`](byteweave/fast_byte_loader.cpp), [`byteweave/muon.py`](byteweave/muon.py)）**:
  - C++17 + OpenMP オンザフライ・シャードデコーダ（追加ディスク消費 `0 GB`、エポック毎の位相ジッタ、非同期ピンメモリ先読み、統合メモリ環境向けの定期 `POSIX_FADV_DONTNEED` ページキャッシュ解放）。
  - 3D バッチ化 Newton-Schulz **Muon** ＋ Foreach **AdamW** ＋ Triton BF16 確率的丸め（Stochastic Rounding）。

---

## 検証済みプリセット（パレート最適構成）

| プリセット | 総パラメータ | アクティブ | 局所シェル (`d0` / `d1`) | バックボーン | 圧縮率 | MoD / JEPA | 推奨ハードウェア |
|---|---:|---:|---|---|---:|---|---|
| **`2b-pareto`** | `2.01B` | `177.8M` | `384 (1+2層)` / `512 (1+2層)` | `20層 d=1024 hd=64`, `64E Top-2` | `~9.6 B/chk` | `GDN-MoD 11/16`, `JEPA 0.05→0.01` | GB10 / RTX PRO 6000 |
| **`7.5b-pareto`** | `7.55B` | `527.8M` | `384 (1+2層)` / `768 (1+2層)` | `24層 d=1536 hd=128`, `64E Top-2` | `~9.6 B/chk` | `GDN-MoD 11/16`, `JEPA 0.05→0.01` | **RTX PRO 6000 96GB** / B200 |
| `2b-h2-turbo` | `2.00B` | `172.3M` | `256 (1+2層)` / `512 (1+1層)` | `20層 d=1024 hd=64`, `64E Top-2` | `~8.2 B/chk` | オフ（純 H2 ベースライン） | GB10 128GB |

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

# 1. コア単体検証スイート（厳密因果性・バッチ分離・Tritonカーネル・EMA・Muon）
python -m byteweave.selftest

# 2. V5 / SFT / GRPO / UTF-8マスク / パレート構成 全10項目の厳密検証
python -m byteweave.bench_blackwell --verify

# 3. Blackwell スループット計測（gb10_safe / pro6000_pareto / pro6000）
python -m byteweave.bench_blackwell --bench --profile pro6000_pareto

# 4. 本番事前学習の起動（2b-pareto または 7.5b-pareto）
python -m byteweave.train \
  --preset 2b-pareto \
  --data_root /path/to/corpus \
  --tokenizer_json /path/to/tokenizer.json \
  --seq_bytes 8192 --micro_bs 32 --batch_bytes 4194304 \
  --total_bytes 90000000000 --lr 1.0e-3 --warmup_steps 150 --decay_frac 0.15 \
  --compile --resume auto \
  --out ./runs/byteweave_2b_pareto
```

### 技術ドキュメント

- [`docs/CARBON_AUDIT.md`](docs/CARBON_AUDIT.md) — 数学・システム・SFT・GRPO の詳細監査記録（P0/P1 指摘事項はすべて修正・検証済み）
- [`docs/PRO6000_ROADMAP.md`](docs/PRO6000_ROADMAP.md) — スケーリング分析および RTX PRO 6000 Blackwell 向け検証ロードマップ
- [`docs/pro6000_bench.json`](docs/pro6000_bench.json) — RTX PRO 6000 Blackwell 96 GB 実測ベンチマーク生データ

---

## 謝辞・インスピレーション（Acknowledgements）

ByteWeave はオープンソース研究コミュニティの知見に着想を得て独立に設計・実装されたアーキテクチャです：

- **[Pixel (`Summer110622/Pixel`)](https://github.com/Summer110622/Pixel)** — トークナイザ不要の言語モデル研究を始めるきっかけとなったプロジェクト
- **H-Net** — 動的階層チャンキングと因果 EMA デチャンキングによるエンドツーエンドのバイト列圧縮
- **Qwen3.5 / Gated DeltaNet & Flash Linear Attention (`fla`)** — 3:1 線形再帰＋Full Attention ハイブリッド・バックボーン構造
- **DeepSeek-V3** — 補助損失不要（Auxiliary-Loss-Free）動的バイアスによる細粒度 Sparse MoE 負荷分散
- **Mixture-of-Depths (MoD) & [Foveated-HyperPixel](https://huggingface.co/Negix/Foveated-HyperPixel-300M-Base)** — 選択的計算配分および潜在空間マルチステップ JEPA 補助目的関数

## ライセンス

ByteWeave は [MIT License](LICENSE) の下で公開されています。
