# Pixel-V5 / RTX PRO 6000 Blackwell 検証ロードマップ（技術メモ）

> 作成日: 2026-12-09  
> 背景: `Pixel-V4-H2-2B-A0.18B`（GB10 本番稼働中）と第三者実装 `Negix/Foveated-HyperPixel-300M-Base / MiniR1`（B200 1基・4.5h・17.83B tok・1.15M AR tok/s）のコード精読から抽出した、**RTX PRO 6000 Blackwell (96 GB GDDR7)** 導入時の次世代検証計画。

---

## 1. ハードウェア飛躍の見込み（GB10 → RTX PRO 6000 Blackwell）

| 指標 | 現行 GB10 (`sm_121`) | **RTX PRO 6000 Blackwell (`sm_120`)** | 倍率・意味 |
| :--- | :---: | :---: | :--- |
| VRAM | 121 GiB 統合メモリ（CPU/OS共有） | **96 GB 専用 GDDR7** | ホストRAM分離でスワップ凍結リスクゼロ |
| メモリ帯域 | `~273 GB/s` | **`~1,792 GB/s`** | **約 6.5倍**（MoE Gather/Scatter・EMA・Conv4 が劇的加速） |
| BF16 / FP8 演算 | `~100 TF` (BF16) | **`~500+ TF` (BF16) / `~1,000 TF` (FP8)** | **5〜10倍**（さらに NVFP4 も視野） |
| `Pixel-V4-H2-2B` 予想速度 | `~105 KB/s` (`2.4B BPE-tok/日`) | **`~500–700 KB/s` (`11–15B BPE-tok/日`)** | **20B Chinchilla を 1.3〜1.8日、100B 過学習も 1週間以内** |

---

## 2. `Foveated-HyperPixel-300M` 精読から得た知見（長所とトレードオフ）

### 構造の要点（実コード `modeling_foveated_hyperpixel.py` より）
- **語彙**: 実は Tokenizer-Free ではなく `vocab_size = 16,384` の BPE（入力のみ 6×4 グリフCNN `LosslessPixelTokenEmbed`）。
- **U-Net 固定圧縮**: `Enc 2L (d=640)` → **`group_size=4`（4 BPEトークン ≒ 12〜16B を 1 パッチに固定束ね）** → `Trunk 10L (d=1536, 16H)` → `Dec 2L (d=640)`。
- **MoD (Mixture-of-Depths)**: Trunk 中間層で Top-50% のパッチのみ計算し残り 50% をスキップ（推論時は短文精度維持のため `force_full_trunk=True` をデフォルト使用）。
- **補助 JEPA ロス**: Trunk 出力 `z[:, :-2]` から 2パッチ先 `z[:, 2:].detach()` を `SmoothL1Loss(LayerNorm)` で予測（`λ_jepa = 0.15`）。
- **Foveated Optical Memory**: 過去タイルを軽量 Conv1d で粗くスキャンし、Top-K タイルだけ高解像度で Cross-Attention。

### 比較ベンチマーク（同ハーネス評価・公式READMEより）
| Model | Params | JCommonsenseQA (5択) | JMMLU (4択) | JSQuAD F1 | Wiki BPB ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Foveated-HyperPixel 300M (Base 17.8B)` | 329M | **37.7%** | **29.6%** | 16.7 | 1.1675 |
| `Qwen/Qwen2.5-0.5B` | 494M | 32.3% | 28.3% | **36.2** | 1.1372 |
| `cyberagent/open-calm-medium` | 409M | **45.0%** | 27.5% | 31.3 | **0.9742** |
| `cyberagent/open-calm-1b` | 1,422M | 42.7% | **31.2%** | 27.9 | **0.9678** |

**観察されたトレードオフ**:
- 知識・選択系（JCommonsenseQA / JMMLU）は 329M で `Qwen2.5-0.5B` を上回る非常に優秀な効率。
- 一方、**JSQuAD F1 (`16.7`)・Wiki BPB (`1.1675`)** は低下気味。要因は **①固定 `g=4` パッチ化（意味境界と無関係に4トークン束ね）＋ ②MoD 50% スキップ（細部情報の欠落）＋ ③`max_seq_len=1024`** の組み合わせと推測される。
- **仮説**: 私たちの **動的 2段 H-Net（意味境界での可変チャンク化）＋ 64E Sparse MoE（全チャンクを落とさず専門家に配る）＋ `8,192B` 長文** を土台に、以下の V5 要素を慎重に組み合わせれば、**「超高速」と「JSQuAD / 細部抽出精度」の両立**が狙える。

---

## 3. RTX PRO 6000 で検証すべき Pixel-V5 進化アブレーションリスト

### 実験 A：Chunk-Space Auxiliary JEPA Loss（最優先・ほぼゼロコスト）
- **内容**: 2段 H-Net のバックボーン出力 `z`（`M` チャンク）に対し、2層 SiLU MLP (`d -> d/2 -> d`) で **2チャンク先の潜在表現 `z[t+2]` を予測**（ターゲットは `LayerNorm(z[t+2].detach())`、`SmoothL1Loss`、`λ_jepa ∈ {0.05, 0.15}`）。
- **Varlen 因果リーク防止（必須実装）**:
  - 固定長テンソルではなく Zero-Pad Varlen (`cu_bb`) なので、**`seq_id[t] == seq_id[t+2]` かつ間に `EOS_BYTE` を含まないペアのみ**にマスクを掛ける（`selftest` で `fut_diff == 0.00e+00` 厳密検証）。
- **期待効果**: バイト単位の局所予測だけでなく、チャンク空間と H-Net 境界ルータに「文脈・意味レベルの先読み表現」を直接付与。計算コスト増は `< 0.5%`。

### 実験 B：GDN-Preserving Selective MoD（MoD の弱点を潰したハイブリッド間引き）
- **課題**: 素の MoD は Attention も丸ごとスキップするため、精密抽出（JSQuAD）や推論時の整合性（`force_full_trunk=True` 問題）が出やすい。
- **V5 提案（2パターン比較）**:
  1. **FFN-Only MoD（状態維持型）**: 15層の GDN 線形再帰は全チャンクで更新しつつ（状態欠落ゼロ！）、重い **MoE FFN 層だけ Top-50%〜75% の難チャンクに通す**。5層の Full Attention は常に 100% Dense 維持。
  2. **Selective-Layer MoD**: GDN+MoE 中間層（例: 偶数層）だけ `capacity = 0.65` でスキップし、`aux_router` の推論時閾値キャリブレーションを検証。
- **期待効果**: 精度劣化（特に JSQuAD / JBLiMP）を最小化しつつ、さらに **`1.35x〜1.7x` の高速化**。

### 実験 C：動的 H-Net 圧縮率スイープ（`8.4` vs `12.0` vs `16.0 B/chk` × JEPA）
- **背景**: 現行 `2b-h2-turbo` は `3.0 × 2.8 = 8.4 B/chk`（≒ `2.2 BPE-tok/chk`）。一方 `Foveated-HyperPixel` は `12〜16 B/patch`。
- **検証**: PRO 6000 で同一計算時間（例：各 2時間）の比較実験を実施：
  - `8.4 B/chk` (`3.0 × 2.8`) — 現行ベースライン
  - `12.0 B/chk` (`3.0 × 4.0`) ＋ JEPA
  - `16.0 B/chk` (`4.0 × 4.0`) ＋ JEPA
- **評価軸**: 16ドメイン BPB / **JBLiMP** / **JCommonsenseQA** / **JMMLU** / **JSQuAD F1**（特に `JSQuAD` が落ちずに速度がどこまで伸びるかのパレート最適点を探る）。

### 実験 D：Blackwell (`sm_120`) FP8 / NVFP4 学習解禁
- **FP8**: PRO 6000 の高帯域＋FP8 Tensor Core で、20L バックボーン（Dense投影＋MoE Grouped GEMM）を FP8 化（現行 GB10 の 2B では帯域・eagerオーバーヘッドが勝ったが、`sm_120`＋大バッチ／大モデルでは実測 1.5〜1.8× 狙い）。
- **NVFP4**: `cuDNN >= 9.21` / PyTorch の Blackwell Grouped FP4 Backward 対応状況を確認し、RHT + Stochastic Rounding 付き NVFP4 学習（特に 8B〜16B MoE 展開時）を再検証。

### 実験 E：Foveated Long-Context Memory（超長文 `64KB〜256KB` 対応）
- 現行の `15L GDN + 5L Full Attn (8,192B)` に加え、`Foveated-HyperPixel` 型の粗タイル検索＋Top-K ズーム Cross-Attention（または外部チャンクキャッシュ検索）を組み合わせた 64K〜256K バイト Needle-in-a-Haystack 検証。

### 実験 F：モデル規模の次ステップ候補（PRO 6000 96 GB 向け）
1. **`Pixel-V5-2B-A0.2B` 過学習（50B〜100B BPE-tok 相当）**: コンシューマー推論最速クラスの高密度バイリンガル完全バイトモデル（PRO 6000 で約 3〜6日）。
2. **`Pixel-V5-8B-A0.6B` / `16B-A1.5B` フルスクラッチ MoE**: 96 GB 専用 VRAM を活かした本格スケール（FP8/NVFP4 併用）。
3. **既存大規模 MoE 移植（`Gemma-4-26B-A4B` Base 等）＋ V5 動的H-Net + JEPA**: Theta/Graft アプローチとの融合検証。

---

## 4. 現行ベースライン参照値（2026-12-09 時点）
- **GB10 `Pixel-V4-H2-2B-A0.18B`（Run #2 稼働中）**:
  - `2.0007B total / 172.25M active`, `2-Stage H-Net (8.4 B/chk)`, `64E Top-2 MoE`, `15L GDN + 5L FullAttn`, `seq=8,192B`
  - 速度: `104.5 KB/s`（`27.5K BPE-tok/s` = `2.38B BPE-tok/日`, VRAM `58.9 GB` 安定）
  - 進捗: Step 350 (`0.37B tok`) で Train BPB `2.2292`、MoE entropy `0.858` / dead `3.75%`
- **ローカル RTX 5060 Ti `Pixel-V3-282M`（72h Flagship 稼働中）**:
  - `281.6M Dense`, `58.9 KB/s` (`33.2 TFLOPS`), `9.80h / 72h`, Best held-out `AVG 1.1332 BPB` (`EN 1.1687 / JA 1.0976`)

---

## 5. RTX PRO 6000 Blackwell (96 GB, `sm_120`, PyTorch 2.14.1+cu130) 実測スループット結果（2026-12-09 計測済）

Colab G4（`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97,887 MiB`, `FLA=0.6.0`, `torch.compile`, 実4.13 MBバッチ償却 Muon+AdamW 込み）で計測（検証5項目すべて `0.00e+00` PASS、`3.10 CU` 消費で即停止済、詳細: `pro6000_bench.json`）：

| Config | 規模 | 実測 `B/chk` | 実測 `KB/s` (純 `Fwd+Bwd`) | `BPE-tok/s` | `B-tok/日` | **20B ETA** | VRAM |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **GB10 現行 (`V4 2B`)** | `2.00B/A172M` | `~8.0` | `104.5` | `27,500` | `2.38` | `9.60d` | `58.9 GB` |
| `v4_2b_8.4b_bf16_bs24` | `2.00B/A172M` | `9.79` | **`737.8`** (`775.5`) | **`190,167`** | **`16.43`** | **`1.22d`** | `32.6 GB` |
| `v4_2b_8.4b_bf16_bs32` | `2.00B/A172M` | `9.82` | **`713.3`** (`747.9`) | **`183,832`** | **`15.88`** | **`1.26d`** | `42.0 GB` |
| `v5_2b_8.4b_jepa_mod_gdn` | `2.00B/A173M` | `9.99` | **`836.2`** (`884.2`) | **`215,525`** | **`18.62`** | **`1.07d`** | `37.8 GB` |
| `v5_2b_12b_jepa_mod_bs48` | `2.00B/A173M` | **`12.59`** | **`947.1`** (`1,013.5`) | **`244,100`** | **`21.09`** | **`0.95d` (22.8h)** | `47.8 GB` |
| **`v5_8b_12b_jepa_mod_bs16`** | **`7.54B/A515M`** | **`12.23`** | **`419.4`** (`477.5`) | **`108,103`** | **`9.34`** | **`2.14d`** | `50.0 GB` |
| *(参考: 超高圧縮天井)* `B/chk=27.1 / 45.6` | `2.00B/A173M` | `27.1 / 45.6` | `1,259 / 1,419` | `325K / 366K` | `28.1 / 31.6` | `0.63–0.71d` | `22.5–26.1 GB` |

### 計測からの重要発見
1. **GDN保持型 MoD (`ffn_topk`, `gdn` 15層) の実効果**: 同 `B/chk (~9.9)`・同 `bs=32` 比較で **`713.3 → 836.2 KB/s`（`+17.2%` 加速・VRAM `-4.2 GB`）**。
2. **2B モデルの最適点 (`12 B/chk` + JEPA + GDN-MoD, `bs=48`)**: **`947.1 KB/s`（純 `Fwd+Bwd` `1.01 MB/s`）・`21.09B BPE-tok/日` → 20B Chinchilla を `22.8時間`（1日切り！）、100B 過学習も `4.7日`**、VRAM はまだ半分余り（`47.8 / 95 GB`）。
3. **7.5B-A0.52B MoE も余裕の超高速**: **`419.4 KB/s`（`9.34B BPE-tok/日`・20B `2.14日`・VRAM `50.0 GB`）** — GB10 の 2B より **4.0倍速い**。
4. **FP8 修正済**: `torchao` FP8 backward の `M % 16 == 0` 制約に引っかかった可変長 `total_m` 投影（`up_proj / down_proj / jepa_pred`）を除外済なので、次回 PRO 6000 で FP8 もそのまま動作する。
