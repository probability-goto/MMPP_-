# MMPP/M/c/SET-BATCH/delayoff 待ち行列モデル

MMPP (Markov Modulated Poisson Process) 到着を持ち、c 個のサーバー、
バッチサイズ b でのバッチサービス、セットアップ遅延、Delayoff タイムアウトを含む
待ち行列モデルの数値解析ライブラリと、その数値実験。

## モデル概要

### ベースモデル (`mmpp`)

- **状態**: (i, j, F)
  - i: アクティブサーバー数 (Busy または Delayoff/Idle)
  - j: 系内ジョブ数 (0 ≤ j ≤ K)
  - F: MMPP 環境フェーズ (0 ≤ F < D_M)
- **バッチサービス**: b 個揃うと処理開始 (フルバッチ方式), 完了率 μ
- **セットアップ**: 完了率 α, 需要 (floor(j/b)) に合わせて起動
- **Delayoff タイムアウト**: 率 β, アイドルサーバーの自動オフ
- **バッファ容量**: K (満杯時は到着ブロック)

### Predictive モデル (`mmpp_predictive`)

ベースモデルに MMPP の位相の情報を使う 2 つの規則を足したもの。状態は (i, s, j, F)
(s: セットアップ中のサーバー数)。n_target=0, γ=1 でベースモデルと一致する。

- **P1 (事前セットアップ)**: 位相が通常 (F=0) からバースト (F=1) に変わったとき,
  i+s が `n_target` になるまでセットアップを始める
- **P2 (Delayoff の加速)**: 通常期 (F=0) の Delayoff 率を β → γ·β にする (`gamma` ≥ 1)
- **保護** (`protect_presetup`, `protect_delayoff`): バースト中 (F=1) に i+s ≤ n_target なら,
  バッチ完了によるセットアップの取り消し (`protect_presetup`) と Delayoff (`protect_delayoff`) を
  起こさない. 両方 True で, P1 の発動後のバースト中は i+s ≥ n_target が保たれる
- **NoCancel** (`never_cancel_setup`): 位相を使わない対照. バッチ完了でのセットアップの取り消しを,
  位相によらず一切行わない

## ディレクトリ構成

```
MMPP_-/
├── mmpp/                  # ベースモデルの解析 (生成行列, GTH/splu ソルバー, 性能指標)
├── mmpp_predictive/       # Predictive モデルの解析
├── mmpp_sim/              # ベースモデルの DES (離散事象シミュレーション)
├── mmpp_predictive_sim/   # Predictive モデルの DES
├── mmpp_experiments/      # 数値実験のスクリプトで共通に使う部品
├── scripts/               # 数値実験のスクリプト
├── tests/                 # pytest
├── examples/              # 使用例 (basic_example.py)
├── results/               # 実験の CSV とレポート. どのスクリプトの結果かは results/README.md
├── figures/               # 論文で使う図 (GTH 法 + 安定版の P_block)
├── paper/                 # 論文の .tex と校正のメモ, 空白の整理 (clean_tex.py)
├── docs/                  # モデルと解法の説明 (model_and_methods.tex)
└── archive/               # 古い版の CSV
```

### 解析と DES は独立に実装している

DES (`mmpp_sim`, `mmpp_predictive_sim`) は解析 (`mmpp`, `mmpp_predictive`) の正しさを検証するための
**独立な実装**で, 生成行列や状態空間の関数を import しない (サーバー数の関数なども別に書いている)。
また, Predictive (n_target=0, γ=1) がベースモデルと一致することを, 解析と DES の両方でテストしている
(`tests/test_predictive_baseline_consistency.py`, `tests/test_predictive_sim_baseline_consistency.py`)。
そのため, **解析と DES の間**で同じ計算 (サーバー数の関数など) が重複しているのは意図したもので, 共通化しない。

一方, 同じ側どうしは共通化している:

- DES: Predictive 版は, ベース版の `SimStats`, サーバー数の関数, `EventType`, `run_replications`
  (シミュレータのクラスを渡す) を使い, `SimMetrics` はベース版を継承して E[S] と電力の係数だけを上書きする。
  シミュレータ本体 (イベントの規則) は別々に書いている (両者の一致をテストで確かめるため)
- 解析: Predictive 版は, 生成行列の成分を積む `mmpp.generator.TransitionBuilder`,
  サーバー数の関数, ベースモデルのソルバー (`mmpp.solver`) を使う。遷移の規則は別々に書いている

### `mmpp_experiments/` (スクリプトの共通部品)

| モジュール | 中身 |
|---|---|
| `params` | 共通のシステム規模 `SYSTEM` (c=20, K=200, b=5, μ=1), 対称 2 位相 MMPP の構築 `build_mmpp` |
| `design` | 実験 1〜4 の共通の設計 (α=0.005, δ=0.6, r1 の水準, 損益分岐の β = 0.6α, ρ_B の代表値) と 1 点の計算 `solve_row` |
| `evaluate` | 1 点を GTH で解く (`solve_base`, `solve_predictive`), 指標を CSV の列名にそろえる |
| `checks` | 1 点の検査 (保存則, 流量バランス, min π ≥ 0, P_block > 0), DES のウォームアップの診断 |
| `csvio` | CSV の読み書き (1 点ごとに追記して中断から再開する), 進捗ログ |
| `map_point` | 比較の地図 (実験 5) と実験 6 で共通の 1 点の計算, CSV の列, β の格子 |
| `validation` | 実験 0 と 0-P で共通の設定, 解析と DES の照合の表示と図 |
| `irreducibility` | 生成行列の既約性の確認 |
| `plotting` | 図の軸の書き方と, 4 指標の図 |

## インストール

```bash
pip install -e ".[dev,sim]"
```

新しいパッケージを足したときは `pip install -e .` をやり直す。

## 使い方

```python
from mmpp import ModelParameters, Metrics, build_generator, solve_stationary
from mmpp_experiments.params import SYSTEM, build_mmpp

# rho=0.5, 中バースト (delta=0.6, sigma=0.1) の対称 2 位相 MMPP
C0, C1 = build_mmpp(0.5, 0.6, 0.1, SYSTEM["c"], SYSTEM["b"], SYSTEM["mu"])
params = ModelParameters(C0=C0, C1=C1, alpha=0.005, beta=0.005, **SYSTEM)

Q = build_generator(params)   # 生成行列
pi = solve_stationary(Q)      # 定常分布 (既定: GTH 法)
print(Metrics(params, pi).all_metrics())
```

`examples/basic_example.py` も参照。

長い実験を Codespaces で動かし続けるときは, タイムアウトを防ぐために別の端末で次を実行しておく:

```bash
while true; do echo "[$(date)] Codespacesのタイムアウトを防止中..."; sleep 60; done
```

## テスト

```bash
pytest
```

コードを変えたあとは, 計算結果がコミット済みの `results/`, `figures/` と一致するかも確かめる:

```bash
python scripts/check_reproduction.py
```

実験 1〜4 はコマンドを実行し直して CSV と図をバイト単位で, 実験 5 は CSV から抜き取った行を
計算し直して, 実験 5・6 のレポートと図は作り直して git の差分で照合する (PDF は作成日時を除く)。

## 数値実験

### バーストパラメータ δ, σ の定義

到着過程は対称 2 位相 MMPP (`mmpp_experiments/params.py` の `build_mmpp`):

- 平均到着率: λ̄ = ρ · c · b · μ
- 位相 0 (通常) の到着率: λ₀ = λ̄ (1 − δ)
- 位相 1 (バースト) の到着率: λ₁ = λ̄ (1 + δ)
- 位相遷移率: 0→1, 1→0 ともに σ (各位相の平均滞在時間 1/σ)

δ ∈ [0, 1) はバーストの**振幅** (δ=0 でポアソン到着), σ はバーストの**時定数**
(小さいほど 1 回のバーストが長く続く) を表す。定常位相確率は (1/2, 1/2) なので
δ, σ を変えても平均到着率 λ̄ は変わらない。条件は, バースト中の負荷 ρ_B = ρ(1+δ) と,
位相の長さとセットアップ時間の比 r1 = α/σ で決める。

実験 1〜4 (`mmpp_experiments/design.py`, 設計の根拠は `paper/review_spec.md`) は α=0.005, δ=0.6 を中心に,
r1 ∈ {0.1 (短), 1, 17.8 (長)} と ρ_B ∈ {0.8, 1.12} で条件を決める。Delayoff 率は損益分岐の固定値
β_BE = (C_i/C_s)·α = 0.6α (Idle の電力がセットアップのエネルギーと等しくなる平均待ち時間の逆数)。

### スクリプト

固定の設定はどれも c=20, K=200, b=5, μ=1 (実験 4 は K を走査)。出力先は既定のもの。

| スクリプト | 内容 | 出力 |
|---|---|---|
| `experiment_0_validation.py` / `experiment_0P_validation.py` | 実験 0: 解析と DES の照合 (ベース / Predictive. 論文は 0P に `--protect` を付けた保護ありのモデル) | `figures/experiment_0*_validation*.*` |
| `experiment_1_traffic.py` | 実験 1: ρ の走査 (ポアソンと r1 ∈ {0.1, 1, 17.8}) | `results/experiment_1.csv`, `figures/experiment_1_traffic.*` |
| `experiment_2_delayoff.py` | 実験 2: β の走査 (ρ_B ∈ {0.8, 1.12} × 短・長フェーズ × α ∈ {0.005, 0.1, 1}) と, フェーズ別のポアソン近似 | `results/experiment_2{,_phasewise}.csv`, `figures/experiment_2_*` |
| `experiment_2_phasewise_all.py` | 実験 2: 各フェーズの系で ERP を最小にする β を実際の系に使ったときの表 | `results/exp2_phasewise_all.*` |
| `experiment_3_burstiness.py` | 実験 3: δ または r1 の走査 (`--sweep delta/r1`) | `results/experiment_3_{delta,r1}.csv`, `figures/experiment_3_*` |
| `experiment_4_K_sensitivity.py` | 実験 4: K ∈ {100, 200, 500, 1000} の感度 (短・長フェーズ) と, 棄却の原因別の内訳 | `results/experiment_4_{short,long,split}.csv`, `figures/experiment_4_*` |
| `compare_map.py` | 実験 5 (比較の地図): α=0.005 で Base と Predictive を比べる (規則ごとの分解を含む) | `results/compare_map/`, `figures/compare_map_improvement.*` |
| `compare_map_mechanism.py` | 実験 5: 改善の仕組み (最良点どうしの比較, Base の準静的な近似との差). 論文の図は `--plot-only --rho-b 0.8 1.12` | `results/compare_map/mechanism.*`, `figures/compare_map_mechanism*` |
| `exp5_mechanism_check.py` | 実験 5: 改善の仕組みの検証とフェーズごとの値 | `results/exp5_mechanism_check/` |
| `robustness_misspec.py` | 実験 6: 実際の ρ_B, r1 が想定とずれたときの計算 (`--stage 1`, `--stage 2`) | `results/robustness_misspec*`, `figures/robustness_misspec_T*` |
| `robustness_misspec_improve.py` | 実験 6: 論文の図 (改善率と P_block) を CSV から描く | `figures/robustness_misspec_improve_T*` |
| `compare_map_fixedP.py` | 補足 (論文にない): 実験 5 の比較を固定のブロッキング確率の上限でやり直す | `results/compare_map_fixedP/`, `figures/compare_map_improvement_fixedP_*` |
| `check_irreducibility.py` | 生成行列の既約性の確認 | `results/irreducibility_check.csv` |
| `benchmark_gth_vs_splu.py`, `validate_gth_mpmath*.py` | GTH 法の計算時間と精度 (mpmath 50 桁との照合) | `results/gth_validation/` |
| `replot_from_csv.py` | 実験 1〜4 の図を CSV から描き直す (計算はしない) | `figures/` |
| `check_reproduction.py`, `check_results_integrity.py` | コミット済みの結果との照合, CSV の健全性の検査 | — |

長い実験は 1 点ごとに CSV に追記し, 再実行すると計算済みの点を飛ばして再開する
(進捗は各出力先の `progress.log`)。

論文で扱わない実験 (旧比較, 実験 5・6 の前の版, 保護の有無の比較など) は CSV だけを残し,
スクリプトと図は削除した。git のタグ `before-cleanup` にある。一覧と取り出し方は `results/README.md` を参照。

## 論文の空白の整理 (`paper/clean_tex.py`)

論文の .tex から, 日本語と英数字・インライン数式の間の不要な半角スペースを削除する
(`サーバー台数 $c=20$ で` → `サーバー台数$c=20$で`, `Fig. 1 に示す` → `Fig. 1に示す`)。
英単語どうしの空白, 数式の内部, コメント, コマンドとその引数, 全角スペース, 改行とインデント,
表紙 (`titlepage`) と参考文献 (`thebibliography`) は変更しない。`\input`・`\include` で読み込む .tex もたどる。

```bash
cd paper
python clean_tex.py --dry-run                  # 削除する空白を表示するだけ (何も書き換えない)
python clean_tex.py --dry-run --show-skipped   # 表紙の中などで残した候補も表示する
python clean_tex.py --dry-run --diff-out changes.diff   # 差分をファイルに書き出す
python clean_tex.py                            # 確認 (y/N) のあと, バックアップを取って書き換える
python clean_tex.py --list-backups             # バックアップの一覧
python clean_tex.py --restore                  # 最新のバックアップから戻す (--restore <日時> で指定)
```

ルートの .tex は, フォルダの中で `\documentclass` を含む .tex を探して決める (複数あるときは
`python clean_tex.py "main2 (13).tex"` のように指定する)。書き換える前に, 処理前と処理後を一時フォルダで
コンパイルし (エンジンは `\documentclass` から判定し, `--engine` でも指定できる), エラーが増えるときは書き換えない。
書き換えた後にもう一度コンパイルし, エラーが増えていればバックアップから自動で戻す。
バックアップと差分 (`changes.diff`) は `paper/.clean_tex_backup/<日時>/` に置く。
2 回目以降の実行では変更は出ない。

この環境には `algorithm.sty`, `algpseudocode.sty` と論文の図の一部が無い。そのため, コンパイルの検査ではこれらの
パッケージを空のスタブで代用し, 図が見つからないエラーは処理前と同じ件数かどうかで判定する。図をそろえた環境でのコンパイルは別に確かめる。

## 数値解法の方針

**GTH 法** (Grassmann-Taksar-Heyman; O'Cinneide 1993, 1996) を既定のソルバーとして採用。

```python
pi = solve_stationary(Q)                  # 既定: GTH 法
pi = solve_stationary(Q, solver="splu")   # 従来の疎行列 LU 分解
```

- **GTH 法** (`solver="gth"`, 既定): 生成行列の非対角成分 (非負) のみを使い
  引き算を一切行わない消去法。各成分が**相対精度**で求まるため、
  P_block が 1e-15 を下回る領域でも精度が破綻しない
  (mpmath 50 桁の真値に対し相対誤差 ~1e-15 を維持)。
  帯格納 + numba により標準設定 (c=20, K=200, b=5) のベースモデルで約 0.03 秒/点。
- **疎行列 LU 分解** (`solver="splu"`, scipy.sparse.linalg.spsolve): 従来手法。
  x_N = 1 固定で階数落ちを解消し、M 行列理論により非負性・一意性が保証される。
  ただし絶対誤差が ~1e-17 で頭打ちになるため、P_block が極小の領域では
  相対誤差が破綻する (負の確率も出うる)。
- 反復法 (GMRES 等) は本モデルの剛性 (κ ~ 10^3) と動的レンジ
  (κ_π ~ 10^10 - 10^20) では不適

検証の詳細は `results/gth_validation/VALIDATION_REPORT.md` を参照。
