# results/

数値実験の CSV とレポート. 定常分布はすべて GTH 法, ブロッキング確率は引き算を含まない安定版の式
(列 `P_block_arrival_stable`) で計算している. CSV はすべて残し, 論文で扱わない実験のスクリプト, 図,
レポートは 2026-12-17 の整理で削除した. 削除したものは git のタグ `before-cleanup` にある.

```bash
git show before-cleanup:scripts/experiment_7_frontier.py    # 1 ファイルを見る
git worktree add ../before-cleanup before-cleanup           # 整理前の一式を別のフォルダに展開する
```

## 論文で使う結果 (スクリプトは `scripts/` にある)

| ファイル | 論文の実験 | 作るスクリプト |
|---|---|---|
| `experiment_0/*.log` | 実験 0 | `experiment_0_validation.py`, `experiment_0P_validation.py --protect` |
| `experiment_1.csv` | 実験 1 | `experiment_1_traffic.py` |
| `experiment_2.csv`, `experiment_2_phasewise.csv` | 実験 2 | `experiment_2_delayoff.py` |
| `exp2_phasewise_all.{csv,md}` | 実験 2 (各フェーズの系の β を使ったときの悪化の表) | `experiment_2_phasewise_all.py` |
| `experiment_3_{delta,r1}.csv` | 実験 3 | `experiment_3_burstiness.py` |
| `experiment_4_{short,long,split}.csv` | 実験 4 | `experiment_4_K_sensitivity.py` |
| `compare_map/` | 実験 5 | `compare_map.py`, `compare_map_mechanism.py` |
| `exp5_mechanism_check/` | 実験 5 (改善の仕組みの検証, フェーズごとの値) | `exp5_mechanism_check.py` |
| `robustness_misspec.csv`, `robustness_misspec/` | 実験 6 | `robustness_misspec.py`, `robustness_misspec_improve.py` |
| `irreducibility_check.csv` | 生成行列の既約性の確認 | `check_irreducibility.py` |
| `gth_validation/` | GTH 法の精度と計算時間の検証 | `validate_gth_mpmath*.py`, `benchmark_gth_vs_splu.py` |

## 論文にないが, 補足として残している結果

| ファイル | 内容 | 作るスクリプト |
|---|---|---|
| `compare_map_fixedP/` | 実験 5 の比較を, 全マス共通のブロッキング確率の上限 (10⁻², 10⁻³) でやり直したもの | `compare_map_fixedP.py` |
| `experiment_8/` | α ∈ {0.005, 0.02, 0.1, 1, 10} での比較の地図 (実験 5 の前の版). `report.md` に集計がある | タグの `experiment_8_map.py` |
| `robustness/` | 実験 5 の最良点からパラメータをずらしたときの感度 (A, BG) と, ベースモデルの β* に規則を足したときの比較 (B). `report.md` に集計がある | タグの `robustness.py` |

`compare_map.py` は `experiment_8/experiment_8_B_alpha0.005.csv` の点を再利用し,
`check_irreducibility.py` は `robustness/robustness_{A,B,BG}.csv` の設定も確認の対象にしている.

## CSV だけを残した結果 (スクリプトはタグ `before-cleanup` にある)

| ファイル | 内容 | 作ったスクリプト |
|---|---|---|
| `experiment_{1P,2P,3P,4P}_*.csv` | 旧比較 (保護なしの提案モデル). `nt10` は n_target=10, `g5.0` は γ=5, `gmap` は α ∈ {0.1, 1, 10} に γ ∈ {1, 100, 1000} を対応させた設定 | `experiment_{1P_traffic,2P_delayoff,3P_burstiness,4P_K_sensitivity}.py` |
| `experiment_5_*.csv` | 旧比較: n_target の走査 | `experiment_5_n_target.py` |
| `experiment_6_*_nt10.csv`, `experiment_6_extended/` | 旧比較: γ の走査 (extended は γ ∈ {20, 50, 100, 500, 1000}) | `experiment_6_gamma.py` |
| `experiment_1_a0.1.csv`, `experiment_4_*_a0.1.csv`, `experiment_1_4_alpha_comparison/` | 旧設計のベースモデル, α=0.1 | コミット `9abff86` の `experiment_1_traffic.py`, `experiment_4_K_sensitivity.py` |
| `experiment_7/` | 5 条件で各方策の β を ERP について最小化した比較 (実験 5 の前の版) | `experiment_7_frontier.py` |
| `experiment_8/mechanism_points.csv` | 実験 7・8 の仕組みの集計 | `analyze_mechanism.py` |
| `experiment_9/` | パラメータの感度 (`robustness/` の前の版) | `experiment_9_sensitivity.py` |
| `p1_protect/` | 保護の有無の比較. `tests/test_never_cancel_setup.py` と `tests/test_protect_delayoff.py` の基準データ | `experiment_p1_protect.py` |
| `protect_des/` | 保護ありの提案モデルと NoCancel の DES 照合 | `validate_protect_des.py` |

旧比較のファイル名の weak, medium, strong は (δ, σ) = (0.3, 1), (0.6, 0.1), (0.9, 0.01).
旧比較の番号 (実験 5, 6) は論文の実験 5, 6 とは別のものである.
