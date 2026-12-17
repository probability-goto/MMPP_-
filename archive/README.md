# archive/

**論文・スライドには使わない.** 古い版の CSV だけを残している.
現行の結果は `results/`, 現行の図は `figures/` にある.

| ディレクトリ | 中身 |
|---|---|
| `gth_migration_results_subtraction_pblock/` | GTH 法を既定ソルバーにした直後 (2026-09-25) に再計算した旧実験 1〜6, 1P〜4P |
| `old_design_experiments_1_4/results/` | 2026-10-25 に設計し直す前の実験 1〜4 (弱・中・強の 3 バースト水準, β=0.005). コミット `9abff86` のスクリプトで作れる. 見直しの理由は `paper/review_logic_flow.md` |
| `robustness_A_coarse_grid/` | `results/robustness/` のパート A を粗い格子で計算したもの (2026-11-01 まで使っていた). 格子に残る点は今の CSV にも入っている |
| `figures_not_in_thesis/mechanism_base_beta_dense.csv` | ベースモデルの β* を r1 の 1 桁あたり 4 点で計算したもの. コミット `790396c` の `scripts/compare_map_mechanism.py --dense-base` で作れる |

ここにあった図, ログ, レポート, GTH 移行用のスクリプトは 2026-12-17 の整理で削除した.
git のタグ `before-cleanup` にある (取り出し方は `results/README.md`).

## 「引き算版の P_block」について

`gth_migration_results_subtraction_pblock/` の列 `P_block_arrival` は, 到着平均ブロッキング確率を
安定版の式に一本化したコミット `b6afb70` より前の, 引き算版の式

    P_block^arrival = 1 - λ_eff / λ̄

の値である. 1e-13 を下回る領域で桁落ちする (負値や 1e-15 付近での頭打ちが出る) ため,
低 ρ・大 K の領域の値は正しくない. 現行の CSV は引き算を含まない式

    P_block^arrival = (1/λ̄) Σ π(·, K, F) λ_F

の値を列 `P_block_arrival_stable` に持つ.
