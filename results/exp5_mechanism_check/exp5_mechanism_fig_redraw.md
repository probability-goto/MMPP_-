# 実験5「改善の仕組み」の図の再描画 (ρB = 0.8, 1.12)

図: figures/compare_map_mechanism_rho08_112.{pdf,png}. 作成: `python scripts/compare_map_mechanism.py --plot-only --rho-b 0.8 1.12` (mechanism.csv を読むだけで再計算なし).
数値はすべて results/compare_map/mechanism.csv から直接取り, 有効数字 4 桁で表示.

## 1. スクリプトの変更 (scripts/compare_map_mechanism.py)

```diff
diff --git a/scripts/compare_map_mechanism.py b/scripts/compare_map_mechanism.py
index 99d0c0e..b3d375a 100644
--- a/scripts/compare_map_mechanism.py
+++ b/scripts/compare_map_mechanism.py
@@ -27,11 +27,13 @@ results/compare_map/ の CSV と summary.csv を読み, マスごとに次を計
 使用例:
     python scripts/compare_map_mechanism.py
     python scripts/compare_map_mechanism.py --plot-only    # 計算せず, CSV から図だけ描き直す
+    python scripts/compare_map_mechanism.py --plot-only --rho-b 0.8 1.12
+        # 描く rho_B を絞る (図は figures/compare_map_mechanism_rho08_112.{pdf,png})
 """
 import argparse
 import csv
 import os
-from typing import Dict, List
+from typing import Dict, List, Optional, Sequence
 
 import numpy as np
 
@@ -140,7 +142,9 @@ def analyze() -> List[dict]:
     return out
 
 
-def plot(rows: List[dict], fig_dir: str = cm.FIG_DIR) -> List[str]:
+def plot(rows: List[dict], fig_dir: str = cm.FIG_DIR, rho_bs: Optional[Sequence[float]] = None,
+         stem: str = FIG_STEM) -> List[str]:
+    """rho_bs を省くと cm.RHO_B_LEVELS のすべてを描く."""
     import matplotlib
     matplotlib.use("Agg")
     import matplotlib.pyplot as plt
@@ -148,7 +152,7 @@ def plot(rows: List[dict], fig_dir: str = cm.FIG_DIR) -> List[str]:
 
     color = {0.6: "tab:green", 0.8: "tab:blue", 1.12: "tab:red"}
     fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
-    for rho_B in cm.RHO_B_LEVELS:
+    for rho_B in (cm.RHO_B_LEVELS if rho_bs is None else rho_bs):
         rr = sorted([r for r in rows if r["rho_B"] == rho_B], key=lambda r: r["r1"])
         xs = [r["r1"] for r in rr]
         c = color[rho_B]
@@ -173,9 +177,10 @@ def plot(rows: List[dict], fig_dir: str = cm.FIG_DIR) -> List[str]:
     for ax in axes:
         ax.axhline(0, color="0.5", linewidth=0.8)
     handles, labs = axes[0].get_legend_handles_labels()
-    fig.legend(handles, labs, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=13)
+    fig.legend(handles, labs, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
+               fontsize=13)
     fig.tight_layout(rect=(0, 0, 1, 0.88))
-    paths = save_figure(fig, fig_dir, FIG_STEM)
+    paths = save_figure(fig, fig_dir, stem)
     plt.close(fig)
     return paths
 
@@ -211,14 +216,22 @@ def main() -> None:
     parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
     parser.add_argument("--plot-only", action="store_true",
                         help="計算せず, mechanism.csv から図だけ描く")
+    parser.add_argument("--rho-b", type=float, nargs="+", choices=cm.RHO_B_LEVELS,
+                        help="図に描く rho_B (省くとすべて). 図の名前は既定で "
+                             "compare_map_mechanism_rho<rho_B の小数点を除いたもの> になる")
+    parser.add_argument("--fig-stem", help="図のファイル名 (拡張子なし)")
     args = parser.parse_args()
+    rho_bs = None if args.rho_b is None else sorted(args.rho_b)
+    stem = args.fig_stem or (FIG_STEM if rho_bs is None else
+                             FIG_STEM + "_rho" + "_".join(f"{x:g}".replace(".", "")
+                                                           for x in rho_bs))
     if args.plot_only:
         rows = [{k: float(v) for k, v in r.items()} for r in read_rows(OUT_CSV)]
-        plot(rows)
+        plot(rows, rho_bs=rho_bs, stem=stem)
         return
     rows = analyze()
     d.write_rows(OUT_CSV, rows, FIELDS)
-    figs = plot(rows)
+    figs = plot(rows, rho_bs=rho_bs, stem=stem)
     print(report(rows, figs))
```

既定 (--rho-b なし) の出力が変わらないことの確認: 変更前 (HEAD) と変更後のコードで同じ CSV から既定の図を描き, PNG の画素の差の最大が 0. 既存の figures/compare_map_mechanism.png との差も 0. mechanism.csv と既存の図の SHA-256 は実行の前後で同じ. tests/test_compare_map_mechanism.py は 4 件とも通過. このスクリプトを import する他のスクリプト (check_irreducibility.py, exp5_mechanism_check.py) は plot を使わない.

## 2. 表

| ρB | r₁ | n_target | γ | β | 閑散期の率 γβ | ベースモデルの β* | actual 改善率(%) | 近似の改善率(%) | 右図の E[W] の変化率(%) | 右図の Cost の変化率(%) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.8 | 0.1 | 15 | 1 | 5e-05 | 5e-05 | 5e-05 | 7.688e-06 | nan | -8.965e-06 | 1.277e-06 |
| 0.8 | 0.5623 | 0 | 1 | 3.247e-05 | 3.247e-05 | 3.247e-05 | 0 | 0 | 0 | 0 |
| 0.8 | 3.162 | 15 | 30 | 1.581e-06 | 4.743e-05 | 5e-05 | 0.03071 | nan | -0.437 | 0.408 |
| 0.8 | 5.623 | 20 | 30 | 3.749e-06 | 0.0001125 | 8.891e-05 | 0.2675 | 0.429 | -1.654 | 1.41 |
| 0.8 | 10 | 20 | 100 | 8.891e-06 | 0.0008891 | 0.00077 | 2.35 | 2.769 | -4.087 | 1.811 |
| 0.8 | 17.78 | 20 | 1 | 0.0009787 | 0.0009787 | 0.00077 | 2.675 | 2.638 | -3.872 | 1.244 |
| 0.8 | 31.62 | 20 | 1 | 0.0008891 | 0.0008891 | 0.0006668 | 2.524 | 2.218 | -3.519 | 1.031 |
| 0.8 | 56.23 | 20 | 100 | 6.668e-06 | 0.0006668 | 0.0005 | 2.048 | 1.656 | -2.886 | 0.8625 |
| 0.8 | 100 | 20 | 3 | 0.0002812 | 0.0008435 | 0.000433 | 1.905 | 1.104 | -2.129 | 0.2286 |
| 1.12 | 0.1 | 20 | 1 | 5e-06 | 5e-06 | 5e-06 | 0.00741 | 0.0002007 | -0.01444 | 0.007029 |
| 1.12 | 0.5623 | 20 | 1 | 8.891e-07 | 8.891e-07 | 8.891e-07 | 0.0003548 | 3.569e-05 | -0.000764 | 0.0004092 |
| 1.12 | 3.162 | 0 | 1 | 0.001826 | 0.001826 | 0.001826 | 0 | 0 | 0 | 0 |
| 1.12 | 5.623 | 20 | 30 | 6.668e-05 | 0.002 | 0.002108 | 0.04687 | 0.2088 | -0.2466 | 0.2002 |
| 1.12 | 10 | 20 | 1 | 0.00174 | 0.00174 | 0.001826 | 0.03926 | 0.1701 | -0.1741 | 0.135 |
| 1.12 | 17.78 | 20 | 1 | 0.001581 | 0.001581 | 0.001581 | 0.05227 | 0.06233 | -0.06147 | 0.009202 |
| 1.12 | 31.62 | 20 | 1 | 0.001436 | 0.001436 | 0.001369 | 0.04149 | -0.01928 | 0.008262 | -0.04975 |
| 1.12 | 56.23 | 20 | 10 | 0.0001186 | 0.001186 | 0.001027 | 0.0342 | -0.1148 | 0.1058 | -0.1399 |
| 1.12 | 100 | 20 | 1000 | 8.891e-07 | 0.0008891 | 0.0008891 | 0.03414 | 0.03531 | -0.03586 | 0.00172 |

## 3. 破線 (近似) が描かれる点と描かれない点

| ρB | 描かれる r₁ | 描かれない r₁ (nan) | 孤立して描かれる点 |
|---|---|---|---|
| 0.8 | 0.5623, 5.623, 10, 17.78, 31.62, 56.23, 100 | 0.1, 3.162 | r₁ = 0.5623 (近似 0%, n_target = 0) |
| 1.12 | 0.1, 0.5623, 3.162, 5.623, 10, 17.78, 31.62, 56.23, 100 | なし | なし |

nan になるのは最良点の n_target が 0 < n_target < c (ここでは 15) のマス. 孤立した点は線で結ばれず, マーカー (□) だけが描かれる.

## 4. ρB = 1.12

- actual 改善率の絶対値の最大: 0.05227% (r₁ = 17.78)
- E[W] の変化率: 最小 -0.2466% (r₁ = 5.623), 最大 0.1058% (r₁ = 56.23)
- Cost の変化率: 最小 -0.1399% (r₁ = 56.23), 最大 0.2002% (r₁ = 5.623)
- 近似の破線: 全 9 点で描かれる (nan なし. 最良点の n_target は 0 か 20)

## 5. 右図の縦軸

- 実線: (提案モデルの最良点の E[W] − ベースモデルの ERP 最小点の E[W]) / ベースモデルの ERP 最小点の E[W] × 100 [%]. 列 dEW = pred_E_W / base_E_W − 1.
- 破線: 同じく Cost. 列 dCost = pred_Cost / base_Cost − 1.
- 計算は scripts/compare_map_mechanism.py の `row["dEW"] = row["pred_E_W"] / row["base_E_W"] - 1` と `row["dCost"] = row["pred_Cost"] / row["base_Cost"] - 1`. 描画で 100 倍する.

## 6. PNG の確認

- 破線の途切れ: ρB = 0.8 は r₁ = 0.1 と 3.162 が nan で, 破線は r₁ = 5.623〜100 の区間だけ線になる. ρB = 1.12 は途切れなし.
- 孤立した点: 上の表のとおり. 値が 0 で, 同じ位置の actual の点 (●) と ρB = 1.12 の点に重なるので, 図ではほとんど見えない.
- 凡例と線の重なり: 左図の凡例 (左上) と右図の凡例 (左上) は線や点にかからない. 図の上の凡例は ρB = 0.8, 1.12 の 2 つ.
- 見切れ: 縦軸は自動. 線や点の見切れなし.
