#!/usr/bin/env python
"""実験 6: 条件のずれに対する頑健性の図を, 上段を改善率にして描き直す (描画専用).

results/robustness_misspec.csv を読むだけで再計算はしない. 既存のスクリプト・CSV・図は変更しない.

改善率 [%] = 100 * (ERP_base - ERP_proposed) / ERP_base
(同じラベル, 同じずれの軸, 同じ factor の base と proposed の行の組. 正なら提案モデルが良い.)

出力:
    figures/robustness_misspec_improve_{T1,T2,T3}.{pdf,png}
    results/robustness_misspec/robustness_misspec_improve.md
"""
import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

try:
    import robustness_misspec as rm
except ImportError:
    import scripts.robustness_misspec as rm

FIG_STEM = "robustness_misspec_improve_{label}"
OUT_MD = os.path.join(rm.OUT_DIR, "robustness_misspec_improve.md")

TABLE_X = [rm.X_GRID[i] for i in rm.TABLE_X_IDX]           # 0.1, 0.316, 1, 3.16, 10
TABLE_Y = [0.75, 0.9, 0.95, 1.0, 1.1, 1.25, 1.4]
AXES = ("r1", "rhoB")


def load_settings() -> dict:
    return json.load(open(rm.VERIFIED_JSON))


def improvement_table(rows: List[dict]) -> Dict[Tuple[str, str], List[Tuple[float, float]]]:
    """(label, axis) -> [(factor, 改善率 [%]), ...] (factor の昇順). CSV の ERP から直接計算する."""
    pairs: Dict[Tuple[str, str, float], Dict[str, float]] = {}
    for r in rows:
        key = (r["label"], r["axis"], r["factor"])
        d = pairs.setdefault(key, {})
        if r["model"] in d:
            raise RuntimeError(f"同じ組の行が重複: {key} {r['model']}")
        d[r["model"]] = r["ERP"]
    out: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    for (label, axis, f), d in pairs.items():
        if set(d) != {"base", "proposed"}:
            raise RuntimeError(f"base と proposed の組がそろわない: {(label, axis, f)} {set(d)}")
        b, p = d["base"], d["proposed"]
        if not (math.isfinite(b) and math.isfinite(p)):
            raise RuntimeError(f"ERP が有限でない: {(label, axis, f)}")
        out.setdefault((label, axis), []).append((f, 100.0 * (b - p) / b))
    for k in out:
        out[k].sort()
    return out


def lookup(series: List[Tuple[float, float]], f: float) -> float:
    hit = [v for x, v in series if abs(x - f) <= 1e-12 * max(1.0, abs(f))]
    if len(hit) != 1:
        raise RuntimeError(f"factor = {f} の点が {len(hit)} 個")
    return hit[0]


# ============================================================
# 図
# ============================================================

def plot(rows: List[dict], settings: dict, imp, overwrite: bool) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mmpp_experiments.plotting import save_figure, set_log_xaxis

    out = []
    for label, s in settings.items():
        stem = FIG_STEM.format(label=label)
        paths = [os.path.join(rm.FIG_DIR, f"{stem}.{e}") for e in ("pdf", "png")]
        exist = [p for p in paths if os.path.exists(p)]
        if exist and not overwrite:
            raise FileExistsError(f"既存のファイルは上書きしない (--overwrite で上書き): {exist}")
        style = {"base": dict(color=rm.MODEL_COLOR["base"], linestyle="-", marker="o",
                              markersize=4, label="Base"),
                 "proposed": dict(color=rm.MODEL_COLOR["proposed"], linestyle="--", marker="s",
                                  markersize=4, label="Proposed")}
        # 改善率の線は 1 本. 色とマーカーは Proposed と同じにし, 線は実線にする.
        imp_style = dict(color=rm.MODEL_COLOR["proposed"], linestyle="-", marker="s",
                         markersize=4)
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        xlabels = {"r1": r"actual $r_1$ / design $r_1$",
                   "rhoB": r"actual $\rho_B$ / design $\rho_B$"}
        for j, axis in enumerate(AXES):
            # 上行: 改善率
            ax = axes[0, j]
            xs = [x for x, _ in imp[(label, axis)]]
            ys = [v for _, v in imp[(label, axis)]]
            ax.axhline(0.0, color="0.3", linestyle="-", linewidth=0.8, zorder=1)
            ax.plot(xs, ys, zorder=3, **imp_style)
            lo, hi = min(min(ys), 0.0), max(max(ys), 0.0)
            pad = 0.06 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_ylabel("ERP improvement [%]", fontsize=16)
            # 下行: P_block
            ax = axes[1, j]
            for model in ("base", "proposed"):
                xs, ys = rm.series(rows, label, axis, model, "P_block")
                ax.plot(xs, ys, **style[model])
            ax.set_ylabel(r"$P_{\mathrm{block}}$", fontsize=16)
            ax.legend(loc="upper right" if axis == "r1" else "upper left", fontsize=13)
            for i in range(2):
                ax = axes[i, j]
                ax.axvline(1.0, color="0.5", linestyle=":", linewidth=1)
                if axis == "r1":
                    set_log_xaxis(ax)
                ax.set_xlabel(xlabels[axis], fontsize=16)
                ax.tick_params(labelsize=10)
                ax.grid(alpha=0.3)
        title = (rf"$\rho_B = {s['rho_B']:g}$, $r_1 = {s['r1']:.4g}$" + "\n" +
                 rf"Base: $\beta^* = {rm.tex_sci(s['base_beta'])}$,   Proposed: "
                 rf"$(\beta^*, n_{{\mathrm{{target}}}}, \gamma) = ({rm.tex_sci(s['pred_beta'])}, "
                 rf"{s['pred_n_target']}, {s['pred_gamma']:g})$")
        fig.suptitle(title, fontsize=14, y=0.995)
        fig.tight_layout()
        fig.subplots_adjust(top=0.91)
        out += save_figure(fig, rm.FIG_DIR, stem)
        plt.close(fig)
    return out


# ============================================================
# 報告
# ============================================================

def g4(v: float) -> str:
    return rm.g4(v)


def sign_changes(series: List[Tuple[float, float]]) -> List[Tuple[float, float, float]]:
    """符号が変わる隣の 2 点 (x0, x1) と, その間を (x について) 線形補間して 0 になる x."""
    out = []
    for (x0, v0), (x1, v1) in zip(series, series[1:]):
        if v0 == 0.0:
            continue
        if (v0 > 0) != (v1 > 0) or v1 == 0.0:
            xz = x0 + (x1 - x0) * (0.0 - v0) / (v1 - v0)
            out.append((xz, x0, x1))
    return out


def negative_ranges(series: List[Tuple[float, float]]) -> str:
    segs, cur = [], None
    for x, v in series:
        if v < 0:
            cur = [x, x] if cur is None else [cur[0], x]
        elif cur is not None:
            segs.append(cur)
            cur = None
    if cur is not None:
        segs.append(cur)
    if not segs:
        return "なし"
    n = sum(1 for _, v in series if v < 0)
    return ", ".join(f"{g4(a)}" if a == b else f"{g4(a)}〜{g4(b)}" for a, b in segs) + \
        f" (格子点 {n} 点)"


def check_direct(imp) -> Tuple[float, int]:
    """検算 2: csv モジュールで CSV の文字列を読み直し, 改善率を別に計算して突き合わせる."""
    raw = list(csv.DictReader(open(rm.OUT_CSV, newline="")))
    erp = {(r["label"], r["axis"], r["factor"], r["model"]): float(r["ERP"]) for r in raw}
    maxdiff, n = 0.0, 0
    for (label, axis, f_str, model), b in erp.items():
        if model != "base":
            continue
        p = erp[(label, axis, f_str, "proposed")]
        v = 100.0 * (b - p) / b
        maxdiff = max(maxdiff, abs(v - lookup(imp[(label, axis)], float(f_str))))
        n += 1
    return maxdiff, n


def report(imp, settings: dict, figs: List[str]) -> str:
    L = ["# 実験 6: 改善率で描き直した頑健性の図", "",
         "results/robustness_misspec.csv を読んで描き直しただけで, 再計算はしていない. "
         "改善率は 100 × (ERP_base − ERP_proposed) / ERP_base [%] (正なら提案モデルが良い). "
         "数値はすべて CSV から直接計算し, 有効数字 4 桁で表示する.", ""]

    # 検算 1
    L += ["## 検算 1: x = 1, y = 1 の改善率と実験 5 の値", "",
          "| ラベル | x = 1 | y = 1 | 実験 5 の期待値 | 表示の桁で一致 | "
          "段階 1 の ERP から計算した値 |", "|---|---|---|---|---|---|"]
    ok1 = True
    for label, s in settings.items():
        exp = rm.EXPECTED[label]["improvement_pct"]
        vx = lookup(imp[(label, "r1")], 1.0)
        vy = lookup(imp[(label, "rhoB")], 1.0)
        ref = 100.0 * (s["base"]["ERP"] - s["pred"]["ERP"]) / s["base"]["ERP"]
        m = rm.fmt_like(vx, exp) == exp and rm.fmt_like(vy, exp) == exp
        ok1 &= m
        L.append(f"| {label} | {g4(vx)} | {g4(vy)} | {exp} | {'一致' if m else '不一致'} | "
                 f"{g4(ref)} |")
    L += ["", f"- 結果: {'3 ラベルとも x = 1, y = 1 の両方で期待値と一致した' if ok1 else '不一致あり'}. "
          "期待値の桁 (小数 3 桁) で比べた.", ""]

    # 検算 2
    maxdiff, n = check_direct(imp)
    L += ["## 検算 2: 改善率を CSV の ERP から直接計算していること", "",
          "- 図と表の改善率は, CSV の各行の ERP (丸めていない浮動小数点数) を base と proposed "
          "で組にして計算した. 手で丸めた値は使っていない.",
          f"- 確認として, csv モジュールで CSV の文字列を読み直し, 別の経路で改善率を計算して"
          f"突き合わせた. 組の数 {n}, 差の最大 {maxdiff:.1e} (%).",
          "- 各組で base と proposed の行が 1 本ずつそろっていること, ERP が有限であることも"
          "確かめた (そろわなければスクリプトが止まる).", ""]

    # 要約
    L += ["## ラベル・軸ごとの改善率", "",
          "x = 実際の r1 / 設定を決めた r1, y = 実際の ρB / 設定を決めた ρB. "
          "符号が変わる位置は, 符号の異なる隣の 2 点の間を横軸の値について線形補間して "
          "改善率が 0 になる値とし, その 2 点の横軸の値を括弧で添えた.", "",
          "| ラベル | 軸 | 最小 [%] (そのときの値) | 最大 [%] (そのときの値) | 負になる範囲 | "
          "符号が変わる位置 |", "|---|---|---|---|---|---|"]
    for label in settings:
        for axis in AXES:
            sr = imp[(label, axis)]
            xmin, vmin = min(sr, key=lambda t: t[1])
            xmax, vmax = max(sr, key=lambda t: t[1])
            sc = sign_changes(sr)
            sc_s = "なし" if not sc else "; ".join(
                f"{g4(xz)} ({g4(a)} と {g4(b)} の間)" for xz, a, b in sc)
            fl = rm.FACTOR_LABEL[axis]
            L.append(f"| {label} | {fl} | {g4(vmin)} ({fl} = {g4(xmin)}) | "
                     f"{g4(vmax)} ({fl} = {g4(xmax)}) | {negative_ranges(sr)} | {sc_s} |")
    L.append("")

    # 本文用の表
    L += ["## 本文用の表: 改善率 [%]", "",
          "| ずれ | " + " | ".join(settings) + " |",
          "|---|" + "---|" * len(settings)]
    for axis, fs in (("r1", TABLE_X), ("rhoB", TABLE_Y)):
        for f in fs:
            L.append(f"| {rm.FACTOR_LABEL[axis]} = {f:.3g} | " +
                     " | ".join(g4(lookup(imp[(lb, axis)], f)) for lb in settings) + " |")
    L += ["", "x の格子は 0.1〜10 の対数等間隔 21 点なので, 表の 0.316 と 3.16 は "
          "10^(−0.5) と 10^0.5 の点である.", ""]

    # 図
    L += ["## 図", ""] + [f"- `{p}`" for p in figs] + [
        "", "- 上行: 改善率 [%] (1 本, Proposed と同じ色と四角のマーカー, 実線). "
        "改善率 0 に横の細い実線.",
        "- 下行: P_block (Base は青の実線と丸, Proposed は橙の破線と四角). 凡例は下行の各パネル.",
        "- 4 パネルとも横軸 1 に縦の点線. 左列は対数軸, 右列は線形軸.",
        "- 生成: `python scripts/robustness_misspec_improve.py`", ""]
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"書きました: {OUT_MD}")
    return OUT_MD


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true",
                    help="このスクリプトが作る図 (robustness_misspec_improve_*) だけを上書きする")
    a = ap.parse_args()
    if not os.path.exists(rm.VERIFIED_JSON):
        sys.exit(f"{rm.VERIFIED_JSON} がない")
    settings = load_settings()
    rows = rm.read_csv()
    imp = improvement_table(rows)
    figs = plot(rows, settings, imp, a.overwrite)
    report(imp, settings, figs)


if __name__ == "__main__":
    main()
