#!/usr/bin/env python
"""実験 6 (やり直し): 条件のずれに対する頑健性.

ある条件 (rho_B, r1) に合わせて決めた設定 (ベースモデルの beta*, 提案モデルの最良点
(beta, n_target, gamma)) を固定したまま, 実際の条件だけをずらしたときの ERP と P_block を見る.
評価では P_block <= P_ref の制約をかけず, 値をそのまま示す.

固定する設定 (実験 5 = scripts/compare_map.py の結果から読む):
    T1: rho_B = 0.8, r1 = 10^1.25 (= 17.78)
    T2: rho_B = 0.8, r1 = 10
    T3: rho_B = 0.6, r1 = 10

共通設定は実験 5 と同じ (compare_map.BASELINE, DELTA, ALPHA). rho = rho_B / (1 + delta),
sigma = alpha / r1. 1 点の計算は実験 5 と同じ関数 (experiment_8_map.compute_base /
compute_predictive, 定常分布は GTH, 提案モデルは保護あり, 到達できる状態への縮約も同じ).
P_block は実験 5 の基準と同じ到着平均のブロッキング確率 P_block_arrival_stable を使う.

段階:
    --stage 1: 最良点の確認. results/robustness_misspec/best_point_check.md を書き,
               すべて一致したときだけ verified_settings.json を書く.
    --stage 2: 本計算 (verified_settings.json がなければ止まる). CSV, 図, 報告を書く.
"""
import argparse
import csv
import json
import math
import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import compare_map as cm
    import experiment_8_map as e8
except ImportError:
    import scripts.compare_map as cm
    import scripts.experiment_8_map as e8

from mmpp_experiments.csvio import read_rows

warnings.filterwarnings("ignore", message="Predictive モデルの縮約後の帯幅が大きい")

OUT_DIR = os.path.join("results", "robustness_misspec")
CHECK_MD = os.path.join(OUT_DIR, "best_point_check.md")
VERIFIED_JSON = os.path.join(OUT_DIR, "verified_settings.json")
OUT_CSV = os.path.join("results", "robustness_misspec.csv")
OUT_MD = os.path.join(OUT_DIR, "robustness_misspec.md")
FIG_DIR = "figures"
FIG_STEM = "robustness_misspec_{label}"

SUMMARY_CSV = os.path.join(cm.OUT_DIR, "summary.csv")

# ラベル -> (rho_B, log10 r1). r1 は実験 5 の格子の値 (float) と一致させる.
TARGETS: Dict[str, Tuple[float, float]] = {
    "T1": (0.8, 1.25),
    "T2": (0.8, 1.0),
    "T3": (0.6, 1.0),
}

# 依頼に書かれた期待値 (論文の表 tab:exp5-decomp, tab:exp6-range と exp5_leftfig_check.csv).
# 表示の桁で一致するかを見る. (値の文字列, 書式)
EXPECTED = {
    "T1": dict(base_beta="7.700e-4", pred_beta="9.787e-4", n_target=20, gamma=1,
               improvement_pct="2.675", p_over_pref="0.993"),
    "T2": dict(base_beta="7.700e-4", pred_beta="8.891e-6", n_target=20, gamma=100,
               improvement_pct="2.350", p_over_pref="0.977"),
    "T3": dict(base_beta="7.700e-4", pred_beta="6.668e-4", n_target=15, gamma=1,
               improvement_pct="1.091", p_over_pref="0.870"),
}

RELTOL = 1e-6

# 本計算のずれ
X_GRID = [float(x) for x in np.logspace(-1, 1, 21)]          # r1 の倍率 (x[10] = 1.0)
Y_GRID = [k / 20 for k in range(15, 29)]                    # rho_B の倍率 0.75, ..., 1.40
TABLE_X_IDX = [0, 5, 10, 15, 20]                            # x = 0.1, 0.316, 1, 3.16, 10
TABLE_Y = [0.75, 1.0, 1.25, 1.4]

METRICS = ["ERP", "E_W", "Cost", "P_block", "lambda_eff", "E_B", "E_S", "E_I"]


# ============================================================
# 共通
# ============================================================

def r1_of(log10_r1: float) -> float:
    """実験 5 の格子の r1 (compare_map.R1_ALL の中の値) を返す."""
    cands = [r for r in cm.R1_ALL if abs(math.log10(r) - log10_r1) < 1e-9]
    if len(cands) != 1:
        raise RuntimeError(f"r1 = 10^{log10_r1} が実験 5 の格子にない")
    return cands[0]


def relerr(a: float, b: float) -> float:
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def fmt_like(value: float, expected: str) -> str:
    """期待値の文字列と同じ桁で value を書く."""
    if "e" in expected:
        mant = expected.split("e")[0]
        nd = len(mant.split(".")[1]) if "." in mant else 0
        s = f"{value:.{nd}e}"
        m, ex = s.split("e")
        return f"{m}e{int(ex)}"
    nd = len(expected.split(".")[1]) if "." in expected else 0
    return f"{value:.{nd}f}"


def g4(v: float) -> str:
    """有効数字 4 桁."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "nan"
    return f"{v:#.4g}" if 1e-3 <= abs(v) < 1e4 or v == 0 else f"{v:.3e}"


def tex_sci(v: float) -> str:
    """有効数字 4 桁の a \\times 10^{e} (LaTeX)."""
    m, e = f"{v:.3e}".split("e")
    return rf"{m} \times 10^{{{int(e)}}}"


def solve_point(rho_B: float, r1: float, model: str, beta: float, nt: int = 0,
                g: float = 1.0) -> dict:
    """実験 5 と同じ関数で 1 点を解き, 指標の辞書を返す."""
    cp = cm.cell_params(rho_B, r1)
    if model == "base":
        out, m = e8.compute_base(cm.row_name(rho_B), cp, "misspec", beta)
    else:
        out, m = e8.compute_predictive(cm.row_name(rho_B), cp, "Predictive", "misspec", beta,
                                       nt, g, True)
    return out


# ============================================================
# 段階 1: 最良点の確認
# ============================================================

def load_summary() -> Dict[str, dict]:
    rows = list(csv.DictReader(open(SUMMARY_CSV, newline="")))
    out = {}
    for label, (rho_B, lr) in TARGETS.items():
        r1 = r1_of(lr)
        hit = [r for r in rows if float(r["rho_B"]) == rho_B and float(r["r1"]) == r1]
        if len(hit) != 1:
            raise RuntimeError(f"{label}: summary.csv に行が {len(hit)} 個")
        out[label] = hit[0]
    return out


def load_points(rho_B: float, r1: float) -> List[dict]:
    """実験 5 の探索で計算した全点 (このマス). 指標は float に直す."""
    rows = [r for r in read_rows(cm.csv_path(rho_B)) if float(r["r1"]) == r1]
    out = []
    for r in rows:
        if r["series"] not in ("Base", "Predictive"):
            continue
        out.append(dict(series=r["series"], stage=r["stage"], beta=float(r["beta"]),
                        n_target=int(r["n_target"]), gamma=float(r["gamma"]),
                        ERP=float(r["ERP"]),
                        P=float(r["P_block_arrival_stable"]), check=r["check"],
                        source=r["source"]))
    return out


def dedupe(points: List[dict]) -> List[dict]:
    seen, out = set(), []
    for p in points:
        k = (p["series"], p["beta"], p["n_target"], p["gamma"])
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def pt_str(p: dict) -> str:
    if p["series"] == "Base":
        return f"Base, β = {p['beta']:.4e}"
    return f"β = {p['beta']:.4e}, n_target = {p['n_target']}, γ = {p['gamma']:g}"


def stage1() -> bool:
    os.makedirs(OUT_DIR, exist_ok=True)
    summ = load_summary()
    lines: List[str] = []
    all_ok = True
    verified = {}
    problems: List[str] = []

    lines += ["# 実験 6 (やり直し) 段階 1: 最良点の確認", ""]
    lines += ["## 1-1. 読み込み", "",
              f"- ファイル: `{SUMMARY_CSV}` (実験 5 = scripts/compare_map.py の集計. "
              "最良点の選び方は compare_map.cell_summary)",
              "- 列: `rho_B`, `r1`, `base_beta` (ベースモデルの β*), `P_ref`, `base_ERP`, "
              "`pred_beta`, `pred_n_target`, `pred_gamma` (提案モデルの最良点), `pred_P`, "
              "`pred_ERP`, `improvement`, `pred_P_over_Pref`",
              f"- 全探索点: `{cm.csv_path(0.8)}`, `{cm.csv_path(0.6)}` "
              "(列 `series`, `beta`, `n_target`, `gamma`, `ERP`, `P_block_arrival_stable`)",
              "- P_block は実験 5 と同じ到着平均のブロッキング確率 `P_block_arrival_stable` を使う.",
              "- 共通設定はコードの値: c = 20, K = 200, b = 5, μ = 1, α = 0.005, δ = 0.6. "
              "電力の係数はコードでは C_b = C_s = 0.04419 b + 0.15503 = 0.37598, "
              "C_i = 0.6 C_b = 0.22559 (依頼の 0.376, 0.226 はこれを丸めた値).",
              "", "読み込んだ値 (丸めなし):", "",
              "| ラベル | ρB | r1 | ベースの β* | 提案の β | n_target | γ |",
              "|---|---|---|---|---|---|---|"]
    for label, r in summ.items():
        lines.append(f"| {label} | {r['rho_B']} | {r['r1']} | {r['base_beta']} | "
                     f"{r['pred_beta']} | {r['pred_n_target']} | {r['pred_gamma']} |")
    lines.append("")

    # ---- 1-2 / 1-3 ----
    lines += ["## 1-2. 論文の値との照合 (表示の桁)", "",
              "| ラベル | 項目 | 期待値 | CSV の値 (同じ桁) | 再計算の値 (同じ桁) | 一致 |",
              "|---|---|---|---|---|---|"]
    recalc_lines = ["## 1-3-1. 再計算", "",
                    "| ラベル | 量 | CSV | 再計算 | 相対誤差 |", "|---|---|---|---|---|"]
    rank_lines = ["## 1-3-2. 最良点であることの確認 (実験 5 の全探索点から)", ""]

    for label, r in summ.items():
        rho_B, r1 = float(r["rho_B"]), float(r["r1"])
        bb, pb = float(r["base_beta"]), float(r["pred_beta"])
        nt, g = int(r["pred_n_target"]), float(r["pred_gamma"])
        base = solve_point(rho_B, r1, "base", bb)
        pred = solve_point(rho_B, r1, "predictive", pb, nt, g)
        p_ref = base["P_block_arrival_stable"]
        imp = (base["ERP"] - pred["ERP"]) / base["ERP"]
        ratio = pred["P_block_arrival_stable"] / p_ref
        rec = dict(base_ERP=base["ERP"], P_ref=p_ref, pred_ERP=pred["ERP"],
                   pred_P=pred["P_block_arrival_stable"], improvement=imp,
                   pred_P_over_Pref=ratio)
        for k, v in rec.items():
            e = relerr(v, float(r[k]))
            ok = e <= RELTOL
            all_ok &= ok
            if not ok:
                problems.append(f"{label} {k}: CSV {r[k]} / 再計算 {v!r} (相対誤差 {e:.3e})")
            recalc_lines.append(f"| {label} | {k} | {float(r[k]):.10g} | {v:.10g} | {e:.2e} |")
        for name, ok_chk in [("base check", base["check"]), ("pred check", pred["check"])]:
            if ok_chk != "ok":
                all_ok = False
                problems.append(f"{label} {name}: {ok_chk}")

        ex = EXPECTED[label]
        comp = [("ベースの β*", ex["base_beta"], bb, bb),
                ("提案の β", ex["pred_beta"], pb, pb),
                ("n_target", str(ex["n_target"]), nt, nt),
                ("γ", str(ex["gamma"]), g, g),
                ("改善率 (%)", ex["improvement_pct"], 100 * float(r["improvement"]), 100 * imp),
                ("P/P_ref", ex["p_over_pref"], float(r["pred_P_over_Pref"]), ratio)]
        for name, exp_s, v_csv, v_re in comp:
            if name in ("n_target", "γ"):
                s_csv, s_re = f"{v_csv:g}", f"{v_re:g}"
                ok = float(exp_s) == float(v_csv)
            else:
                s_csv, s_re = fmt_like(v_csv, exp_s), fmt_like(v_re, exp_s)
                ok = (s_csv == fmt_like(float(exp_s), exp_s)) and (s_re == s_csv)
            all_ok &= ok
            if not ok:
                problems.append(f"{label} {name}: 期待値 {exp_s} / CSV {s_csv} / 再計算 {s_re}")
            lines.append(f"| {label} | {name} | {exp_s} | {s_csv} | {s_re} | "
                         f"{'○' if ok else '×'} |")

        # ---- 1-3-2 ----
        pts = load_points(rho_B, r1)
        bad = [p for p in pts if p["check"] != "ok"]
        pts = dedupe(pts)
        base_pts = sorted([p for p in pts if p["series"] == "Base"], key=lambda p: p["ERP"])
        b1, b2 = base_pts[0], base_pts[1]
        ok_b = b1["beta"] == bb
        cand = [p for p in pts if p["P"] <= p_ref]   # Base の点も候補 (実験 5 と同じ)
        cand.sort(key=lambda p: p["ERP"])
        q1, q2 = cand[0], cand[1]
        ok_p = (q1["series"] == "Predictive" and q1["beta"] == pb and q1["n_target"] == nt
                and q1["gamma"] == g)
        other = next(p for p in cand if (p["n_target"], p["gamma"]) != (nt, g)
                     or p["series"] == "Base")
        uncon = min([p for p in pts if p["series"] == "Predictive"], key=lambda p: p["ERP"])
        all_ok &= ok_b and ok_p and not bad
        if not ok_b:
            problems.append(f"{label}: ベースの ERP 最小点が {pt_str(b1)} (summary は β* = {bb})")
        if not ok_p:
            problems.append(f"{label}: 制約つき ERP 最小点が {pt_str(q1)}")
        if bad:
            problems.append(f"{label}: check が ok でない点が {len(bad)} 個")
        n_base = len(base_pts)
        n_pred = len([p for p in pts if p["series"] == "Predictive"])
        rank_lines += [
            f"### {label} (ρB = {rho_B:g}, r1 = {r1:.4g})", "",
            f"- 探索点: ベース {n_base} 点, 提案 {n_pred} 点 (重複を除く). "
            f"check が ok でない点: {len(bad)} 個.",
            f"- ベースの ERP 最小 (制約なし): {pt_str(b1)}, ERP = {b1['ERP']:.10g} → "
            f"summary の β* と{'一致' if ok_b else '不一致'}.",
            f"  - 2 位: {pt_str(b2)}, ERP = {b2['ERP']:.10g}. 差 {b2['ERP'] - b1['ERP']:.4e} "
            f"(相対 {(b2['ERP'] - b1['ERP']) / b1['ERP']:.3e}).",
            f"- P_block ≤ P_ref (= {p_ref:.6e}) を満たす点: {len(cand)} 個 (ベースの点を含む).",
            f"- その中の ERP 最小: {pt_str(q1)}, ERP = {q1['ERP']:.10g}, "
            f"P/P_ref = {q1['P'] / p_ref:.4f} → summary の最良点と{'一致' if ok_p else '不一致'}.",
            f"  - 2 位: {pt_str(q2)}, ERP = {q2['ERP']:.10g}, P/P_ref = {q2['P'] / p_ref:.4f}. "
            f"差 {q2['ERP'] - q1['ERP']:.4e} (相対 {(q2['ERP'] - q1['ERP']) / q1['ERP']:.3e}).",
            f"  - (n_target, γ) が異なる組の中の 1 位: {pt_str(other)}, ERP = {other['ERP']:.10g}, "
            f"P/P_ref = {other['P'] / p_ref:.4f}. 差 {other['ERP'] - q1['ERP']:.4e} "
            f"(相対 {(other['ERP'] - q1['ERP']) / q1['ERP']:.3e}).",
            f"- 参考: 制約なしの提案の ERP 最小は {pt_str(uncon)}, ERP = {uncon['ERP']:.10g}, "
            f"P/P_ref = {uncon['P'] / p_ref:.4f}.",
            ""]

        verified[label] = dict(rho_B=rho_B, r1=r1, base_beta=bb, pred_beta=pb,
                               pred_n_target=nt, pred_gamma=g,
                               base=dict((k, base[k]) for k in
                                         ["ERP", "P_block_arrival_stable", "E_W", "Cost",
                                          "lambda_eff", "E_B", "E_S", "E_I"]),
                               pred=dict((k, pred[k]) for k in
                                         ["ERP", "P_block_arrival_stable", "E_W", "Cost",
                                          "lambda_eff", "E_B", "E_S", "E_I"]))

    lines += [""] + recalc_lines + [""] + rank_lines
    head = ["## 判定", ""]
    if all_ok:
        head += ["確認完了. 1-2 の期待値はすべて表示の桁で一致し, 1-3 の再計算は CSV と相対誤差 "
                 f"{RELTOL:g} 以下で一致し, 実験 5 の全探索点の中で最良点であることも確かめた.", ""]
    else:
        head += ["不一致あり. 段階 2 には進まない.", ""] + [f"- {p}" for p in problems] + [""]
    lines = lines[:2] + head + lines[2:]
    with open(CHECK_MD, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"書きました: {CHECK_MD}")
    if all_ok:
        with open(VERIFIED_JSON, "w") as f:
            json.dump(verified, f, indent=1)
        print(f"書きました: {VERIFIED_JSON}")
    elif os.path.exists(VERIFIED_JSON):
        os.remove(VERIFIED_JSON)
    print("確認完了" if all_ok else "不一致あり:\n  " + "\n  ".join(problems))
    return all_ok


# ============================================================
# 段階 2: 本計算
# ============================================================

CSV_FIELDS = (["label", "axis", "factor", "rho_B", "r1", "model"] + METRICS +
              ["beta", "n_target", "gamma", "P_block_time", "E_off",
               "relerr_lambda_flow", "relerr_setup_flow", "check", "error"])


def solve_safe(rho_B, r1, model, s) -> dict:
    try:
        if model == "base":
            o = solve_point(rho_B, r1, "base", s["base_beta"])
            beta, nt, g = s["base_beta"], 0, 1.0
        else:
            o = solve_point(rho_B, r1, "predictive", s["pred_beta"], s["pred_n_target"],
                            s["pred_gamma"])
            beta, nt, g = s["pred_beta"], s["pred_n_target"], s["pred_gamma"]
        bmu = cm.BASELINE["b"] * cm.BASELINE["mu"]
        rec = {k: float(o[k]) for k in ["ERP", "E_W", "Cost", "lambda_eff", "E_B", "E_S", "E_I",
                                         "E_off"]}
        rec["P_block"] = float(o["P_block_arrival_stable"])
        rec["P_block_time"] = float(o["P_block"])
        rec["relerr_lambda_flow"] = relerr(bmu * rec["E_B"], rec["lambda_eff"])
        rec["relerr_setup_flow"] = (relerr(beta * rec["E_I"], cm.ALPHA * rec["E_S"])
                                    if model == "base" else float("nan"))
        rec.update(beta=beta, n_target=nt, gamma=g, check=o["check"], error="")
    except Exception as ex:  # noqa: BLE001  計算に失敗した点も記録する
        rec = {k: float("nan") for k in METRICS + ["P_block_time", "E_off",
                                                   "relerr_lambda_flow", "relerr_setup_flow"]}
        rec.update(beta="", n_target="", gamma="", check="error",
                   error=f"{type(ex).__name__}: {ex}")
    return rec


def compute_all(settings: dict) -> List[dict]:
    rows = []
    for label, s in settings.items():
        pts = ([("r1", x, s["rho_B"], s["r1"] * x) for x in X_GRID] +
               [("rhoB", y, s["rho_B"] * y, s["r1"]) for y in Y_GRID])
        for axis, f, rb, r1 in pts:
            for model in ("base", "proposed"):
                rec = solve_safe(rb, r1, "base" if model == "base" else "predictive", s)
                rows.append(dict(label=label, axis=axis, factor=f, rho_B=rb, r1=r1, model=model,
                                 **rec))
            print(f"{label} {axis} {f:.4g}: base ERP {rows[-2]['ERP']:.6g}, "
                  f"proposed ERP {rows[-1]['ERP']:.6g}", flush=True)
    return rows


def isnan(v) -> bool:
    return isinstance(v, float) and math.isnan(v)


FACTOR_LABEL = {"r1": "x", "rhoB": "y"}
AXIS_NAME = {"r1": "r1 のずれ (x = 実際の r1 / 設定を決めた r1)",
             "rhoB": "ρB のずれ (y = 実際の ρB / 設定を決めた ρB)"}


def series(rows, label, axis, model, key):
    rr = sorted([r for r in rows if r["label"] == label and r["axis"] == axis
                 and r["model"] == model], key=lambda r: r["factor"])
    return [r["factor"] for r in rr], [r[key] for r in rr]


# 線の色はモデルごとに決め, 3 枚の図で共通にする
MODEL_COLOR = {"base": "tab:blue", "proposed": "tab:orange"}


def plot(rows: List[dict], settings: dict) -> List[str]:
    """他の実験の Base / Predictive の比較図 (compare_experiment_*_vs_*P.py,
    plotting.plot_four_metrics) と同じ様式: Base は実線と丸, 提案は破線と四角 (色はモデルごと),
    凡例は図の上, grid(alpha=0.3), 軸ラベル 16, 目盛 10, 保存は save_figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mmpp_experiments.plotting import save_figure, set_log_xaxis

    out = []
    for label, s in settings.items():
        stem = FIG_STEM.format(label=label)
        paths = [os.path.join(FIG_DIR, f"{stem}.{e}") for e in ("pdf", "png")]
        exist = [p for p in paths if os.path.exists(p)]
        if exist:
            raise FileExistsError(f"既存のファイルは上書きしない: {exist}")
        style = {"base": dict(color=MODEL_COLOR["base"], linestyle="-", marker="o",
                              markersize=4, label="Base"),
                 "proposed": dict(color=MODEL_COLOR["proposed"], linestyle="--", marker="s",
                                  markersize=4, label="Proposed")}
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        xlabels = {"r1": r"actual $r_1$ / design $r_1$",
                   "rhoB": r"actual $\rho_B$ / design $\rho_B$"}
        for j, axis in enumerate(["r1", "rhoB"]):
            for i, (key, ylabel) in enumerate([("ERP", "ERP"),
                                               ("P_block", r"$P_{\mathrm{block}}$")]):
                ax = axes[i, j]
                for model in ("base", "proposed"):
                    xs, ys = series(rows, label, axis, model, key)
                    ax.plot(xs, ys, **style[model])
                ax.axvline(1.0, color="0.5", linestyle=":", linewidth=1)
                if axis == "r1":
                    set_log_xaxis(ax)
                ax.set_xlabel(xlabels[axis], fontsize=16)
                ax.set_ylabel(ylabel, fontsize=16)
                ax.tick_params(labelsize=10)
                ax.grid(alpha=0.3)
        title = (rf"$\rho_B = {s['rho_B']:g}$, $r_1 = {s['r1']:.4g}$" + "\n" +
                 rf"Base: $\beta^* = {tex_sci(s['base_beta'])}$,   Proposed: "
                 rf"$(\beta^*, n_{{\mathrm{{target}}}}, \gamma) = ({tex_sci(s['pred_beta'])}, "
                 rf"{s['pred_n_target']}, {s['pred_gamma']:g})$")
        fig.suptitle(title, fontsize=14, y=0.995)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2,
                   fontsize=13)
        fig.tight_layout()
        fig.subplots_adjust(top=0.875)
        out += save_figure(fig, FIG_DIR, stem)
        plt.close(fig)
    return out


def ranges_above(xs, d) -> str:
    """d > 0 (提案の ERP がベースを上回る) となる x の範囲を連続区間で書く."""
    segs, cur = [], None
    for x, v in zip(xs, d):
        if v > 0:
            cur = [x, x] if cur is None else [cur[0], x]
        elif cur is not None:
            segs.append(cur)
            cur = None
    if cur is not None:
        segs.append(cur)
    if not segs:
        return "なし"
    return ", ".join(f"{a:.4g}" if a == b else f"{a:.4g}〜{b:.4g}" for a, b in segs) + \
        f" ({sum(1 for v in d if v > 0)} 点)"


def report(rows: List[dict], settings: dict, figs: List[str]) -> str:
    # 検算 1: x = 1, y = 1 の点
    rep1 = []
    for label, s in settings.items():
        for axis in ("r1", "rhoB"):
            for model, key in (("base", "base"), ("proposed", "pred")):
                r = next(r for r in rows if r["label"] == label and r["axis"] == axis
                         and r["model"] == model and r["factor"] == 1.0)
                ref = s[key]
                for k in ["ERP", "E_W", "Cost", "lambda_eff", "E_B", "E_S", "E_I"]:
                    rep1.append(relerr(r[k], ref[k]))
                rep1.append(relerr(r["P_block"], ref["P_block_arrival_stable"]))
    max1 = max(rep1)
    max_lam = max(r["relerr_lambda_flow"] for r in rows if not isnan(r["relerr_lambda_flow"]))
    max_set = max(r["relerr_setup_flow"] for r in rows
                  if r["model"] == "base" and not isnan(r["relerr_setup_flow"]))
    failed = [r for r in rows if r["error"] or r["check"] != "ok"
              or any(isnan(r[k]) for k in METRICS)]

    L = ["# 実験 6 (やり直し): 条件のずれに対する頑健性", ""]
    L += ["## 要点", ""]
    L.append(f"- 検算 1 (x = 1, y = 1 の点が段階 1 の再計算を再現): 最大相対誤差 {max1:.2e} "
             f"(8 指標 × 2 モデル × 2 軸 × 3 ラベル).")
    L.append(f"- 検算 2 (流れの恒等式, 全 {len(rows)} 点): λ_eff = bμE[B] の最大相対誤差 "
             f"{max_lam:.2e}. ベースモデルの αE[S] = βE[I] の最大相対誤差 {max_set:.2e}.")
    above, pr, wide = [], [], []
    for label in settings:
        for axis in ("r1", "rhoB"):
            xs, eb = series(rows, label, axis, "base", "ERP")
            _, ep = series(rows, label, axis, "proposed", "ERP")
            above.append(f"{label} {FACTOR_LABEL[axis]}: "
                         f"{ranges_above(xs, [p - b for p, b in zip(ep, eb)])}")
            for model, name in (("base", "Base"), ("proposed", "Proposed")):
                _, pb = series(rows, label, axis, model, "P_block")
                pr.append(f"{label} {FACTOR_LABEL[axis]} {name}: {g4(min(pb))}〜{g4(max(pb))}")
            _, pb_b = series(rows, label, axis, "base", "P_block")
            _, pb_p = series(rows, label, axis, "proposed", "P_block")
            allp = pb_b + pb_p
            ratio = max(allp) / min(allp)
            wide.append(f"{label} {FACTOR_LABEL[axis]}: {g4(ratio)}"
                        + (" (10 を超える)" if ratio > 10 else ""))
    L.append("- 提案モデルの ERP がベースモデルの ERP を上回る範囲: " + "; ".join(above) + ".")
    L.append("- P_block の最小〜最大: " + "; ".join(pr) + ".")
    L.append("- 各パネル (下段) の P_block の最大 ÷ 最小 (両モデル合わせて): " + "; ".join(wide) + ".")
    L.append(f"- 計算に失敗した点・nan の点・check が ok でない点: "
             + ("なし" if not failed else
                ", ".join(f"{r['label']} {r['axis']} {r['factor']:.4g} {r['model']}"
                          f" ({r['error'] or r['check']})" for r in failed)) + ".")
    L += ["", "## 設定", "",
          "- P_block は実験 5 の基準と同じ到着平均のブロッキング確率 (P_block_arrival_stable). "
          "CSV の P_block_time は時間平均の P(j = K).",
          f"- x: 0.1〜10 の対数等間隔 21 点. y: 0.75〜1.40 の 0.05 刻み 14 点.",
          "- 設定 (段階 1 で確認した値, 丸めなし):", ""]
    for label, s in settings.items():
        L.append(f"  - {label}: ρB = {s['rho_B']:g}, r1 = {s['r1']!r}; Base β* = {s['base_beta']!r}; "
                 f"Proposed (β, n_target, γ) = ({s['pred_beta']!r}, {s['pred_n_target']}, "
                 f"{s['pred_gamma']:g})")
    L += ["", f"- CSV: `{OUT_CSV}`", "- 図: " + ", ".join(f"`{p}`" for p in figs), ""]

    L += ["## 本文用の表 (ERP と P_block, 有効数字 4 桁)", ""]
    for label, s in settings.items():
        L += [f"### {label} (ρB = {s['rho_B']:g}, r1 = {s['r1']:.4g})", "",
              "| ずれ | 実際の ρB | 実際の r1 | Base ERP | Proposed ERP | Base P_block | "
              "Proposed P_block |", "|---|---|---|---|---|---|---|"]
        sel = [("r1", X_GRID[i]) for i in TABLE_X_IDX] + [("rhoB", y) for y in TABLE_Y]
        for axis, f in sel:
            b = next(r for r in rows if r["label"] == label and r["axis"] == axis
                     and r["model"] == "base" and r["factor"] == f)
            p = next(r for r in rows if r["label"] == label and r["axis"] == axis
                     and r["model"] == "proposed" and r["factor"] == f)
            L.append(f"| {FACTOR_LABEL[axis]} = {f:.4g} | {g4(b['rho_B'])} | {g4(b['r1'])} | "
                     f"{g4(b['ERP'])} | {g4(p['ERP'])} | {g4(b['P_block'])} | "
                     f"{g4(p['P_block'])} |")
        L.append("")
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"書きました: {OUT_MD}")
    return OUT_MD


def write_csv(rows: List[dict]) -> None:
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in CSV_FIELDS})
    print(f"書きました: {OUT_CSV}")


def read_csv() -> List[dict]:
    out = []
    for r in csv.DictReader(open(OUT_CSV, newline="")):
        d = dict(r)
        for k in ["factor", "rho_B", "r1"] + METRICS + ["P_block_time", "E_off",
                                                         "relerr_lambda_flow",
                                                         "relerr_setup_flow"]:
            d[k] = float(r[k])
        out.append(d)
    return out


def stage2(plot_only: bool = False) -> None:
    if not os.path.exists(VERIFIED_JSON):
        sys.exit(f"{VERIFIED_JSON} がない. 段階 1 (--stage 1) の確認が完了していない.")
    settings = json.load(open(VERIFIED_JSON))
    if plot_only:
        rows = read_csv()
    else:
        rows = compute_all(settings)
        write_csv(rows)
    figs = plot(rows, settings)
    report(rows, settings, figs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--plot-only", action="store_true",
                    help="段階 2 で CSV を読み, 図と報告だけを作る")
    a = ap.parse_args()
    if a.stage == 1:
        sys.exit(0 if stage1() else 1)
    else:
        stage2(a.plot_only)


if __name__ == "__main__":
    main()
