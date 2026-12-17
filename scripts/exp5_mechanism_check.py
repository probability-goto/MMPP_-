#!/usr/bin/env python
"""実験 5 (比較の地図) の改善の仕組みの図 (compare_map_mechanism) の考察のための整理と検証.

既存の CSV (results/compare_map/ の compare_map_rhoB*.csv, summary.csv, mechanism.csv と
results/experiment_2_phasewise.csv) を読み, 足りない値だけを既存の関数で計算する.
既存の CSV, 図, モデル, GTH のコードは変更しない.

出力 (results/exp5_mechanism_check/):
    exp5_mechanism_table.csv          27 マスの一覧 (作業 1)
    exp5_mechanism_checks.csv         仮説 A, B, C の計算 (作業 2)
    exp5_mechanism_checks_stats.csv   r1 >= 10 での d r1 などの一定性の要約
    exp5_mechanism_phase.csv          フェーズごとの条件付きの値 (rho_B = 0.8 の 5 マス)
    exp5_mechanism_quiet_rhoB0.6.csv  rho_B = 0.6 の閑散期の系の beta 走査 (実験 2 と同じ格子)
    exp5_mechanism_check.md           上の表の Markdown
    exp5_d_mechanism_check.{pdf,png}       d(r1) と d(r1) r1
    exp5_change_mechanism_check.{pdf,png}  E[W], Cost の変化率 x r1
    exp5_beta_mechanism_check.{pdf,png}    Base の beta* / 閑散期の系の beta*

近似 (準静的な近似) の定義は scripts/compare_map_mechanism.py (quasi_static) のまま使う.

使用例:
    python scripts/exp5_mechanism_check.py
"""
import csv
import math
import os
from typing import Dict, List, Optional

import numpy as np

from mmpp.generator import setup_servers
from mmpp_experiments import design as d
from mmpp_experiments import map_point
from mmpp_experiments.csvio import read_rows
from mmpp_experiments.plotting import save_figure, set_log_xaxis
from mmpp_predictive.state_space import build_is_index, busy_count, idle_count, pi_by_level

try:
    import compare_map as cm
    import compare_map_mechanism as mech
    import experiment_2_delayoff as e2
except ImportError:
    import scripts.compare_map as cm
    import scripts.compare_map_mechanism as mech
    import scripts.experiment_2_delayoff as e2

OUT_DIR = os.path.join("results", "exp5_mechanism_check")
C = cm.BASELINE["c"]
B = cm.BASELINE["b"]
C_B = 0.04419 * B + 0.15503
C_S = C_B
C_I = 0.6 * C_B
R1_MIN_FIT = 10.0 * (1 - 1e-9)
PHASE_R1 = [10 ** 0.75, 10.0, 10 ** 1.25, 10 ** 1.5, 100.0]
COLOR = {0.6: "tab:green", 0.8: "tab:blue", 1.12: "tab:red"}


def _f(r, k) -> float:
    v = r[k]
    return float(v) if str(v).strip() not in ("", "None") else float("nan")


def _same(a: float, b: float) -> bool:
    return a == b or abs(a / b - 1) < 1e-9


def write_csv(path: str, rows: List[dict], fields: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


# ============================================================
# 作業 1: 27 マスの一覧
# ============================================================

TABLE_FIELDS = [
    "rho_B", "r1", "sigma",
    "base_beta", "base_beta_edge", "base_beta_scan_min", "base_beta_scan_max",
    "base_ERP", "P_ref", "base_E_W", "base_Cost", "base_E_B", "base_E_I", "base_E_S",
    "pred_is_base", "pred_beta", "pred_n_target", "pred_gamma", "pred_quiet_rate",
    "pred_ERP", "pred_P", "pred_P_over_Pref", "pred_E_W", "pred_Cost",
    "pred_E_B", "pred_E_I", "pred_E_S", "pred_edge",
    "improvement", "dEW", "dCost",
    "qs_improvement", "qs_note", "qs_base_ERP", "qs_pred_ERP", "qs_pred_vs_actual_base",
]


def build_table() -> List[dict]:
    summary = read_rows(os.path.join(cm.OUT_DIR, "summary.csv"))
    mrows = read_rows(mech.OUT_CSV)
    cells = {rb: read_rows(cm.csv_path(rb)) for rb in cm.RHO_B_LEVELS}
    out = []
    for s in summary:
        rho_B, r1 = _f(s, "rho_B"), _f(s, "r1")
        m = [x for x in mrows if _f(x, "rho_B") == rho_B and _f(x, "r1") == r1]
        assert len(m) == 1
        m = m[0]
        rows = [x for x in cells[rho_B] if _f(x, "r1") == r1]
        base = [x for x in rows if x["series"] == "Base"]
        pred = [x for x in rows if x["series"] == "Predictive"]
        b = mech._find(rows, "Base", _f(s, "base_beta"), 0, 1.0)
        pred_is_base = s["pred_is_base"] == "True"
        p = (mech._find(rows, "Base", _f(s, "pred_beta"), 0, 1.0) if pred_is_base else
             mech._find(rows, "Predictive", _f(s, "pred_beta"), int(s["pred_n_target"]),
                        _f(s, "pred_gamma")))
        # summary と mechanism と元の行が一致することを確かめる
        assert _same(_f(b, "ERP"), _f(s, "base_ERP")) and _same(_f(p, "ERP"), _f(s, "pred_ERP"))
        assert _same(_f(m, "improvement"), _f(s, "improvement"))

        bb = sorted({_f(x, "beta") for x in base})
        base_edge = ("下端" if _f(b, "beta") == bb[0] else
                     "上端" if _f(b, "beta") == bb[-1] else "")
        edge = []
        nt, g, pbeta = int(p["n_target"]), _f(p, "gamma"), _f(p, "beta")
        if pred_is_base:
            if pbeta in (bb[0], bb[-1]):
                edge.append("β が走査範囲の端 (Base の点)")
        else:
            same = sorted({_f(x, "beta") for x in pred
                           if int(x["n_target"]) == nt and _f(x, "gamma") == g})
            if pbeta == same[0]:
                edge.append("β が走査範囲の下端")
            elif pbeta == same[-1]:
                edge.append("β が走査範囲の上端")
            if nt == C:
                edge.append("n_target = c (格子の上端)")
            gmax = max(_f(x, "gamma") for x in pred if int(x["n_target"]) == nt)
            if g == gmax and g > 1:
                edge.append(f"γ が走査範囲の上端 ({gmax:g})")

        qs = _f(m, "qs_improvement")
        if math.isnan(qs):
            note = (f"0 < n_target = {nt} < c: 保護が台数によって効いたり効かなかったりし, "
                    "バースト期の系の Delayoff 率を 1 つに決められない")
        elif nt == 0:
            note = "n_target = 0: バースト期の系は β, 閑散期の系は γβ"
        else:
            note = "n_target = c: バースト期の系は 1e-12 (0 の代わり), 閑散期の系は γβ"
        out.append(dict(
            rho_B=rho_B, r1=r1, sigma=_f(s, "sigma"),
            base_beta=_f(b, "beta"), base_beta_edge=base_edge,
            base_beta_scan_min=bb[0], base_beta_scan_max=bb[-1],
            base_ERP=_f(b, "ERP"), P_ref=_f(s, "P_ref"), base_E_W=_f(b, "E_W"),
            base_Cost=_f(b, "Cost"), base_E_B=_f(b, "E_B"), base_E_I=_f(b, "E_I"),
            base_E_S=_f(b, "E_S"),
            pred_is_base=pred_is_base, pred_beta=pbeta, pred_n_target=nt, pred_gamma=g,
            pred_quiet_rate=g * pbeta, pred_ERP=_f(p, "ERP"),
            pred_P=_f(p, "P_block_arrival_stable"), pred_P_over_Pref=_f(s, "pred_P_over_Pref"),
            pred_E_W=_f(p, "E_W"), pred_Cost=_f(p, "Cost"), pred_E_B=_f(p, "E_B"),
            pred_E_I=_f(p, "E_I"), pred_E_S=_f(p, "E_S"), pred_edge="; ".join(edge),
            improvement=_f(s, "improvement"), dEW=_f(m, "dEW"), dCost=_f(m, "dCost"),
            qs_improvement="" if math.isnan(qs) else qs, qs_note=note,
            qs_base_ERP=_f(m, "qs_base_ERP"),
            qs_pred_ERP="" if math.isnan(qs) else _f(m, "qs_pred_ERP"),
            qs_pred_vs_actual_base=("" if math.isnan(qs) else
                                    (_f(b, "ERP") - _f(m, "qs_pred_ERP")) / _f(b, "ERP")),
        ))
    return sorted(out, key=lambda r: (r["rho_B"], r["r1"]))


def check_quasi_static(table: List[dict]) -> float:
    """mechanism.csv の近似の値を 1 マス (rho_B = 0.8, r1 = 17.8) で解き直して一致を確かめる."""
    r = [x for x in table if x["rho_B"] == 0.8 and _same(x["r1"], 10 ** 1.25)][0]
    qb = mech.quasi_static(0.8, r["base_beta"], r["base_beta"])
    qp = mech.quasi_static(0.8, r["pred_quiet_rate"], 1e-12)
    return max(abs(qb["ERP"] / r["qs_base_ERP"] - 1), abs(qp["ERP"] / r["qs_pred_ERP"] - 1))


# ============================================================
# 作業 2: 仮説 A, B, C
# ============================================================

def quiet_beta_star() -> Dict[float, dict]:
    """閑散期の系 (到着率 lambda_0 のポアソン到着) で ERP を最小にする beta.

    rho_B = 0.8, 1.12 は experiment_2_phasewise.csv の alpha = 0.005 の行から.
    rho_B = 0.6 は CSV にないので, 実験 2 と同じ格子 (e2.BETA_GRID と損益分岐の値) と同じ関数で解く.
    """
    rows = read_rows(os.path.join("results", "experiment_2_phasewise.csv"))
    res = {}
    for rho_B in (0.8, 1.12):
        q = [r for r in rows if r["phase"] == "quiet" and _f(r, "rho_B_mmpp") == rho_B
             and _f(r, "alpha") == cm.ALPHA]
        best = min(q, key=lambda r: _f(r, "ERP"))
        bs = sorted(_f(r, "beta") for r in q)
        res[rho_B] = dict(beta=_f(best, "beta"), ERP=_f(best, "ERP"), n=len(q),
                          edge=_f(best, "beta") in (bs[0], bs[-1]),
                          source="experiment_2_phasewise.csv")
    path = os.path.join(OUT_DIR, "exp5_mechanism_quiet_rhoB0.6.csv")
    if os.path.exists(path):
        q = read_rows(path)
    else:
        q = []
        for beta in e2.betas_for(cm.ALPHA, e2.BETA_GRID):
            row = d.solve_row("rhoB0.6_quiet_a0.005", d.rho_of(0.6) * (1 - d.DELTA), 0.0, 1.0,
                              alpha=cm.ALPHA, beta=beta, r1="")
            q.append(dict(row, phase="quiet", rho_B_mmpp=0.6))
        write_csv(path, q, e2.FIELDS_B)
        q = read_rows(path)
    best = min(q, key=lambda r: _f(r, "ERP"))
    bs = sorted(_f(r, "beta") for r in q)
    res[0.6] = dict(beta=_f(best, "beta"), ERP=_f(best, "ERP"), n=len(q),
                    edge=_f(best, "beta") in (bs[0], bs[-1]),
                    source="exp5_mechanism_quiet_rhoB0.6.csv (新しく計算)")
    return res


CHECK_FIELDS = [
    "rho_B", "r1", "pred_n_target", "pred_gamma", "pred_quiet_rate",
    "improvement", "qs_improvement", "d", "d_x_r1",
    "dEW", "dEW_x_r1", "dCost", "dCost_x_r1",
    "base_beta", "quiet_beta_exp2grid", "base_over_quiet", "beta_qs_mechanism",
    "base_over_beta_qs",
    "base_lim_beta", "base_over_base_lim", "pred_rate_over_lim",
    "L_free", "imp_minus_Lfree", "imp_minus_Lfree_x_r1",
    "base_switch_excess", "base_switch_excess_x_r1", "pred_switch_excess",
    "pred_switch_excess_x_r1",
]


def build_checks(table: List[dict], qb: Dict[float, dict]) -> List[dict]:
    mrows = read_rows(mech.OUT_CSV)
    out = []
    for t in table:
        m = [x for x in mrows if _f(x, "rho_B") == t["rho_B"] and _f(x, "r1") == t["r1"]][0]
        qs = t["qs_improvement"]
        dd = "" if qs == "" else t["improvement"] - qs
        out.append(dict(
            rho_B=t["rho_B"], r1=t["r1"], pred_n_target=t["pred_n_target"],
            pred_gamma=t["pred_gamma"], pred_quiet_rate=t["pred_quiet_rate"],
            improvement=t["improvement"], qs_improvement=qs, d=dd,
            d_x_r1="" if dd == "" else dd * t["r1"],
            dEW=t["dEW"], dEW_x_r1=t["dEW"] * t["r1"],
            dCost=t["dCost"], dCost_x_r1=t["dCost"] * t["r1"],
            base_beta=t["base_beta"], quiet_beta_exp2grid=qb[t["rho_B"]]["beta"],
            base_over_quiet=t["base_beta"] / qb[t["rho_B"]]["beta"],
            beta_qs_mechanism=_f(m, "beta_qs"),
            base_over_beta_qs=t["base_beta"] / _f(m, "beta_qs"),
            # 切り替わりの効果の大きさ: 実際の ERP / 同じ制御の近似の ERP - 1
            base_switch_excess=t["base_ERP"] / t["qs_base_ERP"] - 1,
            base_switch_excess_x_r1=(t["base_ERP"] / t["qs_base_ERP"] - 1) * t["r1"],
            pred_switch_excess=("" if qs == "" else t["pred_ERP"] / t["qs_pred_ERP"] - 1),
            pred_switch_excess_x_r1=("" if qs == "" else
                                     (t["pred_ERP"] / t["qs_pred_ERP"] - 1) * t["r1"]),
        ))
    return out


STAT_FIELDS = ["rho_B", "quantity", "n", "r1_values", "min", "max", "mean", "cv",
               "max_over_min", "loglog_slope_abs_vs_r1", "same_sign"]


def build_stats(checks: List[dict]) -> List[dict]:
    """r1 >= 10 で x r1 がほぼ一定か: 変動係数, 最大/最小, |x| の log-log の傾き (-1 なら反比例)."""
    out = []
    for rho_B in cm.RHO_B_LEVELS:
        rr = [c for c in checks if c["rho_B"] == rho_B and c["r1"] >= R1_MIN_FIT]
        for base_key, key in (("d", "d_x_r1"), ("dEW", "dEW_x_r1"), ("dCost", "dCost_x_r1"),
                              ("imp_minus_Lfree", "imp_minus_Lfree_x_r1"),
                              ("base_switch_excess", "base_switch_excess_x_r1"),
                              ("pred_switch_excess", "pred_switch_excess_x_r1")):
            pts = [(c["r1"], c[base_key], c[key]) for c in rr if c[key] != ""]
            if len(pts) < 2:
                out.append(dict(rho_B=rho_B, quantity=key, n=len(pts),
                                r1_values=" ".join(f"{p[0]:.3g}" for p in pts)))
                continue
            v = np.array([p[2] for p in pts])
            x = np.array([p[1] for p in pts])
            same = bool(np.all(x > 0) or np.all(x < 0))
            slope = (float(np.polyfit(np.log10([p[0] for p in pts]), np.log10(np.abs(x)), 1)[0])
                     if same else "")
            out.append(dict(
                rho_B=rho_B, quantity=key, n=len(pts),
                r1_values=" ".join(f"{p[0]:.3g}" for p in pts),
                min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                cv=float(v.std() / abs(v.mean())) if v.mean() != 0 else "",
                max_over_min=float(v.max() / v.min()) if same else "",
                loglog_slope_abs_vs_r1=slope, same_sign=same))
    return out



# ============================================================
# 補足: 近似の世界での r1 -> 無限大の極限 (細かい beta の格子)
# ============================================================

QS_FINE_GRID = [float(x) for x in np.logspace(-6, -1, 81)]  # 1 桁あたり 16 点
BURST_OFF = 1e-12  # compare_map_mechanism.py と同じ (Delayoff 率 0 の代わり)
QS_GRID_FIELDS = ["rho_B", "phase", "beta", "E_N", "lambda_eff", "Cost", "E_W", "ERP",
                  "E_I", "E_S", "check"]
LIMIT_FIELDS = [
    "rho_B", "quiet_beta_fine", "quiet_beta_fine_edge", "burst_beta_fine",
    "base_lim_beta", "base_lim_beta_edge", "base_lim_ERP",
    "predc_lim_quiet_rate", "predc_lim_quiet_rate_edge", "predc_lim_ERP", "L_c",
    "free_lim_quiet_rate", "free_lim_burst_rate", "free_lim_ERP", "L_free",
    "base_lim_over_quiet_fine", "qs_recompute_relerr",
]


def qs_grid() -> List[dict]:
    path = os.path.join(OUT_DIR, "exp5_mechanism_qs_grid.csv")
    if not os.path.exists(path):
        rows = []
        for rho_B in cm.RHO_B_LEVELS:
            for phase, fac, grid in (("quiet", 1 - cm.DELTA, QS_FINE_GRID),
                                     ("burst", 1 + cm.DELTA, [BURST_OFF] + QS_FINE_GRID)):
                for beta in grid:
                    r = mech._phase(rho_B, fac, beta)
                    rows.append(dict(rho_B=rho_B, phase=phase, beta=beta,
                                     **{k: r[k] for k in QS_GRID_FIELDS[3:]}))
            print(f"近似の格子: rho_B={rho_B:g} 完了")
        write_csv(path, rows, QS_GRID_FIELDS)
    return [dict(r, rho_B=_f(r, "rho_B"), beta=_f(r, "beta"),
                 **{k: _f(r, k) for k in QS_GRID_FIELDS[3:-1]}) for r in read_rows(path)]


def qs_limits(grid: List[dict], qb: Dict[float, dict]) -> List[dict]:
    out = []
    for rho_B in cm.RHO_B_LEVELS:
        q = {r["beta"]: r for r in grid if r["rho_B"] == rho_B and r["phase"] == "quiet"}
        b = {r["beta"]: r for r in grid if r["rho_B"] == rho_B and r["phase"] == "burst"}

        def erp(x, y):
            return ((q[x]["E_N"] + b[y]["E_N"]) / (q[x]["lambda_eff"] + b[y]["lambda_eff"])
                    * (q[x]["Cost"] + b[y]["Cost"]) / 2)

        qs = sorted(q)
        edge = lambda v: v in (qs[0], qs[-1])  # noqa: E731
        qbeta = min(qs, key=lambda x: q[x]["ERP"])
        bbeta = min(b, key=lambda x: b[x]["ERP"])
        base_b = min(qs, key=lambda x: erp(x, x))
        pc = min(qs, key=lambda x: erp(x, BURST_OFF))
        fq, fb = min(((x, y) for x in qs for y in b), key=lambda t: erp(*t))
        ref = mech.quasi_static(rho_B, pc, BURST_OFF)["ERP"]
        out.append(dict(
            rho_B=rho_B, quiet_beta_fine=qbeta, quiet_beta_fine_edge=edge(qbeta),
            burst_beta_fine=bbeta,
            base_lim_beta=base_b, base_lim_beta_edge=edge(base_b), base_lim_ERP=erp(base_b, base_b),
            predc_lim_quiet_rate=pc, predc_lim_quiet_rate_edge=edge(pc),
            predc_lim_ERP=erp(pc, BURST_OFF),
            L_c=(erp(base_b, base_b) - erp(pc, BURST_OFF)) / erp(base_b, base_b),
            free_lim_quiet_rate=fq, free_lim_burst_rate=fb, free_lim_ERP=erp(fq, fb),
            L_free=(erp(base_b, base_b) - erp(fq, fb)) / erp(base_b, base_b),
            base_lim_over_quiet_fine=base_b / qbeta,
            qs_recompute_relerr=abs(ref / erp(pc, BURST_OFF) - 1),
        ))
    return out


def add_limit_columns(checks: List[dict], limits: List[dict]) -> None:
    for c in checks:
        lim = [x for x in limits if x["rho_B"] == c["rho_B"]][0]
        c["base_lim_beta"] = lim["base_lim_beta"]
        c["base_over_base_lim"] = c["base_beta"] / lim["base_lim_beta"]
        c["L_free"] = lim["L_free"]
        c["imp_minus_Lfree"] = c["improvement"] - lim["L_free"]
        c["imp_minus_Lfree_x_r1"] = c["imp_minus_Lfree"] * c["r1"]
        c["pred_rate_over_lim"] = (c["pred_quiet_rate"] / lim["predc_lim_quiet_rate"]
                                   if c["pred_n_target"] == C else "")


# ============================================================
# 追加: フェーズごとの条件付きの値
# ============================================================

PHASE_FIELDS = ["rho_B", "r1", "model", "beta", "n_target", "gamma", "F", "phase", "P_F",
                "E_N_F", "E_B_F", "E_I_F", "E_S_F", "Cost_F", "lambda_eff_F",
                "ERP_resolved", "ERP_csv", "ERP_relerr"]


def _phase_base(m) -> List[dict]:
    p = m.params
    D_M = p.D_M
    pi = np.asarray(m.pi).reshape(p.K + 1, p.c + 1, D_M)  # 添字 [j, i, F] (mmpp.state_space)
    j = np.arange(p.K + 1)[:, None]
    i = np.arange(p.c + 1)[None, :]
    Bc = np.minimum(i, j // p.b)
    Ic = i - Bc
    Sc = np.array([[setup_servers(ii, jj, p.b, p.c) for ii in range(p.c + 1)]
                   for jj in range(p.K + 1)])
    J = np.broadcast_to(j, Bc.shape)
    return _phase_moments(pi, J, Bc, Ic, Sc, p)


def _phase_pred(m) -> List[dict]:
    p = m.params
    D_M = p.D_M
    _, pairs = build_is_index(p.c)
    pi = pi_by_level(m.pi, p.c, p.K, D_M)  # 添字 [j, iota(i, s), F]
    Bc = np.array([[busy_count(i, jj, p.b) for (i, s) in pairs] for jj in range(p.K + 1)])
    Ic = np.array([[idle_count(i, jj, p.b) for (i, s) in pairs] for jj in range(p.K + 1)])
    Sc = np.array([[s for (i, s) in pairs] for jj in range(p.K + 1)])
    J = np.broadcast_to(np.arange(p.K + 1)[:, None], Bc.shape)
    return _phase_moments(pi, J, Bc, Ic, Sc, p)


def _phase_moments(pi, J, Bc, Ic, Sc, p) -> List[dict]:
    out = []
    for F in range(p.D_M):
        w = pi[:, :, F]
        PF = float(w.sum())
        eb, ei, es = (float((X * w).sum()) / PF for X in (Bc, Ic, Sc))
        out.append(dict(
            F=F, phase="quiet" if F == 0 else "burst", P_F=PF,
            E_N_F=float((J * w).sum()) / PF, E_B_F=eb, E_I_F=ei, E_S_F=es,
            Cost_F=C_B * eb + C_S * es + C_I * ei,
            lambda_eff_F=float(p.lambdas[F]) * float(w[:-1].sum()) / PF,
        ))
    return out


def build_phase(table: List[dict]) -> List[dict]:
    out = []
    for r1 in PHASE_R1:
        t = [x for x in table if x["rho_B"] == 0.8 and _same(x["r1"], r1)][0]
        cp = cm.cell_params(0.8, t["r1"])
        _, mb = map_point.compute_base(0, cp, "mech_check", t["base_beta"])
        pts = [("Base", t["base_beta"], 0, 1.0, mb, t["base_ERP"])]
        if t["pred_is_base"]:
            pts.append(("Pred", t["pred_beta"], 0, 1.0,
                        map_point.compute_base(0, cp, "mech_check", t["pred_beta"])[1],
                        t["pred_ERP"]))
        else:
            _, mp = map_point.compute_predictive(0, cp, "Predictive", "mech_check", t["pred_beta"],
                                             t["pred_n_target"], t["pred_gamma"], True)
            pts.append(("Pred", t["pred_beta"], t["pred_n_target"], t["pred_gamma"], mp,
                        t["pred_ERP"]))
        for name, beta, nt, g, m, erp_csv in pts:
            erp = (m.erp_paper() if hasattr(m, "erp_paper") else
                   m.all_metrics()["ERP_paper"])
            moms = _phase_pred(m) if name == "Pred" and not t["pred_is_base"] else _phase_base(m)
            for ph in moms:
                out.append(dict(rho_B=0.8, r1=t["r1"], model=name, beta=beta, n_target=nt,
                                gamma=g, ERP_resolved=erp, ERP_csv=erp_csv,
                                ERP_relerr=abs(erp / erp_csv - 1), **ph))
        print(f"フェーズごとの値: rho_B=0.8, r1={t['r1']:.3g} 完了")
    return out


PHASE_DIFF_FIELDS = ["r1", "phase", "dE_N_F", "dE_B_F", "dE_I_F", "dE_S_F", "dCost_F",
                     "share_of_dE_N", "share_of_dCost"]


def phase_diffs(phase: List[dict]) -> List[dict]:
    """Pred - Base のフェーズごとの差と, 時間平均の差に占める割合 (P(F) で重み付け)."""
    out = []
    for r1 in sorted({p["r1"] for p in phase}):
        by = {(p["model"], p["F"]): p for p in phase if p["r1"] == r1}
        tot_n = sum(by[("Pred", F)]["P_F"] * by[("Pred", F)]["E_N_F"]
                    - by[("Base", F)]["P_F"] * by[("Base", F)]["E_N_F"] for F in (0, 1))
        tot_c = sum(by[("Pred", F)]["P_F"] * by[("Pred", F)]["Cost_F"]
                    - by[("Base", F)]["P_F"] * by[("Base", F)]["Cost_F"] for F in (0, 1))
        for F in (0, 1):
            pp, bb = by[("Pred", F)], by[("Base", F)]
            cn = pp["P_F"] * pp["E_N_F"] - bb["P_F"] * bb["E_N_F"]
            cc = pp["P_F"] * pp["Cost_F"] - bb["P_F"] * bb["Cost_F"]
            out.append(dict(
                r1=r1, phase=pp["phase"],
                dE_N_F=pp["E_N_F"] - bb["E_N_F"], dE_B_F=pp["E_B_F"] - bb["E_B_F"],
                dE_I_F=pp["E_I_F"] - bb["E_I_F"], dE_S_F=pp["E_S_F"] - bb["E_S_F"],
                dCost_F=pp["Cost_F"] - bb["Cost_F"],
                share_of_dE_N=cn / tot_n, share_of_dCost=cc / tot_c))
    return out


# ============================================================
# 図
# ============================================================

def _plot_lines(ax, checks, key, scale=100.0, only=None):
    for rho_B in cm.RHO_B_LEVELS:
        rr = [c for c in checks if c["rho_B"] == rho_B and c[key] != ""]
        if not rr:
            continue
        ax.plot([c["r1"] for c in rr], [scale * c[key] for c in rr], marker="o",
                markersize=5, linewidth=2, color=COLOR[rho_B], label=rf"$\rho_B={rho_B:g}$")


def _finish(ax, ylabel):
    set_log_xaxis(ax)
    ax.axhline(0, color="0.5", linewidth=0.8)
    ax.axvline(10, color="0.6", linewidth=0.8, linestyle=":")
    ax.set_xlabel(r"$r_1=\alpha/\sigma$", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)


def plot_all(checks: List[dict], limits: List[dict]) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    _plot_lines(axes[0], checks, "d")
    _finish(axes[0], r"$d(r_1)$ = actual $-$ approx. improvement [%]")
    _plot_lines(axes[1], checks, "d_x_r1")
    _finish(axes[1], r"$d(r_1)\times r_1$ [%]")
    fig.tight_layout()
    paths += save_figure(fig, OUT_DIR, "exp5_d_mechanism_check")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    _plot_lines(axes[0], checks, "dEW_x_r1")
    _finish(axes[0], r"$E[W]$ change $\times r_1$ [%]")
    _plot_lines(axes[1], checks, "dCost_x_r1")
    _finish(axes[1], r"Cost change $\times r_1$ [%]")
    fig.tight_layout()
    paths += save_figure(fig, OUT_DIR, "exp5_change_mechanism_check")
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(6, 4.4))
    _plot_lines(ax, checks, "base_over_quiet", scale=1.0)
    for lim in limits:
        ax.axhline(lim["base_lim_beta"] / [c for c in checks if c["rho_B"] == lim["rho_B"]][0][
            "quiet_beta_exp2grid"], color=COLOR[lim["rho_B"]], linewidth=1.2, linestyle="--")
    ax.axhline(1, color="0.3", linewidth=0.8, linestyle=":")
    from matplotlib.lines import Line2D
    h, lab = ax.get_legend_handles_labels()
    h.append(Line2D([], [], color="0.3", linestyle="--"))
    lab.append(r"limit $r_1\to\infty$ (approx.)")
    _finish(ax, r"Base $\beta^*$ / quiet-system $\beta^*$")
    ax.set_yscale("log")
    ax.legend(h, lab, fontsize=9, loc="lower right")
    fig.tight_layout()
    paths += save_figure(fig, OUT_DIR, "exp5_beta_mechanism_check")
    plt.close(fig)
    return paths


# ============================================================
# Markdown
# ============================================================

def _g(v, fmt):
    if v == "" or v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return format(v, fmt)


def _md_table(rows, cols):
    lines = ["| " + " | ".join(h for h, _, _ in cols) + " |",
             "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_g(r.get(k, ""), f) if f else str(r.get(k, "")) for _, k, f in cols)
                     + " |")
    return lines


def write_md(table, checks, stats, qb, phase, pdiff, qs_err, figs, limits) -> None:
    pct = lambda r, k: dict(r, **{k: (100 * r[k] if r[k] != "" else "")})  # noqa: E731
    L = ["# 実験 5 の改善の仕組みの検証", "",
         "scripts/exp5_mechanism_check.py で生成. 値はすべて同じフォルダの CSV と同じ.", "",
         f"- 近似の再計算の確認 (rho_B = 0.8, r1 = 17.8 の qs_base_ERP と qs_pred_ERP の相対誤差の最大): {qs_err:.2e}",
         "", "## 作業 1: 27 マスの一覧 (ベースモデル)", ""]
    L += _md_table(table, [
        ("ρ_B", "rho_B", "g"), ("r1", "r1", ".3g"), ("σ", "sigma", ".3g"),
        ("β*", "base_beta", ".4g"), ("端", "base_beta_edge", None),
        ("ERP_Base", "base_ERP", ".5f"), ("P_ref", "P_ref", ".3e"),
        ("E[W]", "base_E_W", ".4f"), ("Cost", "base_Cost", ".4f"), ("E[B]", "base_E_B", ".3f"),
        ("E[I]", "base_E_I", ".3f"), ("E[S]", "base_E_S", ".4f")])
    L += ["", "## 作業 1: 27 マスの一覧 (提案モデルの最良点)", ""]
    L += _md_table(table, [
        ("ρ_B", "rho_B", "g"), ("r1", "r1", ".3g"), ("β", "pred_beta", ".4g"),
        ("n_t", "pred_n_target", "d"), ("γ", "pred_gamma", "g"),
        ("γβ", "pred_quiet_rate", ".4g"), ("ERP_Pred", "pred_ERP", ".5f"),
        ("P_block", "pred_P", ".3e"), ("P/P_ref", "pred_P_over_Pref", ".3f"),
        ("E[W]", "pred_E_W", ".4f"), ("Cost", "pred_Cost", ".4f"), ("E[B]", "pred_E_B", ".3f"),
        ("E[I]", "pred_E_I", ".3f"), ("E[S]", "pred_E_S", ".4f"), ("端", "pred_edge", None)])
    L += ["", "## 作業 1: 改善率と近似 ([%])", ""]
    tt = [dict(r, improvement=100 * r["improvement"], dEW=100 * r["dEW"],
               dCost=100 * r["dCost"],
               qs_improvement=100 * r["qs_improvement"] if r["qs_improvement"] != "" else "",
               qs_pred_vs_actual_base=(100 * r["qs_pred_vs_actual_base"]
                                       if r["qs_pred_vs_actual_base"] != "" else ""))
          for r in table]
    L += _md_table(tt, [
        ("ρ_B", "rho_B", "g"), ("r1", "r1", ".3g"), ("改善率", "improvement", ".3f"),
        ("E[W] 変化", "dEW", ".3f"), ("Cost 変化", "dCost", ".3f"),
        ("近似の改善率", "qs_improvement", ".3f"), ("近似の基準 ERP", "qs_base_ERP", ".5f"),
        ("近似の Pred ERP", "qs_pred_ERP", ".5f"),
        ("参考: 実際の ERP_Base 基準", "qs_pred_vs_actual_base", ".3f"),
        ("近似の扱い", "qs_note", None)])
    L += ["", "## 作業 2: 仮説 A, C ([%])", ""]
    ct = [dict(c, **{k: (100 * c[k] if c[k] != "" else "") for k in
                     ("improvement", "qs_improvement", "d", "d_x_r1", "dEW", "dEW_x_r1",
                      "dCost", "dCost_x_r1")}) for c in checks]
    L += _md_table(ct, [
        ("ρ_B", "rho_B", "g"), ("r1", "r1", ".3g"), ("n_t", "pred_n_target", "d"),
        ("γ", "pred_gamma", "g"), ("γβ", "pred_quiet_rate", ".3g"),
        ("改善率", "improvement", ".3f"), ("近似", "qs_improvement", ".3f"),
        ("d", "d", ".3f"), ("d×r1", "d_x_r1", ".3f"), ("ΔE[W]", "dEW", ".3f"),
        ("ΔE[W]×r1", "dEW_x_r1", ".2f"), ("ΔCost", "dCost", ".3f"),
        ("ΔCost×r1", "dCost_x_r1", ".2f")])
    L += ["", "### r1 ≥ 10 での一定性の要約 (値は ×r1 の量, [比率のまま])", ""]
    L += _md_table(stats, [
        ("ρ_B", "rho_B", "g"), ("量", "quantity", None), ("n", "n", "d"),
        ("r1", "r1_values", None), ("最小", "min", ".4g"), ("最大", "max", ".4g"),
        ("変動係数", "cv", ".3f"), ("最大/最小", "max_over_min", ".3f"),
        ("|x| の log-log 傾き", "loglog_slope_abs_vs_r1", ".3f"), ("同符号", "same_sign", None)])
    L += ["", "## 作業 2: 仮説 B", "",
          "閑散期の系の β*: " + ", ".join(
              f"ρ_B={rb:g}: {qb[rb]['beta']:.4g} ({qb[rb]['source']}, {qb[rb]['n']} 点, "
              f"走査範囲の端: {qb[rb]['edge']})" for rb in sorted(qb)), ""]
    L += _md_table(checks, [
        ("ρ_B", "rho_B", "g"), ("r1", "r1", ".3g"), ("Base β*", "base_beta", ".4g"),
        ("閑散期の系の β* (実験 2 の格子)", "quiet_beta_exp2grid", ".4g"),
        ("比", "base_over_quiet", ".3f"), ("β_qs (mechanism の格子)", "beta_qs_mechanism", ".4g"),
        ("比 (β_qs)", "base_over_beta_qs", ".3f")])
    L += ["", "## 補足: 近似の世界での r1 → ∞ の極限 (β の格子は 1e-6〜1e-1 の 1 桁あたり 16 点)", "",
          "base_lim: 両フェーズで同じ β の近似の ERP を最小にする β. predc_lim: 閑散期の率だけを選び, "
          "バースト期は 1e-12 (n_target = c の形). free_lim: 両フェーズの率を別々に選ぶ. "
          "L_c, L_free: base_lim に対する近似の改善率.", ""]
    L += _md_table(limits, [
        ("ρ_B", "rho_B", "g"), ("閑散期の系の β*", "quiet_beta_fine", ".4g"),
        ("バースト期の系の β*", "burst_beta_fine", ".3g"),
        ("base_lim β", "base_lim_beta", ".4g"), ("端", "base_lim_beta_edge", None),
        ("base_lim ERP", "base_lim_ERP", ".5f"),
        ("predc_lim 閑散期の率", "predc_lim_quiet_rate", ".4g"),
        ("predc_lim ERP", "predc_lim_ERP", ".5f"), ("L_c", "L_c", ".5f"),
        ("free_lim (閑散, バースト)", "free_lim_quiet_rate", ".4g"),
        ("", "free_lim_burst_rate", ".3g"), ("L_free", "L_free", ".5f"),
        ("base_lim / 閑散期 β*", "base_lim_over_quiet_fine", ".3f"),
        ("近似の再計算の相対誤差", "qs_recompute_relerr", ".1e")])
    L += [""]
    L += _md_table(checks, [
        ("ρ_B", "rho_B", "g"), ("r1", "r1", ".3g"), ("Base β*", "base_beta", ".4g"),
        ("Base β* / base_lim", "base_over_base_lim", ".3f"),
        ("Pred γβ / predc_lim", "pred_rate_over_lim", ".3f"),
        ("改善率 − L_free", "imp_minus_Lfree", ".5f"),
        ("(改善率 − L_free)×r1", "imp_minus_Lfree_x_r1", ".4f"),
        ("Base: 実際/近似 − 1", "base_switch_excess", ".4f"),
        ("×r1", "base_switch_excess_x_r1", ".3f"),
        ("Pred: 実際/近似 − 1", "pred_switch_excess", ".4f"),
        ("×r1 ", "pred_switch_excess_x_r1", ".3f")])
    L += ["", "## 追加: フェーズごとの条件付きの値 (ρ_B = 0.8)", ""]
    L += _md_table(phase, [
        ("r1", "r1", ".3g"), ("モデル", "model", None), ("β", "beta", ".4g"),
        ("n_t", "n_target", "d"), ("γ", "gamma", "g"), ("フェーズ", "phase", None),
        ("P(F)", "P_F", ".4f"), ("E[N|F]", "E_N_F", ".4f"), ("E[B|F]", "E_B_F", ".4f"),
        ("E[I|F]", "E_I_F", ".4f"), ("E[S|F]", "E_S_F", ".5f"), ("Cost|F", "Cost_F", ".4f"),
        ("λ_eff|F", "lambda_eff_F", ".4f"), ("ERP の再計算の相対誤差", "ERP_relerr", ".1e")])
    L += ["", "### Pred − Base (フェーズごと) と時間平均の差に占める割合", ""]
    L += _md_table(pdiff, [
        ("r1", "r1", ".3g"), ("フェーズ", "phase", None), ("ΔE[N|F]", "dE_N_F", ".4f"),
        ("ΔE[B|F]", "dE_B_F", ".4f"), ("ΔE[I|F]", "dE_I_F", ".4f"),
        ("ΔE[S|F]", "dE_S_F", ".5f"), ("ΔCost|F", "dCost_F", ".4f"),
        ("ΔE[N] に占める割合", "share_of_dE_N", ".3f"),
        ("ΔCost に占める割合", "share_of_dCost", ".3f")])
    L += ["", "## 図", ""] + [f"- {f}" for f in figs] + [""]
    with open(os.path.join(OUT_DIR, "exp5_mechanism_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    table = build_table()
    write_csv(os.path.join(OUT_DIR, "exp5_mechanism_table.csv"), table, TABLE_FIELDS)
    qs_err = check_quasi_static(table)
    qb = quiet_beta_star()
    checks = build_checks(table, qb)
    limits = qs_limits(qs_grid(), qb)
    write_csv(os.path.join(OUT_DIR, "exp5_mechanism_qs_limit.csv"), limits, LIMIT_FIELDS)
    add_limit_columns(checks, limits)
    write_csv(os.path.join(OUT_DIR, "exp5_mechanism_checks.csv"), checks, CHECK_FIELDS)
    stats = build_stats(checks)
    write_csv(os.path.join(OUT_DIR, "exp5_mechanism_checks_stats.csv"), stats, STAT_FIELDS)
    phase = build_phase(table)
    write_csv(os.path.join(OUT_DIR, "exp5_mechanism_phase.csv"), phase, PHASE_FIELDS)
    pdiff = phase_diffs(phase)
    write_csv(os.path.join(OUT_DIR, "exp5_mechanism_phase_diff.csv"), pdiff, PHASE_DIFF_FIELDS)
    figs = plot_all(checks, limits)
    write_md(table, checks, stats, qb, phase, pdiff, qs_err, figs, limits)
    print("完了")


if __name__ == "__main__":
    main()
