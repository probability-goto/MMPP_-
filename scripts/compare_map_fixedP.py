#!/usr/bin/env python
"""比較の地図の追加検証: 固定のブロッキング確率の上限 P_target で Base と Predictive を比べる.

実験 5 (scripts/compare_map.py) では, 提案モデルの最良点を
P_block_arrival_stable <= P_ref (P_ref = Base の ERP 最小点の P_block_arrival_stable) の中の
ERP 最小点として選んだ. P_ref はマスごとに異なり, Base の β* が走査範囲の端にあれば範囲にも
依存する. ここでは全マス共通の P_target in {1e-2, 1e-3} で比べ直す.

    Base:       P <= P_target を満たす beta の中の ERP 最小点
    Predictive: P <= P_target を満たす (beta, n_target, gamma) の中の ERP 最小点
                (compare_map と同じく, Base の点を (n_target, gamma) = (0, 1) の点として候補に含める)
    P は P_block_arrival_stable (論文の P_block).

点の再利用と追加:
    results/compare_map/compare_map_rhoB<rho_B>.csv の全点 (実験 5 の走査) をそのまま使う.
    ただし実験 5 の細かい探索は Base の ERP 最小点と P_ref の基準での最良点の周りだけなので,
    固定の P_target の境界の近くには点がない. P は全ての組で beta について単調に増える
    (既存の 891 本の曲線で確認) ので, 各組の可能領域は beta <= beta_b (P(beta_b) = P_target).
    そこで両モデルに同じ規則で点を追加する (モデルの関数は compare_map / mmpp_experiments.map_point のものを
    そのまま使う. 追加した点は results/compare_map_fixedP/points_rhoB<rho_B>.csv に保存する):
      1. 粗い格子 (compare_map と同じ 9 点. stage=fp_coarse, 既存なら再利用).
      2. 粗い格子 (と拡張した点) の中で P <= P_target の ERP 最小点が beta の範囲の端なら,
         compare_map と同じく 1 桁広げて 3 点を追加 (stage=fp_extend).
      3. その点の両隣の間を対数 n 点 (Base 21 点, Predictive 7 点. compare_map と同じ. stage=fp_fine).
      4. 可能な点の中の ERP 最小点が可能な最大の beta (= 制約が効いている) なら, その beta と
         不可能な最小の beta の間を log beta で二分し, 幅が BISECT_TOL 桁以下になるまで続ける
         (stage=fp_bisect).
    Predictive で 1.〜4. を行う組: 既存の点から各組の境界での ERP を内挿で見積もり, 見積もりの
    小さい順に TOP_K 組. さらに, 見積もりが細かくした組の最良値より小さい組があれば, それも細かくする.
    最良点の gamma が 1000 なら, compare_map と同じく gamma in {3000, 10000} の組を追加する.
    どちらのモデルにも可能な点がないマスでは, P が最小の組の beta を下に 1 桁広げて 3 点を
    追加し (stage=fp_widen), 走査範囲内の P の最小値を記録する.

出力 (既存のファイルは上書きしない):
    results/compare_map_fixedP/pref_table.csv, pref_table.md   従来の基準 (P_ref) の一覧
    results/compare_map_fixedP/fixedP_results.csv              固定の上限での比較
    figures/compare_map_improvement_fixedP_1e-2.{png,pdf}, ..._1e-3.{png,pdf}

使用例:
    python scripts/compare_map_fixedP.py           # 点の追加 (再開可) と集計
    python scripts/compare_map_fixedP.py --report  # 集計のみ
"""
import argparse
import csv
import math
import os
import time
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

import numpy as np

from mmpp_experiments import map_point
from mmpp_experiments.csvio import append_row, log_line, read_rows

try:
    import compare_map as cm
except ImportError:
    import scripts.compare_map as cm


PT_LEVELS = [1e-2, 1e-3]
PT_LABEL = {1e-2: "1e-2", 1e-3: "1e-3"}
PK = "P_block_arrival_stable"
OUT_DIR = os.path.join("results", "compare_map_fixedP")
FIG_DIR = "figures"
LOG_NAME = "progress.log"
NEW_SOURCE = "computed:fixedP"

N_FINE_BASE = cm.N_FINE_BASE   # 21
N_FINE_PRED = cm.N_FINE_PRED   # 7
N_EXTEND = cm.N_EXTEND         # 3
BISECT_TOL = 0.005             # 二分の終了: log10(beta_hi / beta_lo) <= この値
TOP_K = 3
GAMMA_EXT = cm.GAMMA_EXT       # [3000, 10000]
C = cm.BASELINE["c"]
N_WORKERS = 2


# ============================================================
# 点の読み込み
# ============================================================

def new_csv_path(rho_B: float, out_dir: str = OUT_DIR) -> str:
    return os.path.join(out_dir, f"points_{cm.row_name(rho_B)}.csv")


def _pt(r: dict, origin: str) -> dict:
    return {"series": r["series"], "stage": r["stage"], "beta": float(r["beta"]),
            "nt": int(r["n_target"]), "g": float(r["gamma"]), "P": float(r[PK]),
            "ERP": float(r["ERP"]), "E_W": float(r["E_W"]), "Cost": float(r["Cost"]),
            "check": r["check"], "origin": origin}


def load_points(out_dir: str = OUT_DIR) -> Dict[Tuple[float, float], List[dict]]:
    """マス (rho_B, r1) -> 点の一覧 (既存の compare_map の点と追加した点. Check の行は除く)."""
    cells: Dict[Tuple[float, float], List[dict]] = {}
    for rho_B in cm.RHO_B_LEVELS:
        for path, origin in [(cm.csv_path(rho_B), "existing"), (new_csv_path(rho_B, out_dir), "new")]:
            for r in read_rows(path):
                if r["series"] == "Check":
                    continue
                cells.setdefault((rho_B, float(r["r1"])), []).append(_pt(r, origin))
    return cells


def line_of(pts: List[dict], series: str, nt: int, g: float) -> List[dict]:
    return [p for p in pts if p["series"] == series and p["nt"] == nt and p["g"] == g]


def has_beta(L: List[dict], b: float) -> bool:
    return any(abs(math.log(b / p["beta"])) < 1e-10 for p in L)


def best_feasible(pts: List[dict], pt: float) -> Optional[dict]:
    f = [p for p in pts if p["P"] <= pt]
    return min(f, key=lambda p: p["ERP"]) if f else None


def ext_betas(coarse: List[float]) -> Tuple[List[float], List[float]]:
    lo = [coarse[0] * 10 ** (-j / N_EXTEND) for j in range(1, N_EXTEND + 1)]
    hi = [coarse[-1] * 10 ** (j / N_EXTEND) for j in range(1, N_EXTEND + 1)]
    return lo, hi


# ============================================================
# 次に計算する点
# ============================================================

def line_next(L: List[dict], coarse: List[float], n_fine: int, pt: float) -> List[Tuple[str, float]]:
    """1 つの組 (series, n_target, gamma) で, P <= pt の中の ERP 最小点を細かくするための次の点."""
    m = [("fp_coarse", b) for b in coarse if not has_beta(L, b)]
    if m:
        return m
    elo, ehi = ext_betas(coarse)
    grid_b = sorted([b for b in coarse] + [b for b in elo + ehi if has_beta(L, b)])
    on_grid = [p for p in L if any(abs(math.log(p["beta"] / b)) < 1e-10 for b in grid_b)]
    gb = best_feasible(on_grid, pt)
    if gb is None:
        return []
    if abs(math.log(gb["beta"] / grid_b[0])) < 1e-10 and not all(has_beta(L, b) for b in elo):
        return [("fp_extend", b) for b in elo if not has_beta(L, b)]
    if abs(math.log(gb["beta"] / grid_b[-1])) < 1e-10 and not all(has_beta(L, b) for b in ehi):
        return [("fp_extend", b) for b in ehi if not has_beta(L, b)]
    m = [("fp_fine", b) for b in map_point.fine_between(grid_b, gb["beta"], n_fine) if not has_beta(L, b)]
    if m:
        return m
    best = best_feasible(L, pt)
    lo = max(p["beta"] for p in L if p["P"] <= pt)
    infeas = [p["beta"] for p in L if p["P"] > pt]
    if abs(math.log(best["beta"] / lo)) < 1e-10 and infeas:
        hi = min(infeas)
        if hi > lo and math.log10(hi / lo) > BISECT_TOL:
            return [("fp_bisect", math.sqrt(lo * hi))]
    return []


def line_estimate(L: List[dict], pt: float) -> float:
    """組の P <= pt の中の ERP 最小値の見積もり (境界での ERP を log P の線形内挿で見積もる)."""
    f = [p for p in L if p["P"] <= pt]
    if not f:
        return math.inf
    est = min(p["ERP"] for p in f)
    lo = max(f, key=lambda p: p["beta"])
    inf = [p for p in L if p["P"] > pt and p["beta"] > lo["beta"]]
    if inf:
        hi = min(inf, key=lambda p: p["beta"])
        t = (math.log(pt) - math.log(lo["P"])) / (math.log(hi["P"]) - math.log(lo["P"]))
        est = min(est, lo["ERP"] + t * (hi["ERP"] - lo["ERP"]))
    return est


def pred_lines(pts: List[dict]) -> List[Tuple[int, float]]:
    return sorted({(p["nt"], p["g"]) for p in pts if p["series"] == "Predictive"})


def pred_refine_plan(pts: List[dict], coarse: List[float], pt: float) -> Tuple[List, List]:
    """Predictive で細かくする組と, 次に計算する点 (series, stage, beta, nt, g)."""
    lines = pred_lines(pts)
    est = {k: line_estimate(line_of(pts, "Predictive", *k), pt) for k in lines}
    order = [k for k in sorted(lines, key=lambda k: est[k]) if math.isfinite(est[k])]
    chosen = list(order[:TOP_K])
    out = []
    for k in chosen:
        out += [("Predictive", s, b, k[0], k[1])
                for s, b in line_next(line_of(pts, "Predictive", *k), coarse, N_FINE_PRED, pt)]
    if out:
        return chosen, out
    # 見積もりが細かくした組の最良値より小さい組も細かくする
    cand = [p for p in pts if p["series"] in ("Predictive", "Base")]
    refined = [p for p in cand if p["series"] == "Base" or (p["nt"], p["g"]) in chosen]
    rb = best_feasible(refined, pt)
    if rb is not None:
        for k in order[TOP_K:]:
            if est[k] < rb["ERP"]:
                nxt = line_next(line_of(pts, "Predictive", *k), coarse, N_FINE_PRED, pt)
                chosen.append(k)
                if nxt:
                    return chosen, [("Predictive", s, b, k[0], k[1]) for s, b in nxt]
    # gamma の範囲の拡張
    best = best_feasible(cand, pt)
    if best is not None and best["series"] == "Predictive" and best["g"] == cm.GAMMA_LEVELS[-1]:
        for ge in GAMMA_EXT:
            L = line_of(pts, "Predictive", best["nt"], ge)
            m = [("Predictive", "fp_coarse", b, best["nt"], ge) for b in coarse if not has_beta(L, b)]
            if m:
                return chosen, m
    return chosen, []


def widen_plan(pts: List[dict], series_set) -> List[Tuple]:
    """P が最小の組の beta を下に 1 桁広げる 3 点 (一度だけ)."""
    cand = [p for p in pts if p["series"] in series_set]
    pmin = min(cand, key=lambda p: p["P"])
    L = line_of(pts, pmin["series"], pmin["nt"], pmin["g"])
    if any(p["stage"] == "fp_widen" for p in L):
        return []
    b0 = min(p["beta"] for p in L)
    if abs(math.log(pmin["beta"] / b0)) > 1e-10:
        return []
    return [(pmin["series"], "fp_widen", b0 * 10 ** (-j / N_EXTEND), pmin["nt"], pmin["g"])
            for j in range(1, N_EXTEND + 1)]


def cell_next(rho_B: float, r1: float, pts: List[dict]) -> List[Tuple]:
    coarse = cm.coarse_betas(cm.cell_params(rho_B, r1)["sigma"])
    out = []
    for pt in PT_LEVELS:
        out += [("Base", s, b, 0, 1.0)
                for s, b in line_next(line_of(pts, "Base", 0, 1.0), coarse, N_FINE_BASE, pt)]
        out += pred_refine_plan(pts, coarse, pt)[1]
    if out:
        return out
    for pt in PT_LEVELS:
        if best_feasible([p for p in pts if p["series"] == "Base"], pt) is None:
            out += widen_plan(pts, ("Base",))
        if best_feasible(pts, pt) is None:
            out += widen_plan(pts, ("Base", "Predictive"))
    return out


# ============================================================
# 計算
# ============================================================

def compute_task(task):
    rho_B, r1, series, stage, beta, nt, g = task
    cp = cm.cell_params(rho_B, r1)
    if series == "Base":
        out, _ = map_point.compute_base(cm.row_name(rho_B), cp, stage, beta)
    else:
        out, _ = map_point.compute_predictive(cm.row_name(rho_B), cp, series, stage, beta, nt, g, True)
    out["source"] = NEW_SOURCE
    return rho_B, out


def verify_reproduction(out_dir: str) -> float:
    """既存の点を今のコードで計算し直し, 全指標の最大相対誤差を返す (各行で Base と Predictive 1 点)."""
    worst = 0.0
    for rho_B in cm.RHO_B_LEVELS:
        rows = read_rows(cm.csv_path(rho_B))
        for series in ("Base", "Predictive"):
            r = next(x for x in rows if x["series"] == series and x["stage"] == "fine"
                     and x["source"] == "computed")
            _, out = compute_task((rho_B, float(r["r1"]), series, "verify", float(r["beta"]),
                                   int(r["n_target"]), float(r["gamma"])))
            for k in cm.METRIC_FIELDS:
                a, b = float(r[k]) if r[k] != "" else 0.0, out[k] if out[k] != "" else 0.0
                if max(abs(a), abs(b)) > 0:
                    worst = max(worst, abs(a - b) / max(abs(a), abs(b)))
    log_line(os.path.join(out_dir, LOG_NAME), f"再現の確認: 既存の点の再計算の最大相対誤差 {worst:.2e}")
    return worst


def run(out_dir: str = OUT_DIR) -> None:
    os.makedirs(out_dir, exist_ok=True)
    if verify_reproduction(out_dir) > 1e-12:
        raise RuntimeError("既存の点が今のコードで再現されない")
    rnd = 0
    with Pool(N_WORKERS) as pool:
        while True:
            cells = load_points(out_dir)
            tasks = []
            for (rho_B, r1), pts in sorted(cells.items()):
                for t in cell_next(rho_B, r1, pts):
                    tasks.append((rho_B, r1) + t)
            uniq, seen = [], set()
            for t in tasks:
                k = (t[0], t[1], t[2], round(math.log10(t[4]), 9), t[5], t[6])
                if k not in seen:
                    seen.add(k)
                    uniq.append(t)
            if not uniq:
                break
            rnd += 1
            t0 = time.time()
            log_line(os.path.join(out_dir, LOG_NAME), f"round {rnd}: {len(uniq)} 点")
            for rho_B, out in pool.imap_unordered(compute_task, uniq):
                append_row(new_csv_path(rho_B, out_dir), cm.FIELDNAMES, out)
            log_line(os.path.join(out_dir, LOG_NAME),
                     f"round {rnd} 完了: {time.time() - t0:.0f}s")


# ============================================================
# 集計
# ============================================================

def overload_bound(rho_B: float) -> float:
    """超過による棄却の下限 (1+delta)/2 * (rho_B-1)/rho_B (rho_B > 1 のみ)."""
    return (1 + cm.DELTA) / 2 * (rho_B - 1) / rho_B if rho_B > 1 else float("nan")


def beta_pos(b: float, betas: List[float]) -> str:
    lo, hi = min(betas), max(betas)
    if abs(math.log(b / lo)) < 1e-10:
        return "下限"
    if abs(math.log(b / hi)) < 1e-10:
        return "上限"
    return "内部"


def pref_rows() -> List[dict]:
    """従来の基準 (P_ref) の一覧. compare_map.cell_summary をそのまま使う (既存の点のみ)."""
    out = []
    for rho_B in cm.RHO_B_LEVELS:
        rows = cm._convert(read_rows(cm.csv_path(rho_B)))
        for r1 in cm.R1_ALL:
            cr = [r for r in rows if r["r1"] == r1]
            c = cm.cell_summary(cr)
            b, p = c["base"], c["pred"]
            coarse = cm.coarse_betas(b["sigma"])
            base_betas = [r["beta"] for r in cr if r["series"] == "Base"]
            out.append({
                "rho_B": rho_B, "r1": r1, "sigma": b["sigma"],
                "beta_star": b["beta"],
                "beta_star_pos": beta_pos(b["beta"], base_betas),
                "beta_star_pos_coarse": beta_pos(b["beta"], coarse)
                if min(coarse) <= b["beta"] * (1 + 1e-12) and b["beta"] <= max(coarse) * (1 + 1e-12)
                else "範囲外 (拡張した点)",
                "beta_min_scanned": min(base_betas), "beta_max_scanned": max(base_betas),
                "ERP_Base": b["ERP"], "P_ref": c["p_ref"],
                "pred_beta": p["beta"], "pred_n_target": p["n_target"], "pred_gamma": p["gamma"],
                "pred_is_base": c["pred_is_base"], "ERP_Pred": p["ERP"], "pred_P": p[PK],
                "P_over_Pref": p[PK] / c["p_ref"], "improvement": c["improvement"],
                "verdict": c["verdict"],
            })
    return out


def edge_flags(sel: dict, pts: List[dict], coarse: List[float]) -> Dict[str, str]:
    L = line_of(pts, sel["series"], sel["nt"], sel["g"])
    bpos = beta_pos(sel["beta"], [p["beta"] for p in L])
    in_coarse = coarse[0] * (1 - 1e-12) <= sel["beta"] <= coarse[-1] * (1 + 1e-12)
    flags = {"beta_edge": "" if bpos == "内部" else bpos,
             "beta_outside_coarse": "" if in_coarse else "yes"}
    if sel["series"] == "Predictive" or sel["series"] == "Base":
        flags["nt_edge"] = "n_target=0" if sel["nt"] == 0 else ("n_target=c" if sel["nt"] == C else "")
        gmax = max(p["g"] for p in pts if p["series"] == "Predictive" and p["nt"] == sel["nt"]) \
            if sel["series"] == "Predictive" else cm.GAMMA_LEVELS[-1]
        flags["gamma_edge"] = "gamma=max" if sel["series"] == "Predictive" and sel["g"] == gmax \
            and sel["g"] >= cm.GAMMA_LEVELS[-1] else ""
    return flags


RESULT_FIELDS = [
    "rho_B", "r1", "sigma", "P_target", "category", "base_feasible", "pred_feasible",
    "base_beta", "base_P", "base_ERP", "base_E_W", "base_Cost", "base_stage", "base_origin",
    "base_beta_edge", "base_beta_outside_coarse",
    "pred_is_base", "pred_beta", "pred_n_target", "pred_gamma", "pred_P", "pred_ERP", "pred_E_W",
    "pred_Cost", "pred_stage", "pred_origin", "pred_beta_edge", "pred_beta_outside_coarse",
    "pred_nt_edge", "pred_gamma_edge",
    "improvement", "verdict",
    "base_ERP_coarse_range", "pred_ERP_coarse_range", "improvement_coarse_range",
    "improvement_existing_points_only",
    "base_Pmin", "base_Pmin_beta", "pred_Pmin", "pred_Pmin_beta", "pred_Pmin_n_target",
    "pred_Pmin_gamma", "overload_bound", "pred_Pmin_over_bound",
    "pred_refined_combos",
    "P_ref", "improvement_Pref",
]


def _imp(b, p):
    return (b["ERP"] - p["ERP"]) / b["ERP"] if b is not None and p is not None else float("nan")


def fixed_rows(out_dir: str = OUT_DIR) -> List[dict]:
    cells = load_points(out_dir)
    pref = {(r["rho_B"], r["r1"]): r for r in pref_rows()}
    out = []
    for (rho_B, r1), pts in sorted(cells.items()):
        coarse = cm.coarse_betas(cm.cell_params(rho_B, r1)["sigma"])
        base_pts = [p for p in pts if p["series"] == "Base"]
        pred_pts = [p for p in pts if p["series"] in ("Base", "Predictive")]
        in_c = lambda p: coarse[0] * (1 - 1e-12) <= p["beta"] <= coarse[-1] * (1 + 1e-12)
        bmin = min(base_pts, key=lambda p: p["P"])
        pmin = min(pred_pts, key=lambda p: p["P"])
        for pt in PT_LEVELS:
            b = best_feasible(base_pts, pt)
            p = best_feasible(pred_pts, pt)
            if b is not None and p is not None:
                cat = "両方実現可能"
            elif p is not None:
                cat = "提案のみ実現可能"
            elif b is not None:
                cat = "ベースのみ実現可能"
            else:
                cat = "両方実現不可能"
            imp = _imp(b, p)
            bc = best_feasible([x for x in base_pts if in_c(x)], pt)
            pc = best_feasible([x for x in pred_pts if in_c(x)], pt)
            be = best_feasible([x for x in base_pts if x["origin"] == "existing"], pt)
            pe = best_feasible([x for x in pred_pts if x["origin"] == "existing"], pt)
            chosen, _ = pred_refine_plan(pts, coarse, pt)
            row = {
                "rho_B": rho_B, "r1": r1, "sigma": cm.cell_params(rho_B, r1)["sigma"],
                "P_target": pt, "category": cat,
                "base_feasible": b is not None, "pred_feasible": p is not None,
                "improvement": imp,
                "verdict": "" if not math.isfinite(imp) else
                ("改善" if imp > cm.IMPROVE_THRESHOLD else "同等"),
                "base_ERP_coarse_range": bc["ERP"] if bc else "",
                "pred_ERP_coarse_range": pc["ERP"] if pc else "",
                "improvement_coarse_range": _imp(bc, pc) if bc and pc else "",
                "improvement_existing_points_only": _imp(be, pe) if be and pe else "",
                "base_Pmin": bmin["P"], "base_Pmin_beta": bmin["beta"],
                "pred_Pmin": pmin["P"], "pred_Pmin_beta": pmin["beta"],
                "pred_Pmin_n_target": pmin["nt"], "pred_Pmin_gamma": pmin["g"],
                "overload_bound": overload_bound(rho_B) if rho_B > 1 else "",
                "pred_Pmin_over_bound": pmin["P"] / overload_bound(rho_B) if rho_B > 1 else "",
                "pred_refined_combos": " ".join(f"({nt},{g:g})" for nt, g in chosen),
                "P_ref": pref[(rho_B, r1)]["P_ref"],
                "improvement_Pref": pref[(rho_B, r1)]["improvement"],
            }
            for pre, sel in (("base", b), ("pred", p)):
                if sel is None:
                    continue
                f = edge_flags(sel, pts, coarse)
                row.update({f"{pre}_beta": sel["beta"], f"{pre}_P": sel["P"],
                            f"{pre}_ERP": sel["ERP"], f"{pre}_E_W": sel["E_W"],
                            f"{pre}_Cost": sel["Cost"], f"{pre}_stage": sel["stage"],
                            f"{pre}_origin": sel["origin"], f"{pre}_beta_edge": f["beta_edge"],
                            f"{pre}_beta_outside_coarse": f["beta_outside_coarse"]})
                if pre == "pred":
                    row.update({"pred_is_base": sel["series"] == "Base",
                                "pred_n_target": sel["nt"], "pred_gamma": sel["g"],
                                "pred_nt_edge": f["nt_edge"], "pred_gamma_edge": f["gamma_edge"]})
            out.append(row)
    return out


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


PREF_FIELDS = ["rho_B", "r1", "sigma", "beta_star", "beta_star_pos", "beta_star_pos_coarse",
               "beta_min_scanned", "beta_max_scanned", "ERP_Base", "P_ref",
               "pred_beta", "pred_n_target", "pred_gamma", "pred_is_base", "ERP_Pred", "pred_P",
               "P_over_Pref", "improvement", "verdict"]


def pref_md(rows: List[dict]) -> str:
    lines = ["# 従来の基準 P_ref の一覧 (実験 5)", "",
             "results/compare_map/compare_map_rhoB*.csv から scripts/compare_map_fixedP.py で生成. "
             "P_ref = Base の ERP 最小点 (β*) の P_block. 提案モデルの最良点 = P_block ≤ P_ref の中の ERP 最小点. "
             "β* の位置は Base の走査した β の範囲 (拡張した点を含む) に対する位置. "
             "括弧内は粗い格子 [σ/1000, 100σ] に対する位置.", "",
             "| ρ_B | r_1 | β* | β* の位置 | ERP_Base | P_ref | 最良点 (β, n_target, γ) | ERP_Pred | P_block | P_block/P_ref | 改善率 [%] |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        best = "Base の点" if r["pred_is_base"] else \
            f"({r['pred_beta']:.3g}, {r['pred_n_target']}, {r['pred_gamma']:g})"
        lines.append(
            f"| {r['rho_B']:g} | {r['r1']:.3g} | {r['beta_star']:.3g} | {r['beta_star_pos']} "
            f"({r['beta_star_pos_coarse']}) | {r['ERP_Base']:.4f} | {r['P_ref']:.3e} | {best} | "
            f"{r['ERP_Pred']:.4f} | {r['pred_P']:.3e} | {r['P_over_Pref']:.3f} | "
            f"{100 * r['improvement']:.2f} |")
    return "\n".join(lines) + "\n"


def _combo_label(r: dict) -> str:
    if r["pred_is_base"]:
        return "Base"
    return (rf"$n_{{\mathrm{{target}}}}$={r['pred_n_target']}" + "\n" +
            rf"$\gamma$={r['pred_gamma']:g}")


def plot_fixed(rows: List[dict], pt: float, vmax: float, fig_dir: str = FIG_DIR) -> List[str]:
    """compare_map.plot_improvement と同じ形式. 実現不可のマスは赤みの色で 'infeasible'."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize

    R, RB = cm.R1_ALL, cm.RHO_B_LEVELS
    sm = {(r["rho_B"], r["r1"]): r for r in rows if r["P_target"] == pt}
    cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.15, 1.0, 256)))
    norm = Normalize(vmin=0, vmax=vmax)
    gray, infeas, ponly = (0.85, 0.85, 0.85, 1), (0.97, 0.80, 0.78, 1), (1.0, 0.88, 0.6, 1)

    fig = plt.figure(figsize=(12, 5.2))
    ax = fig.add_axes([0.08, 0.13, 0.9, 0.68])
    rgba = np.ones((len(RB), len(R), 4))
    for (rho_B, r1), r in sm.items():
        i, j = RB.index(rho_B), R.index(r1)
        if r["category"] == "両方実現不可能":
            rgba[i, j] = infeas
        elif r["category"] == "提案のみ実現可能":
            rgba[i, j] = ponly
        elif r["verdict"] == "改善":
            rgba[i, j] = cmap(norm(100 * r["improvement"]))
        else:
            rgba[i, j] = gray
    ax.imshow(rgba, aspect="auto", origin="lower")
    for (rho_B, r1), r in sm.items():
        i, j = RB.index(rho_B), R.index(r1)
        if r["category"] == "両方実現不可能":
            ax.text(j, i, "infeasible", ha="center", va="center", fontsize=11, color="0.3")
            continue
        if r["category"] == "提案のみ実現可能":
            ax.text(j, i + 0.2, "Base infeasible", ha="center", va="center", fontsize=10)
            ax.text(j, i - 0.17, _combo_label(r), ha="center", va="center", fontsize=10,
                    linespacing=1.5)
            continue
        v = 100 * r["improvement"]
        if r["verdict"] != "改善":
            ax.text(j, i, f"{v:.2f}%", ha="center", va="center", fontsize=12, color="0.35")
            continue
        color = "white" if norm(v) > 0.6 else "black"
        ax.text(j, i + 0.2, f"{v:.2f}%", ha="center", va="center", fontsize=13, color=color)
        ax.text(j, i - 0.17, _combo_label(r), ha="center", va="center", fontsize=10,
                color=color, linespacing=1.5)
    ax.set_xticks(np.arange(-0.5, len(R)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(RB)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(len(R)))
    ax.set_xticklabels([f"{x:.3g}" for x in R], fontsize=11)
    ax.set_yticks(range(len(RB)))
    ax.set_yticklabels([rf"$\rho_B$={v:g}" for v in RB], fontsize=12)
    ax.set_xlabel(r"$r_1$", fontsize=14)
    cax = fig.add_axes([0.08, 0.90, 0.35, 0.03])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax,
                      orientation="horizontal")
    e = int(round(math.log10(pt)))
    cb.set_label(rf"ERP improvement vs Base [%] ($P_{{\mathrm{{block}}}} \leq 10^{{{e}}}$)",
                 fontsize=10)
    cax.xaxis.set_label_position("top")
    os.makedirs(fig_dir, exist_ok=True)
    png = os.path.join(fig_dir, f"compare_map_improvement_fixedP_{PT_LABEL[pt]}.png")
    pdf = os.path.splitext(png)[0] + ".pdf"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    fig.savefig(pdf, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [pdf, png]


def report(out_dir: str = OUT_DIR, fig_dir: str = FIG_DIR) -> None:
    os.makedirs(out_dir, exist_ok=True)
    pr = pref_rows()
    write_csv(os.path.join(out_dir, "pref_table.csv"), PREF_FIELDS, pr)
    with open(os.path.join(out_dir, "pref_table.md"), "w", encoding="utf-8") as f:
        f.write(pref_md(pr))
    fr = fixed_rows(out_dir)
    write_csv(os.path.join(out_dir, "fixedP_results.csv"), RESULT_FIELDS, fr)
    imps = [100 * r["improvement"] for r in fr
            if r["verdict"] == "改善" and math.isfinite(r["improvement"])]
    vmax = max(imps) if imps else 1.0
    figs = []
    for pt in PT_LEVELS:
        figs += plot_fixed(fr, pt, vmax, fig_dir)
    new = [r for rb in cm.RHO_B_LEVELS for r in read_rows(new_csv_path(rb, out_dir))]
    print(f"追加した点: {len(new)} (check 違反 {sum(r['check'] != 'ok' for r in new)})")
    print("図:", *figs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", action="store_true", help="集計のみ")
    args = parser.parse_args()
    if not args.report:
        run()
    report()


if __name__ == "__main__":
    main()
