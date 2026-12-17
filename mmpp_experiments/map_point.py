"""比較の地図 (実験 5) と, それを基準にする実験 6 で共通の, 1 点の計算と beta の格子.

固定: c=20, K=200, b=5, mu=1, delta=0.6. 到着は build_mmpp, 定常分布は GTH.
1 点の条件は cp = dict(rho_B, rho, alpha, r1, sigma) で渡す (sigma = alpha / r1).
CSV の列 (FIELDNAMES) は results/compare_map/ と results/experiment_8/ で共通
(前の版の scripts/experiment_8_map.py から移した. results/README.md 参照).
"""
import time
from typing import List

import numpy as np

from mmpp import ModelParameters
from mmpp_predictive import PredictiveModelParameters

from mmpp_experiments import evaluate
from mmpp_experiments.checks import row_check
from mmpp_experiments.params import SYSTEM, build_mmpp

BASELINE = dict(SYSTEM)
DELTA = 0.6
R1_LEVELS = [float(x) for x in np.logspace(-1, 2, 5)]
N_BETA = 9

METRIC_FIELDS = evaluate.METRIC_FIELDS
DIAG_FIELDS = evaluate.DIAG_FIELDS
FIELDNAMES = (["row", "rho_B", "rho", "alpha", "r1", "sigma", "delta", "c", "K", "b", "mu",
               "model", "series", "stage", "beta", "n_target", "gamma",
               "protect_presetup", "protect_delayoff"] + METRIC_FIELDS + DIAG_FIELDS +
              ["consistency_max_relerr", "min_pi", "elapsed_s", "check"])


# ============================================================
# beta の格子
# ============================================================

def coarse_betas(sigma: float) -> List[float]:
    return [float(x) for x in np.logspace(np.log10(sigma / 1000), np.log10(sigma * 100),
                                          N_BETA)]


def fine_between(grid: List[float], beta_best: float, n: int) -> List[float]:
    """格子 grid (昇順) 上の beta_best の両隣の間を対数 n 点 (両端を含む)."""
    i = int(np.argmin([abs(np.log(beta_best / x)) for x in grid]))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    return [float(x) for x in np.logspace(np.log10(lo), np.log10(hi), n)]


# ============================================================
# 1 点の計算
# ============================================================

def _mmpp(cp):
    return build_mmpp(cp["rho"], DELTA, cp["sigma"], BASELINE["c"], BASELINE["b"],
                      BASELINE["mu"])


def _row_head(row, cp, model, series, stage, beta, nt, g, protect):
    return {"row": row, "rho_B": cp["rho_B"], "rho": cp["rho"], "alpha": cp["alpha"],
            "r1": cp["r1"], "sigma": cp["sigma"], "delta": DELTA, **BASELINE,
            "model": model, "series": series, "stage": stage, "beta": beta,
            "n_target": nt, "gamma": g, "protect_presetup": protect,
            "protect_delayoff": protect}


def compute_predictive(row, cp, series, stage, beta, nt, g, protect):
    C0, C1 = _mmpp(cp)
    params = PredictiveModelParameters(
        C0=C0, C1=C1, alpha=cp["alpha"], beta=beta, n_target=nt, gamma=g,
        protect_presetup=protect, protect_delayoff=protect, **BASELINE)
    t = time.time()
    m = evaluate.solve_predictive(params)
    pi = m.pi
    out = _row_head(row, cp, "predictive", series, stage, beta, nt, g, protect)
    out.update({
        **evaluate.predictive_metrics(m), **evaluate.predictive_diagnostics(m),
        "consistency_max_relerr": "", "min_pi": float(pi.min()),
        "elapsed_s": time.time() - t,
    })
    out["check"] = row_check(BASELINE["c"], BASELINE["b"], BASELINE["mu"],
                             m.E_B, m.E_I, m.E_S, m.E_off, m.lambda_eff,
                             m.P_block_arrival_stable, float(pi.min()))
    return out, m


def compute_base(row, cp, stage, beta):
    C0, C1 = _mmpp(cp)
    params = ModelParameters(C0=C0, C1=C1, alpha=cp["alpha"], beta=beta, **BASELINE)
    t = time.time()
    m = evaluate.solve_base(params)
    pi = m.pi
    d = evaluate.base_metrics(m)
    out = _row_head(row, cp, "base", "Base", stage, beta, 0, 1.0, False)
    out.update({
        **d,
        # 診断指標はベースモデルの Metrics にはない (P1 は発動しないので 0)
        "p1_fire_rate": 0.0, "p1_launch_rate": 0.0, "setup_completion_rate": "",
        "setup_cancel_rate": "", "delayoff_rate": "",
        "consistency_max_relerr": "", "min_pi": float(pi.min()),
        "elapsed_s": time.time() - t,
    })
    out["check"] = row_check(BASELINE["c"], BASELINE["b"], BASELINE["mu"],
                             d["E_B"], d["E_I"], d["E_S"], d["E_off"], d["lambda_eff"],
                             d["P_block_arrival_stable"], float(pi.min()))
    return out, m
