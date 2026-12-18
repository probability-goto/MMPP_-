"""①②③ の 1 点の計算. 性能指標は既存の Metrics (mmpp, mmpp_predictive) をそのまま使う."""
import warnings
from typing import Dict, Tuple

import numpy as np

from mmpp import ModelParameters
from mmpp_experiments import evaluate as ev
from mmpp_experiments.checks import row_check
from mmpp_experiments.params import SYSTEM
from mmpp_predictive import Metrics, PredictiveModelParameters
from mmpp_predictive.solver import reachable_states, solve_stationary as solve_band
from mmpp_predictive.state_space import num_is_pairs

from warning_model.block_gth import solve_block_gth
from warning_model.generator import WarningParameters, build_generator

warnings.filterwarnings("ignore", message="Predictive モデルの縮約後の帯幅が大きい")

MODELS = ("base", "phase", "warn")
RESIDUAL_TOL = 1e-8        # mmpp.solver.solve_stationary の残差のしきい値と同じ


def solve_reduced(Q, level_width: int, b: int) -> np.ndarray:
    """到達できる状態に縮約し (mmpp_predictive.solver と同じ), block_gth で解く."""
    reach = reachable_states(Q)
    Qr = Q[reach][:, reach].tocsr()
    pi_r = solve_block_gth(Qr, reach // level_width, b)
    residual = float(np.abs(pi_r @ Qr).max())
    if not (residual <= RESIDUAL_TOL and pi_r.min() >= 0):
        raise RuntimeError(f"数値解の検証に失敗: 残差 {residual:.2e}, min pi {pi_r.min():.2e}")
    pi = np.zeros(Q.shape[0])
    pi[reach] = pi_r
    return pi


def warning_params(model, C0, C1, alpha, beta0, beta1, n_target) -> WarningParameters:
    return WarningParameters(policy=model, C0=C0, C1=C1, beta0=beta0, beta1=beta1,
                             n_target=n_target, alpha=alpha, **SYSTEM)


def metrics_of(p: WarningParameters, pi: np.ndarray) -> Metrics:
    """既存の Metrics. 台数, 待ち時間, 棄却, 消費電力は pi と (c, K, b, C0, C1) だけで決まる.

    Metrics の診断指標 (p1_fire_rate, setup_cancel_rate, delayoff_rate など) は 2 相の規則で
    計算されるので, ここでは使わない.
    """
    return Metrics(PredictiveModelParameters(
        c=p.c, K=p.K, b=p.b, mu=p.mu, alpha=p.alpha, beta=p.beta1, C0=p.C0, C1=p.C1,
        n_target=p.n_target, gamma=1.0, protect_presetup=True, protect_delayoff=True), pi)


def solve_point(model: str, C0, C1, alpha: float, beta0: float, beta1: float, n_target: int,
                solver: str = "block") -> Tuple[object, Dict[str, float]]:
    """1 点を解き, (Metrics, 指標の辞書 (列名は mmpp_experiments.evaluate.METRIC_FIELDS)) を返す.

    ① base は beta0 = beta1 = beta, n_target = 0 で渡し, 既存の実装で解く.
    solver: ②③ の解き方. "block" = block_gth, "band" = 既存の GTH (mmpp.gth_solver).
    """
    if model == "base":
        if beta0 != beta1:
            raise ValueError("base の Delayoff 率はフェーズによらない")
        m = ev.solve_base(ModelParameters(C0=C0, C1=C1, alpha=alpha, beta=beta0, **SYSTEM))
        return m, ev.base_metrics(m)
    p = warning_params(model, C0, C1, alpha, beta0, beta1, n_target)
    Q = build_generator(p)
    if solver == "block":
        pi = solve_reduced(Q, num_is_pairs(p.c) * p.D_M, p.b)
    elif solver == "band":
        pi = solve_band(Q)
    else:
        raise ValueError(f"solver = {solver!r}")
    m = metrics_of(p, pi)
    return m, ev.predictive_metrics(m)


def check_of(d: Dict[str, float], pi: np.ndarray) -> str:
    """保存則, 流量, 非負性の検査 (実験 5 と同じ関数)."""
    return row_check(SYSTEM["c"], SYSTEM["b"], SYSTEM["mu"], d["E_B"], d["E_I"], d["E_S"],
                     d["E_off"], d["lambda_eff"], d["P_block_arrival_stable"], float(pi.min()))
