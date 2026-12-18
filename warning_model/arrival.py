"""前兆フェーズを加えた 3 相 MMPP の構築.

フェーズ F: 0 = 閑散期, 1 = バースト期, 2 = 前兆フェーズ W (到着率は閑散期と同じ lambda_0).

    0 -> 2: (1 - p_MD) sigma0      前兆あり
    0 -> 1: p_MD sigma0            見逃し
    2 -> 1: (1 - p_FA) omega       前兆のあとバースト期に入る
    2 -> 0: p_FA omega             誤報
    1 -> 0: sigma
omega = alpha / r_W. sigma0 は「閑散期を出てから次のバースト期に入るまでの平均時間」が 1/sigma に
等しくなるように決める. その時間を T とすると T = 1/sigma0 + (1 - p_MD)(1/omega + p_FA T) なので
    1/sigma0 = (1 - (1 - p_MD) p_FA) / sigma - (1 - p_MD) / omega.
"""
from typing import Optional, Tuple

import numpy as np

from mmpp_experiments.design import ALPHA, DELTA, rho_of, sigma_of
from mmpp_experiments.params import SYSTEM, build_mmpp

QUIET, BURST, WARNING = 0, 1, 2


class InfeasibleArrivalError(ValueError):
    """1/sigma0 > 0 を満たさない (r_W, p_FA, p_MD) の組."""


def sigma0_of(r1: float, r_W: Optional[float], p_FA: float, p_MD: float,
              alpha: float = ALPHA) -> float:
    """閑散期を出る総率 sigma0. 1/sigma0 > 0 でなければ InfeasibleArrivalError."""
    sigma = sigma_of(r1, alpha)
    if p_MD == 1.0:
        return sigma
    omega = alpha / r_W
    inv = (1 - (1 - p_MD) * p_FA) / sigma - (1 - p_MD) / omega
    if not inv > 0:
        limit = r1 * (1 - (1 - p_MD) * p_FA) / (1 - p_MD)
        raise InfeasibleArrivalError(
            f"1/sigma0 = {inv:.4g} <= 0: r_W = {r_W} は上限 {limit:.4g} より小さくなければならない "
            f"(r1 = {r1}, p_FA = {p_FA}, p_MD = {p_MD})")
    return 1.0 / inv


def build_warning_mmpp(rho_B: float, r1: float, r_W: Optional[float], p_FA: float, p_MD: float,
                       alpha: float = ALPHA, delta: float = DELTA
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """(C0, C1). p_MD = 1 なら前兆フェーズに到達できないので, 修論と同じ 2 相を返す."""
    if not (0 <= p_FA <= 1 and 0 <= p_MD <= 1):
        raise ValueError(f"p_FA = {p_FA}, p_MD = {p_MD} は [0, 1] でなければならない")
    if p_FA == 1.0 and p_MD == 0.0:
        raise InfeasibleArrivalError("p_FA = 1, p_MD = 0 ではバースト期に入れない")
    sigma = sigma_of(r1, alpha)
    # 到着率と 2 相の場合の行列は既存の関数で作る (平均到着率, lambda_0, lambda_1 の定め方を共有する)
    C0_2, C1_2 = build_mmpp(rho_of(rho_B, delta), delta, sigma,
                            SYSTEM["c"], SYSTEM["b"], SYSTEM["mu"])
    if p_MD == 1.0:
        return C0_2, C1_2

    sigma0 = sigma0_of(r1, r_W, p_FA, p_MD, alpha)
    omega = alpha / r_W
    lambda_0, lambda_1 = C1_2[0, 0], C1_2[1, 1]
    C1 = np.diag([lambda_0, lambda_1, lambda_0])
    C0 = np.zeros((3, 3))
    C0[QUIET, WARNING] = (1 - p_MD) * sigma0
    C0[QUIET, BURST] = p_MD * sigma0
    C0[WARNING, BURST] = (1 - p_FA) * omega
    C0[WARNING, QUIET] = p_FA * omega
    C0[BURST, QUIET] = sigma
    np.fill_diagonal(C0, -(C0.sum(axis=1) + C1.sum(axis=1)))
    return C0, C1
