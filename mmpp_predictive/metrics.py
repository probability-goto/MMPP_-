"""性能指標の計算.

ベース (mmpp/metrics.py) と同じ指標を計算する. E[S] (平均セットアップ中
サーバー数) はベースでは S(i,j) 関数から導出するが, Predictive モデルで
は s が明示的な状態変数であるため, その期待値として直接計算する.

あわせて事前セットアップ (P1) の診断指標 (発動率, 起動台数の率,
セットアップ完了率, セットアップ取り消し率, Delayoff 率, バースト期の負荷)
を計算する.
"""
from typing import Dict

import numpy as np

from mmpp_predictive.model import PredictiveModelParameters
from mmpp_predictive.state_space import (
    busy_count,
    delayoff_rate,
    enumerate_is_pairs,
    idle_count,
    pi_by_level,
    setup_cancelled,
    setup_target_delta,
)


def _sum_in_order(terms: np.ndarray) -> float:
    """配列の要素を並びの順に 1 つずつ足した和.

    sum() は足す順が違い, 末尾の桁が保存済みの CSV と変わるので使わない.
    """
    return float(np.cumsum(terms)[-1])


class Metrics:
    """定常分布から各性能指標を計算するクラス."""

    def __init__(self, params: PredictiveModelParameters, pi: np.ndarray):
        self.params = params
        self.pi = np.asarray(pi)
        if self.pi.shape != (params.N,):
            raise ValueError(f"pi shape {self.pi.shape} != ({params.N},)")
        self._compute_moments()

    def _compute_moments(self):
        p = self.params
        c, K, b = p.c, p.K, p.b
        D_M = p.D_M
        lambdas = p.lambdas
        # 添字 [iota(i,s), j, F]. 以下の和はすべてこの順に足す
        pi3 = pi_by_level(self.pi, c, K, D_M).swapaxes(0, 1)
        pi_j = pi3.sum(axis=2)
        i, s = (x[:, None] for x in np.array(enumerate_is_pairs(c)).T)
        j = np.arange(K + 1)

        B = busy_count(i, j, b)
        self.E_B = _sum_in_order(B * pi_j)
        self.E_S = _sum_in_order(s * pi_j)
        self.E_I = _sum_in_order(idle_count(i, j, b) * pi_j)
        self.E_off = c - self.E_B - self.E_S - self.E_I
        self.E_N = _sum_in_order(j * pi_j)
        self.P_block_time = _sum_in_order(pi_j[:, K])

        arrival = (pi3 * lambdas).sum(axis=2)
        self.lambda_eff = _sum_in_order(arrival[:, :K])
        # j=K のブロック状態における到着率の重み付き質量。
        # P_block^arrival を引き算なしで求めるために使う (下記参照)。
        block_arrival_mass = _sum_in_order(arrival[:, K])

        # P1 の診断用: F=0 の質量のうち Delta_eff > 0 の部分と Delta_eff の重み付き和
        delta_eff = setup_target_delta(i, s, p.n_target, c)
        fire_mass = _sum_in_order((delta_eff > 0) * pi3[:, :, 0])
        launch_mass = _sum_in_order(delta_eff * pi3[:, :, 0])
        # バッチ完了でセットアップが取り消される率 (mu 倍する前). B = 0 なら完了は起こらない
        cancelled = np.stack([
            np.broadcast_to(setup_cancelled(i, s, j - b, F, b, c, p.n_target,
                                            p.protect_presetup, p.never_cancel_setup), B.shape)
            for F in range(D_M)], axis=2)
        cancel_mass = _sum_in_order(B[:, :, None] * cancelled * pi3)
        # Delayoff 率 (保護で止められる状態を除く)
        rates = np.stack([delayoff_rate(i, s, j, F, p) for F in range(D_M)], axis=2)
        self.delayoff_rate = _sum_in_order(rates * pi3)

        lambda_bar = p.lambda_bar
        # P_block^arrival は定義式 1 - lambda_eff / lambda_bar ではなく,
        # 引き算を含まない等価式で求める (ベースモデルの
        # mmpp.metrics.Metrics.arrival_blocking_probability_stable と同じ導出):
        #   pi の位相マージナルは MMPP 位相定常分布に一致するので
        #   lambda_bar - lambda_eff = sum_{i,s,F} pi(i,s,K,F) lambda_F
        # これにより P_block^arrival が極小の領域でも桁落ちしない。
        self.P_block_arrival_stable = (
            block_arrival_mass / lambda_bar if lambda_bar > 0 else 0.0
        )

        # P1 の診断指標 (単位時間あたりの率). 位相 0 -> 1 の率は C0[0, 1] から取る.
        #   p1_fire_rate          F: 0 -> 1 で事前セットアップが 1 台以上起動される回数
        #                         sigma_01 sum_{i,s,j} pi(i,s,j,0) 1[Delta_eff(i,s) > 0]
        #   p1_launch_rate        P1 で起動を始める台数  sigma_01 sum pi(i,s,j,0) Delta_eff(i,s)
        #   setup_completion_rate セットアップ完了       sum pi(i,s,j,F) s alpha (= alpha E[S])
        #   setup_cancel_rate     セットアップ取り消し   sum pi(i,s,j,F) B(i,j) mu 1[取り消しが起こる]
        #   delayoff_rate         Delayoff               sum pi(i,s,j,F) I(i,j) beta_F 1[止められていない]
        #                         (定常状態ではセットアップ完了率と等しい)
        sigma_01 = float(p.C0[0, 1]) if D_M >= 2 else 0.0
        self.p1_fire_rate = sigma_01 * fire_mass
        self.p1_launch_rate = sigma_01 * launch_mass
        self.setup_completion_rate = p.alpha * self.E_S
        self.setup_cancel_rate = p.mu * cancel_mass
        # バースト位相 (F=1) の負荷 lambda_1 / (c b mu).
        # build_mmpp で作った MMPP では rho * (1 + delta) に等しい.
        self.rho_B = (
            float(lambdas[1]) / (c * b * p.mu) if D_M >= 2 else float("nan")
        )

    # ---------- ブロック確率 ----------

    def blocking_probability(self) -> float:
        """P_block = P(j = K) (時間平均)."""
        return self.P_block_time

    def arrival_blocking_probability_stable(self) -> float:
        """到着平均ブロック確率 P_block^arrival (引き算を含まない式).

        P_block^arrival = sum_{i,s,F} pi(i,s,K,F) lambda_F / lambda_bar
        (= 1 - lambda_eff / lambda_bar と厳密に等価だが, 桁落ちしない)
        """
        return self.P_block_arrival_stable

    # ---------- 平均量 ----------

    def mean_queue_length(self) -> float:
        """E[j]: 平均系内ジョブ数."""
        return self.E_N

    def mean_busy(self) -> float:
        """E[B]: 平均処理中サーバー数."""
        return self.E_B

    def mean_setup(self) -> float:
        """E[S]: 平均セットアップ中サーバー数."""
        return self.E_S

    def mean_idle(self) -> float:
        """E[I]: 平均アイドル (Delayoff 中) サーバー数."""
        return self.E_I

    def mean_off(self) -> float:
        """E[Off]: 平均オフサーバー数 (= c - E[B] - E[S] - E[I])."""
        return self.E_off

    # ---------- 到着率と待ち時間 ----------

    def effective_arrival_rate(self) -> float:
        """lambda_eff: 実効到着率 (j < K の状態でのみ到着が成立)."""
        return self.lambda_eff

    def mean_waiting_time(self) -> float:
        """Little の公式より E[W] = E[j] / lambda_eff."""
        if self.lambda_eff <= 0:
            return float("inf")
        return self.E_N / self.lambda_eff

    # ---------- 利用率 ----------

    def utilization(self) -> float:
        """rho = E[B] / c."""
        return self.E_B / self.params.c

    # ---------- コスト ----------

    def energy_cost_paper(self) -> float:
        """先行研究と同じ Cost 関数. Cost = C_b*E[B] + C_s*E[S] + C_i*E[I]."""
        p = self.params
        return p.C_b * self.E_B + p.C_s * self.E_S + p.C_i * self.E_I

    def erp_paper(self) -> float:
        """ERP = E[W] * Cost."""
        return self.mean_waiting_time() * self.energy_cost_paper()

    # ---------- 一括取得 ----------

    def all_metrics(self) -> Dict[str, float]:
        """全指標を辞書として返す."""
        return {
            "P_block": self.blocking_probability(),
            "P_block_arrival_stable": self.arrival_blocking_probability_stable(),
            "E[j]": self.mean_queue_length(),
            "E[B]": self.mean_busy(),
            "E[I]": self.mean_idle(),
            "E[S]": self.mean_setup(),
            "E[Off]": self.mean_off(),
            "lambda_eff": self.effective_arrival_rate(),
            "E[W]": self.mean_waiting_time(),
            "rho": self.utilization(),
            "cost_paper": self.energy_cost_paper(),
            "ERP_paper": self.erp_paper(),
            "p1_fire_rate": self.p1_fire_rate,
            "p1_launch_rate": self.p1_launch_rate,
            "setup_completion_rate": self.setup_completion_rate,
            "setup_cancel_rate": self.setup_cancel_rate,
            "delayoff_rate": self.delayoff_rate,
            "rho_B": self.rho_B,
        }
